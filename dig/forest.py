#!/usr/bin/env python3
"""Perceptual dHash/thumbnail, pixel bbox/difference and the similarity forest."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .common import _workers
from .media import decode_raw


def _dhash_raw(raw, w, h):
    """9x8 difference hash from already-decoded RGBA bytes (block means on RGB only)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
    small = np.empty((8, 9), dtype=np.float64)
    if h >= 8 and w >= 9:
        ye = [(y * h) // 8 for y in range(8)] + [h]
        xe = np.array([(x * w) // 9 for x in range(9)] + [w], dtype=np.intp)
        cntx = np.diff(xe)
        for y in range(8):
            ya, yb = ye[y], ye[y + 1]
            row = arr[ya:yb, :, :3].sum(axis=0, dtype=np.uint32)
            sums = np.add.reduceat(row, xe[:-1], axis=0, dtype=np.uint64)
            means = sums / ((yb - ya) * cntx)[:, None]
            small[y] = means[:, 0] * 0.299 + means[:, 1] * 0.587 + means[:, 2] * 0.114
    else:
        for y in range(8):
            ya = min((y * h) // 8, h - 1)
            yb = max(ya + 1, ((y + 1) * h) // 8)
            for x in range(9):
                xa = min((x * w) // 9, w - 1)
                xb = max(xa + 1, ((x + 1) * w) // 9)
                blk = arr[ya:yb, xa:xb, :3]
                small[y, x] = (float(blk[..., 0].mean()) * 0.299 + float(blk[..., 1].mean()) * 0.587
                               + float(blk[..., 2].mean()) * 0.114)
    bits = small[:, :8] > small[:, 1:]
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def _thumb_raw(raw, w, h):
    """32x18 grayscale thumbnail used only to detect near-identical pairs cheaply."""
    tw, th = 32, 18
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
    sy, sx = max(1, h // 36), max(1, w // 64)
    sub = arr[::sy, ::sx, :3]
    gray = (77 * sub[..., 0].astype(np.uint32) + 150 * sub[..., 1].astype(np.uint32)
            + 29 * sub[..., 2].astype(np.uint32)) >> 8
    sh, sw = gray.shape
    if sh >= th and sw >= tw:
        ye = np.array([(y * sh) // th for y in range(th)] + [sh], dtype=np.intp)
        xe = np.array([(x * sw) // tw for x in range(tw)] + [sw], dtype=np.intp)
        rows = np.add.reduceat(gray, ye[:-1], axis=0, dtype=np.uint64)
        sums = np.add.reduceat(rows, xe[:-1], axis=1, dtype=np.uint64)
        cnt = (np.diff(ye)[:, None] * np.diff(xe)[None, :]).astype(np.float64)
        return (sums / cnt).astype(np.float32)
    out = np.empty((th, tw), dtype=np.float32)
    for y in range(th):
        ya = min((y * sh) // th, sh - 1)
        yb = max(ya + 1, ((y + 1) * sh) // th)
        for x in range(tw):
            xa = min((x * sw) // tw, sw - 1)
            xb = max(xa + 1, ((x + 1) * sw) // tw)
            out[y, x] = gray[ya:yb, xa:xb].mean()
    return out


# ---------------------------------------------------------------- pixel bbox / difference
# Little-endian assumption: viewing RGBA bytes as uint32 packs (R,G,B,A) into one word.
# Modern machines are little-endian; big-endian is intentionally unsupported (JXL/HEVC too).

def _bbox_np(mask):
    ys = np.flatnonzero(mask.any(axis=1))
    if ys.size == 0:
        return None
    xs = np.flatnonzero(mask.any(axis=0))
    return [int(xs[0]), int(ys[0]), int(xs[-1] - xs[0] + 1), int(ys[-1] - ys[0] + 1)]


def _bboxes(a, b, w, h):
    """(rgb_bbox, alpha_bbox) for two RGBA arrays (or bytes)."""
    if not isinstance(a, np.ndarray):
        a = np.frombuffer(a, dtype=np.uint8).reshape(h, w, 4)
        b = np.frombuffer(b, dtype=np.uint8).reshape(h, w, 4)
    z = a.view(np.uint32)[..., 0] ^ b.view(np.uint32)[..., 0]
    return _bbox_np((z & np.uint32(0x00FFFFFF)) != 0), _bbox_np((z & np.uint32(0xFF000000)) != 0)


def _union_bbox(a, b):
    if a is None:
        return b
    if b is None:
        return a
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return [x0, y0, x1 - x0, y1 - y0]


def _zero_target_changed(cur, par):
    """True if some changed pixel has target RGBA (0,0,0,0), which collides with the unchanged marker."""
    x = cur.view(np.uint32)[..., 0]
    y = par.view(np.uint32)[..., 0]
    return bool(np.count_nonzero((x == 0) & (y != 0)))


def _changed_px(a, b):
    """Count pixels differing in RGB plus pixels differing in alpha (same metric as before)."""
    z = a.view(np.uint32)[..., 0] ^ b.view(np.uint32)[..., 0]
    rgb = np.count_nonzero((z & np.uint32(0x00FFFFFF)) != 0)
    al = np.count_nonzero((z & np.uint32(0xFF000000)) != 0)
    return int(rgb) + int(al)


# ---------------------------------------------------------------- similarity hash + forest

def _load_raw(entry):
    """Load RGBA array for an entry, mapping the scan spool file when present (no user-space copy)."""
    w, h = entry["w"], entry["h"]
    p = entry.get("raw_path")
    if p is not None:
        return np.memmap(p, dtype=np.uint8, mode="r", shape=(h, w, 4))
    return np.frombuffer(decode_raw(entry["src"], w, h), dtype=np.uint8).reshape(h, w, 4)


class _RawStore:
    """Per-group raw access cached once per image (mapped from the scan spool); freed after the group."""

    def __init__(self, entries, w, h):
        self.entries, self.w, self.h, self.cache = entries, w, h, {}

    def get(self, i):
        arr = self.cache.get(i)
        if arr is None:
            arr = _load_raw(self.entries[i])
            self.cache[i] = arr
        return arr

    def prefetch(self, ids):
        missing = [i for i in ids if i not in self.cache]
        if not missing:
            return
        workers = min(_workers(), len(missing))
        if workers > 1 and any(self.entries[i].get("raw_path") is None for i in missing):
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for i, arr in zip(missing, ex.map(lambda k: _load_raw(self.entries[k]), missing)):
                    self.cache[i] = arr
        else:
            for i in missing:
                self.cache[i] = _load_raw(self.entries[i])

    def close(self):
        self.cache.clear()


def _nearest_pairs(entries, ids, k=3, max_dist=24.0):
    """Top-k nearest thumbnails per image (mean gray diff <= max_dist), as fallback candidates."""
    m = len(ids)
    # shortcut: O(m^2) thumbnail search is skipped for groups > 2000; dHash shortlist still applies.
    if m < 2 or m > 2000 or any(entries[i].get("thumb") is None for i in ids):
        return []
    th = np.stack([entries[i]["thumb"] for i in ids]).astype(np.float32, copy=False)
    # Pool 2x2 blocks (18x32 -> 9x16 = 144 dims) to keep the O(m^2) distance matrix cheap.
    h2, w2 = th.shape[1] // 2 * 2, th.shape[2] // 2 * 2
    tiny = th[:, :h2, :w2].reshape(m, h2 // 2, 2, w2 // 2, 2).mean(axis=(2, 4))
    pairs = {}
    dims = max(1, tiny.shape[1] * tiny.shape[2])
    chunk = max(1, min(m, 4_000_000 // (m * dims)))
    kk = min(k, m - 1)
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        d = np.abs(tiny[s:e, None, :, :] - tiny[None, :, :, :]).mean(axis=(2, 3))
        d[np.arange(e - s), np.arange(s, e)] = np.inf  # exclude self
        idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
        vals = np.take_along_axis(d, idx, axis=1)
        for r in range(e - s):
            for c, dist in zip(idx[r].tolist(), vals[r].tolist()):
                if dist <= max_dist:
                    a, b = ids[r + s], ids[c]
                    pairs[(a, b) if a < b else (b, a)] = None
    return sorted(pairs)


def _candidate_pairs(entries, ids, th):
    """Pairs (i, j, hamming) with i<j and dHash hamming <= th, via chunked numpy bit counts."""
    m = len(ids)
    if m < 2:
        return []
    h = np.fromiter((entries[i]["hash"] for i in ids), dtype=np.uint64, count=m)
    pairs = []
    chunk = max(1, min(m, 4_000_000 // max(1, m)))
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        hd = np.bitwise_count(h[s:e, None] ^ h[None, :])
        rows, cols = np.nonzero(hd <= th)
        keep = cols > (rows + s)
        for r, c in zip(rows[keep].tolist(), cols[keep].tolist()):
            pairs.append((ids[r + s], ids[c], int(hd[r, c])))
    return pairs


def build_forest(entries, opts=None, log=print, only_groups=None, low_memory=False, compute_bbox=False):
    """Shortlist pairs by 64-bit dHash (same size, hamming <= threshold), then count real changed pixels.

    Returns (parent, roots, weights, bbox_info). Tree edges are chosen by Kruskal over the exact
    number of differing pixels (fewer = more similar). With compute_bbox, bbox_info maps each
    non-root image id to (bbox, full) for its chosen parent edge, computed before the raw cache is freed.
    only_groups restricts the forest to selected (w, h) groups (used by HEVC ordering).
    low_memory streams one image pair at a time from the raw disk cache instead of holding the whole
    group in RAM; the resulting tree is identical, only slower on huge groups.
    """
    opts = opts or {}
    n = len(entries)
    th = int(opts.get("dhash_threshold", 24))
    workers = _workers()
    groups = {}
    for i, e in enumerate(entries):
        groups.setdefault((e["w"], e["h"]), []).append(i)
    parent = [-1] * n
    roots = []
    weights = {}
    bbox_info = {}
    for (w, h), ids in groups.items():
        if len(ids) == 1 or (only_groups is not None and (w, h) not in only_groups):
            roots.extend(ids)
            continue
        cands = _candidate_pairs(entries, ids, th)
        if entries[ids[0]].get("thumb") is not None:
            known = {(i, j) for i, j, _ in cands}
            extra = [(a, b, (int(entries[a]["hash"]) ^ int(entries[b]["hash"])).bit_count())
                     for a, b in _nearest_pairs(entries, ids) if (a, b) not in known]
            if extra:
                cands.extend(extra)
                cands.sort()
        edges = []
        store = None if low_memory else _RawStore(entries, w, h)
        try:
            if low_memory:
                by_i = {}
                for i, j, hd in cands:
                    by_i.setdefault(i, []).append((j, hd))
                for i, js in by_i.items():
                    ri = _load_raw(entries[i])
                    for j, hd in js:
                        rj = _load_raw(entries[j])
                        area = _changed_px(ri, rj)
                        weights[(i, j) if i < j else (j, i)] = area
                        edges.append((area, hd, i, j))
                        del rj
                    del ri
            elif cands:
                need = sorted({i for i, _, _ in cands} | {j for _, j, _ in cands})
                store.prefetch(need)
                if workers > 1 and len(cands) > 1:
                    with ThreadPoolExecutor(max_workers=min(workers, len(cands))) as ex:
                        results = list(ex.map(
                            lambda t: (_changed_px(store.get(t[0]), store.get(t[1])), t[2], t[0], t[1]), cands))
                    for area, hd, i, j in results:
                        weights[(i, j) if i < j else (j, i)] = area
                        edges.append((area, hd, i, j))
                else:
                    for i, j, hd in cands:
                        area = _changed_px(store.get(i), store.get(j))
                        weights[(i, j) if i < j else (j, i)] = area
                        edges.append((area, hd, i, j))
            edges.sort()
            uf = list(range(n))

            def find(x):
                while uf[x] != x:
                    uf[x] = uf[uf[x]]
                    x = uf[x]
                return x

            adj = [[] for _ in range(n)]
            for area, hd, i, j in edges:
                ri, rj = find(i), find(j)
                if ri != rj:
                    uf[ri] = rj
                    adj[i].append((j, area))
                    adj[j].append((i, area))
            seen = set()
            for i in ids:
                if i in seen:
                    continue
                comp, stack = [], [i]
                seen.add(i)
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    for v, _ in adj[u]:
                        if v not in seen:
                            seen.add(v)
                            stack.append(v)
                root = min(comp, key=lambda k: (entries[k]["size"], k))
                roots.append(root)
                q = deque([root])
                vis = {root}
                while q:
                    u = q.popleft()
                    for v, _ in sorted(adj[u], key=lambda t: (t[1], t[0])):
                        if v not in vis:
                            vis.add(v)
                            parent[v] = u
                            q.append(v)
                if compute_bbox:
                    nodes = [v for v in comp if parent[v] != -1]
                    if low_memory:
                        for v in nodes:
                            p = parent[v]
                            cv, pv = _load_raw(entries[v]), _load_raw(entries[p])
                            bb, ab = _bboxes(cv, pv, w, h)
                            bbox = _union_bbox(bb, ab)
                            full = bool(entries[v]["has_alpha"] and bbox and _zero_target_changed(cv, pv))
                            bbox_info[v] = (bbox, full)
                            del cv, pv
                    elif nodes:
                        need = sorted({v for v in nodes} | {parent[v] for v in nodes})
                        store.prefetch(need)

                        def box(v):
                            p = parent[v]
                            cv, pv = store.get(v), store.get(p)
                            bb, ab = _bboxes(cv, pv, w, h)
                            bbox = _union_bbox(bb, ab)
                            full = bool(entries[v]["has_alpha"] and bbox and _zero_target_changed(cv, pv))
                            return v, (bbox, full)

                        if workers > 1 and len(nodes) > 1:
                            with ThreadPoolExecutor(max_workers=min(workers, len(nodes))) as ex:
                                for v, info in ex.map(box, nodes):
                                    bbox_info[v] = info
                        else:
                            for v in nodes:
                                bbox_info[v] = box(v)[1]
        finally:
            if store is not None:
                store.close()
    roots.sort()
    return parent, roots, weights, bbox_info


def _needs_reorder(entries, ids):
    """Cheap thumbnail precheck: a near-identical pair (mean gray diff <=1.5) >5 frames apart in path order."""
    n = len(ids)
    if n <= 6:
        return False
    th = np.stack([entries[i]["thumb"] for i in ids]).astype(np.float32, copy=False)
    for a in range(n - 6):
        d = np.abs(th[a + 6:] - th[a]).mean(axis=(1, 2))
        if bool((d <= 1.5).any()):
            return True
    return False


def _group_order(entries, parent, weights, ids, w, h):
    """Keep path order unless a near-identical pair (<=5% pixels) is >5 frames apart.

    x265's default reference window already covers close pairs in path order; only reorder by
    the similarity tree when it cannot reach them, which is where reordering actually saves bits.
    """
    pos = {i: k for k, i in enumerate(ids)}
    npix = w * h
    for i in ids:
        p = parent[i]
        if p != -1 and weights.get((min(i, p), max(i, p)), npix) <= npix * 0.05 and abs(pos[i] - pos[p]) > 5:
            return _preorder(parent, weights, ids)
    return list(ids)


def _preorder(parent, weights, ids):
    """DFS preorder of the similarity tree, rooted at the first image of each component in path order."""
    adj = {i: [] for i in ids}
    for i in ids:
        if parent[i] != -1:
            wt = weights.get((min(i, parent[i]), max(i, parent[i])), 0)
            adj[i].append((parent[i], wt))
            adj[parent[i]].append((i, wt))
    for u in adj:
        adj[u].sort(key=lambda t: (t[1], t[0]))
    order, seen = [], set()
    for r in ids:  # ids are in path order; first unseen node is the component's path-first root
        if r in seen:
            continue
        stack = [r]
        seen.add(r)
        while stack:
            u = stack.pop()
            order.append(u)
            for v, _ in reversed(adj[u]):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
    return order
