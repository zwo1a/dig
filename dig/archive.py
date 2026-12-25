#!/usr/bin/env python3
"""Scanning input images and building expanded *_dig archives (JXL delta tree / HEVC video)."""
import hashlib
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .common import (CODECS, FFMPEG, FORMAT, INPUT_EXTS, X265_PARAMS, _cleanup_output, _ensure_empty_dir,
                     _load_archive, _run, _sha, _tmpdir, _workers)
from .forest import _dhash_raw, _group_order, _needs_reorder, _thumb_raw, build_forest
from .media import (_dedupe_layer, _encode_jxl, _graph_delta, _graph_root, _png_seq_frame,
                    _png_seq_frames, decode_raw, probe_size)
from .png import png_meta_from_bytes


def _natural_key(text):
    """Sort key comparing digit runs numerically (1.png, 2.png, ..., 10.png)."""
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in re.split(r"(\d+)", text) if p)


def _scan_one(idx, p, input_dir, tmpdir):
    ext = p.suffix.lower()
    if ext == ".png":
        data = p.read_bytes()  # one read feeds metadata parsing and file SHA-256
        meta = png_meta_from_bytes(data, p)
        if meta["ihdr"][2] > 8:
            raise ValueError("unsupported %d-bit PNG (only <=8-bit is stored losslessly): %s" % (meta["ihdr"][2], p))
        w, h = meta["ihdr"][0], meta["ihdr"][1]
        size, file_sha = len(data), _sha(data)
        del data
    else:
        meta = None
        w, h = probe_size(p)
        with open(p, "rb") as f:
            file_sha = hashlib.file_digest(f, "sha256").hexdigest()
        size = p.stat().st_size
    raw = decode_raw(p, w, h)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
    opaque = bool((arr[..., 3] == 255).all())
    e = {
        "id": idx, "path": p.relative_to(input_dir).as_posix(), "src": p, "ext": ext,
        "w": w, "h": h, "size": size,
        "file_sha256": file_sha, "pixel_sha256": _sha(raw),
        "has_alpha": not opaque, "meta": meta, "hash": _dhash_raw(raw, w, h), "thumb": _thumb_raw(raw, w, h),
    }
    if tmpdir is not None:
        rp = tmpdir / ("raw_%04d.rgba" % idx)
        rp.write_bytes(raw)
        e["raw_path"] = rp
    return e, opaque


def _scan(input_dir, log, tmpdir=None, workers=1):
    input_dir = Path(input_dir)
    files = sorted([p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in INPUT_EXTS],
                   key=lambda p: _natural_key(p.relative_to(input_dir).as_posix()))
    if not files:
        return []
    results = [None] * len(files)

    def work(k):
        e, opaque = _scan_one(k, files[k], input_dir, tmpdir)
        return k, e, opaque

    if workers > 1 and len(files) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(files))) as ex:
            for k, e, opaque in ex.map(work, range(len(files))):
                results[k] = (e, opaque)
                log("  scanned [%d] %s (%dx%d%s)" % (k + 1, e["path"], e["w"], e["h"], ", alpha" if not opaque else ""))
    else:
        for k in range(len(files)):
            _, e, opaque = work(k)
            results[k] = (e, opaque)
            log("  scanned [%d] %s (%dx%d%s)" % (k + 1, e["path"], e["w"], e["h"], ", alpha" if not opaque else ""))
    return [r[0] for r in results]


def _write_jsons(out_dir, meta_json, layers_json):
    (out_dir / "meta.json").write_text(json.dumps(meta_json, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "layers.json").write_text(json.dumps(layers_json, ensure_ascii=False, indent=1), encoding="utf-8")


def _meta_json(codec, opts, entries):
    # Runtime-only strategy flags do not change the archive format; keep opts stable for identical output.
    stored_opts = {k: v for k, v in opts.items() if k not in ("low_memory", "no_reorder")}
    return {
        "format": FORMAT, "version": 3, "codec": codec, "opts": stored_opts, "created": int(time.time()),
        "images": {str(i): {"w": e["w"], "h": e["h"], "size": e["size"], "ext": e["ext"],
                            "has_alpha": e["has_alpha"], "pixel_sha256": e["pixel_sha256"],
                            "file_sha256": e["file_sha256"], "meta": e["meta"]}
                   for i, e in enumerate(entries)},
    }


# ---------------------------------------------------------------- archive: JXL delta archive

def _archive_jxl(input_dir, out_dir, opts, log, ffmpeg_args=None, ffmpeg_filter=None):
    t0 = time.time()
    effort = int(opts.get("effort", 9))
    low_memory = bool(opts.get("low_memory"))
    # Default mode keeps no raw spool: build_forest decodes one size group at a time in parallel
    # (much faster than writing/reading hundreds of MB to temp disk). Low-memory mode spools raw
    # to disk so pairs can be streamed with a small RAM footprint.
    tmp = _tmpdir("archive") if low_memory else None
    try:
        entries = _scan(input_dir, log, tmp, workers=1 if low_memory else _workers())
        if not entries:
            raise ValueError("no supported image files under %s" % input_dir)
        t_scan = time.time() - t0
        t_tree0 = time.time()
        parent, roots, _, bbox_info = build_forest(entries, opts, log, low_memory=low_memory, compute_bbox=True)
        t_tree = time.time() - t_tree0
        log("scanned %d images in %.2fs; roots=%d; similarity-hash forest in %.2fs" % (len(entries), t_scan, len(roots), t_tree))
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)  # raw spool is no longer needed once bboxes are known

        out_dir.mkdir(parents=True, exist_ok=True)
        img_dir = out_dir / "images"
        img_dir.mkdir(exist_ok=True)
        layers = {}
        seen = {}
        # Layer encoding stays serial: libjxl already uses all cores per layer, and parallel
        # ffmpeg/libjxl processes measured ~3.6x slower on a 4-core machine.
        for i, e in enumerate(entries):
            w, h, pid = e["w"], e["h"], parent[i]
            pre = "%04d" % i
            layer = {"path": e["path"], "parent": pid, "image": None, "bbox": None, "full": False}
            reused = False
            if pid < 0:
                if e["has_alpha"]:
                    paths = _encode_jxl([e["src"]], _graph_root(True), [("rgba", "rgba", pre)], img_dir, effort,
                                        ffmpeg_args, ffmpeg_filter)
                else:
                    paths = _encode_jxl([e["src"]], _graph_root(False), [("rgb", "rgb24", pre)], img_dir, effort,
                                        ffmpeg_args, ffmpeg_filter)
                layer["image"], reused = _dedupe_layer(paths[0], seen)
            else:
                p = entries[pid]
                bbox, full = bbox_info[i]
                if bbox:
                    x, y, bw, bh = bbox
                    if full:
                        # changed pixel target is transparent black: collides with the unchanged marker,
                        # so this rare layer stores the whole bbox instead of a sparse delta.
                        graph = "[0:v]format=rgba,crop=%d:%d:%d:%d[dm]" % (bw, bh, x, y)
                    else:
                        graph = _graph_delta(bw, bh, x, y)
                    paths = _encode_jxl([e["src"], p["src"]], graph, [("dm", "rgba", pre)], img_dir, effort,
                                        ffmpeg_args, ffmpeg_filter)
                    layer["image"], reused = _dedupe_layer(paths[0], seen)
                    layer["bbox"], layer["full"] = bbox, full
            layers[str(i)] = layer
            log("  [%d/%d] %s%s%s" % (i + 1, len(entries), e["path"],
                                      " <- parent" if pid >= 0 else " (root)",
                                      " (shares %s)" % layer["image"] if reused else ""))

        _write_jsons(out_dir, _meta_json("jxl", opts, entries),
                     {"format": FORMAT, "version": 3, "codec": "jxl", "roots": roots, "images": layers})
        return _finish_stats(out_dir, entries, "jxl", len(roots), t0, t_scan, t_tree, log)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- archive: HEVC continuous video

def _prep_frames(entries, ordered, rgb_dir, alpha_dir, workers):
    """Prepare per-frame PNGs for x265: hardlink PNG RGB, extract alpha and convert non-PNG in parallel."""
    jobs = []
    for k, i in enumerate(ordered):
        src = entries[i]["src"]
        rgb_dst = rgb_dir / ("%03d.png" % k)
        if src.suffix.lower() == ".png":
            try:
                os.link(src, rgb_dst)
            except OSError:
                shutil.copyfile(src, rgb_dst)
            if alpha_dir is not None:
                jobs.append((src, None, alpha_dir / ("%03d.png" % k)))
        else:
            jobs.append((src, rgb_dst, alpha_dir / ("%03d.png" % k) if alpha_dir is not None else None))

    def run(job):
        src, rgb_dst, alpha_dst = job
        if rgb_dst is None:
            _png_seq_frame(src, alpha_dst, True)
        else:
            _png_seq_frames(src, rgb_dst, alpha_dst)

    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            list(ex.map(run, jobs))
    else:
        for job in jobs:
            run(job)


def _archive_video(input_dir, out_dir, opts, log, ffmpeg_args=None, ffmpeg_filter=None):
    t0 = time.time()
    low_memory = bool(opts.get("low_memory"))
    workers = 1 if low_memory else _workers()
    scan_tmp = _tmpdir("scan") if low_memory else None
    try:
        entries = _scan(input_dir, log, scan_tmp, workers=workers)
        if not entries:
            raise ValueError("no supported image files under %s" % input_dir)
        t_scan = time.time() - t0
        groups = {}
        for i, e in enumerate(entries):
            groups.setdefault((e["w"], e["h"]), []).append(i)
        t_tree0 = time.time()
        if opts.get("no_reorder"):
            reorder = set()
        else:
            reorder = {key for key, ids in groups.items() if len(ids) > 1 and _needs_reorder(entries, ids)}
        if reorder:
            parent, _, weights, _ = build_forest(entries, opts, log, only_groups=reorder, low_memory=low_memory)
        else:
            parent, weights = [-1] * len(entries), {}
        t_tree = time.time() - t_tree0
    finally:
        if scan_tmp is not None:
            shutil.rmtree(scan_tmp, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(exist_ok=True)
    work = _tmpdir("video")
    images, gmeta = {}, {}
    try:
        for gid, ((w, h), ids) in enumerate(groups.items()):
            ordered = _group_order(entries, parent, weights, ids, w, h) if (w, h) in reorder else list(ids)
            rgb_dir = work / ("g%d_rgb" % gid)
            rgb_dir.mkdir()
            has_alpha = any(entries[i]["has_alpha"] for i in ids)
            alpha_dir = work / ("g%d_alpha" % gid) if has_alpha else None
            if alpha_dir is not None:
                alpha_dir.mkdir()
            _prep_frames(entries, ordered, rgb_dir, alpha_dir, workers)
            rgb_rel = "videos/g%d_rgb.mkv" % gid
            # shortcut: x265 placebo rejects very small frames, so pad those groups to 64x64 and crop on restore.
            ew, eh = max(w, 64), max(h, 64)
            vf_parts = []
            if (ew, eh) != (w, h):
                vf_parts.append("pad=%d:%d:0:0:color=black" % (ew, eh))
            if ffmpeg_filter:
                vf_parts.append(ffmpeg_filter)
            vf = ["-vf", ",".join(vf_parts)] if vf_parts else []
            log("  [group %d] %dx%d, %d frames (%s), encoding RGB video (x265 lossless placebo)..." % (gid, w, h, len(ordered), "similarity order" if (w, h) in reorder else "path order"))
            # x265 placebo already saturates all cores; group encodes stay serial to avoid oversubscription.
            _run([FFMPEG, "-v", "error", "-y", "-framerate", "1", "-i", str(rgb_dir / "%03d.png"),
                  "-r", "1"] + vf + ["-pix_fmt", "gbrp", "-c:v", "libx265", "-x265-params", X265_PARAMS,
                  "-preset", "placebo"] + list(ffmpeg_args or []) + [str(out_dir / rgb_rel)])
            alpha_rel = None
            if has_alpha:
                alpha_rel = "videos/g%d_alpha.mkv" % gid
                log("  [group %d] encoding alpha video..." % gid)
                _run([FFMPEG, "-v", "error", "-y", "-framerate", "1", "-i", str(alpha_dir / "%03d.png"),
                      "-r", "1"] + vf + ["-pix_fmt", "gray", "-c:v", "libx265", "-x265-params", X265_PARAMS,
                      "-preset", "placebo"] + list(ffmpeg_args or []) + [str(out_dir / alpha_rel)])
            gmeta[str(gid)] = {"w": w, "h": h, "rgb": rgb_rel, "alpha": alpha_rel, "ids": [str(i) for i in ordered]}
            for k, i in enumerate(ordered):
                images[str(i)] = {"path": entries[i]["path"], "parent": -1, "group": gid, "frame": k}
    finally:
        shutil.rmtree(work, ignore_errors=True)

    _write_jsons(out_dir, _meta_json("hevc", opts, entries),
                 {"format": FORMAT, "version": 3, "codec": "hevc", "roots": [e["id"] for e in entries],
                  "images": images, "groups": gmeta})
    return _finish_stats(out_dir, entries, "hevc", len(entries), t0, t_scan, t_tree, log)


def _finish_stats(out_dir, entries, codec, roots, t0, t_scan, t_tree, log):
    all_files = [p for p in out_dir.rglob("*") if p.is_file()]
    archive_bytes = sum(p.stat().st_size for p in all_files)
    total_in = sum(e["size"] for e in entries)
    stats = {
        "codec": codec, "images": len(entries), "roots": roots, "files": len(all_files),
        "input_bytes": total_in, "archive_bytes": archive_bytes,
        "archive_seconds": round(time.time() - t0, 3), "scan_seconds": round(t_scan, 3), "tree_seconds": round(t_tree, 3),
        "ratio": round(total_in / archive_bytes, 3), "archive_dir": str(out_dir),
    }
    log("archived %d images -> %s  %.2f MB -> %.2f MB (%.2fx) in %.2fs" % (
        len(entries), out_dir, total_in / 1e6, archive_bytes / 1e6, stats["ratio"], stats["archive_seconds"]))
    return stats


def archive(codec, input_dir, out_dir, opts=None, log=print, ffmpeg_args=None, ffmpeg_filter=None):
    if codec not in CODECS:
        raise ValueError("unknown codec: %s" % codec)
    opts = dict(opts or {})
    out_dir = Path(out_dir)
    _ensure_empty_dir(out_dir)
    existed = out_dir.exists()
    try:
        if codec == "jxl":
            return _archive_jxl(input_dir, out_dir, opts, log, ffmpeg_args, ffmpeg_filter)
        return _archive_video(input_dir, out_dir, opts, log, ffmpeg_args, ffmpeg_filter)
    except BaseException:
        _cleanup_output(out_dir, existed)
        raise


def archive_info(path):
    path = Path(path)
    meta, layers = _load_archive(path)
    files = [p for p in path.rglob("*") if p.is_file()]
    entries = []
    for sid in sorted(layers["images"], key=int):
        L, m = layers["images"][sid], meta["images"][sid]
        e = {"id": int(sid), "path": L["path"], "w": m["w"], "h": m["h"], "has_alpha": m["has_alpha"]}
        if meta["codec"] == "jxl":
            e.update({"parent": L["parent"], "bbox": L["bbox"], "image": L["image"], "full": L.get("full", False)})
        else:
            e.update({"group": L["group"], "frame": L["frame"]})
        entries.append(e)
    return {
        "format": meta.get("format"), "version": meta.get("version"), "codec": meta["codec"], "opts": meta.get("opts"),
        "images": len(entries), "roots": layers.get("roots"), "files": len(files),
        "archive_bytes": sum(p.stat().st_size for p in files), "entries": entries,
    }
