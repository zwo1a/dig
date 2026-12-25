#!/usr/bin/env python3
"""Restoring images from expanded *_dig archives and verifying pixel SHA-256."""
import shutil
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import (FFMPEG, OUT_FORMATS, _cleanup_output, _ensure_empty_dir, _load_archive, _run, _sha,
                     _tmpdir, _workers)
from .media import _write_ffmpeg
from .png import png_write


def _delta_cmd(parent_raw, layer_path, w, h, x, y, bw, bh, full):
    """ffmpeg command applying one delta layer to the parent raw RGBA; caller appends output path or pipe:1."""
    inp = ["-f", "rawvideo", "-pix_fmt", "rgba", "-s", "%dx%d" % (w, h), "-i", str(parent_raw),
           "-i", str(layer_path)]
    g = ["[0:v]format=rgba,split=2[pr][pa];[pr]format=gbrp[prgb];[pa]alphaextract,format=gray[paa]",
         "[1:v]format=rgba,crop=%d:%d:0:0,pad=%d:%d:%d:%d:color=black@0[dp]" % (bw, bh, w, h, x, y)]
    if full:
        g.append("[dp]format=rgba,split=2[dpr][dpa];[dpr]format=gbrp[dr];[dpa]alphaextract,format=gray[da]")
        g.append("color=white:s=%dx%d:r=1,format=gray,pad=%d:%d:%d:%d:color=black,split=2[mk][ml]" % (bw, bh, w, h, x, y))
    else:
        g.append("[dp]split=4[mr][ma][mp][mq]")
        g.append("[mr]format=gbrap,extractplanes=planes=r+g+b[r][g][b];"
                 "[r][g]blend=all_mode=lighten:shortest=1[rg];[rg][b]blend=all_mode=lighten:shortest=1[rgb];"
                 "[ma]alphaextract[a];[rgb][a]blend=all_mode=lighten:shortest=1[mx];"
                 "[mx]lut=y='if(gt(val,0),255,0)',format=gray,split=2[mk][ml]")
        g.append("[mp]format=gbrp[dr];[mq]alphaextract[da]")
    g.append("[prgb][dr][mk]maskedmerge,format=gbrp[or];[paa][da][ml]maskedmerge,format=gray[oa];"
             "[or][oa]alphamerge,format=rgba[out]")
    return [FFMPEG, "-v", "error", "-y"] + inp + ["-filter_complex", ";".join(g), "-map", "[out]", "-frames:v", "1",
                                                  "-f", "rawvideo", "-pix_fmt", "rgba"]


def _dest_for(rel, src_ext, fmt):
    if fmt == "orig":
        return Path(rel), src_ext
    if fmt == "png":
        return (Path(rel), ".png") if src_ext == ".png" else (Path(rel + ".png"), ".png")
    ext = ".jpg" if fmt == "jpeg" else "." + fmt
    return Path(rel + ext), ext


def _write_image(out_dir, L, m, raw, fmt, ffmpeg_args=None, ffmpeg_filter=None):
    dest, ext = _dest_for(L["path"], m["ext"], fmt)
    dest = (Path(out_dir) / dest).resolve()
    if Path(out_dir).resolve() not in dest.parents and dest != Path(out_dir).resolve():
        raise RuntimeError("unsafe output path: %s" % L["path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    if ext == ".png" and not ffmpeg_filter:
        png_write(dest, raw, m["w"], m["h"], m["meta"] if m["ext"] == ".png" else None)
    else:
        # --ffmpeg-filter on PNG routes through ffmpeg (PNG metadata chunks are then not re-inserted).
        _write_ffmpeg(dest, raw, m["w"], m["h"], ext, m["has_alpha"], ffmpeg_args, ffmpeg_filter)
    return dest


# ---------------------------------------------------------------- restore: HEVC video

def _read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return bytes(buf)


def _video_decode_cmd(archive_dir, G):
    W, H = G["w"], G["h"]
    inputs = ["-i", str(archive_dir / G["rgb"])]
    if G.get("alpha"):
        inputs += ["-i", str(archive_dir / G["alpha"])]
        graph = ("[0:v]crop=%d:%d:0:0,format=rgb24[r];[1:v]crop=%d:%d:0:0,format=gray[a];"
                 "[r][a]alphamerge,format=rgba[out]" % (W, H, W, H))
        return [FFMPEG, "-v", "error"] + inputs + ["-filter_complex", graph, "-map", "[out]",
                                                   "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]
    return [FFMPEG, "-v", "error"] + inputs + ["-vf", "crop=%d:%d:0:0,format=rgba" % (W, H),
                                               "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]


def _restore_video(archive_dir, meta, layers, out_dir, fmt, log, ffmpeg_args=None, ffmpeg_filter=None):
    archive_dir = Path(archive_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    ids_all = sorted(layers["images"], key=int)
    workers = _workers()
    pending = deque()
    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        for gid, G in layers["groups"].items():
            cmd = _video_decode_cmd(archive_dir, G)
            W, H = G["w"], G["h"]
            ids = G["ids"]
            fsz = W * H * 4
            errf = tempfile.TemporaryFile()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf)
            k = 0
            try:
                while k < len(ids):
                    frame = _read_exact(proc.stdout, fsz)
                    if not frame:
                        break
                    if len(frame) != fsz:
                        raise RuntimeError("video frame count mismatch in group %s: truncated frame %d" % (gid, k))
                    sid = ids[k]
                    m = meta["images"][sid]
                    L = layers["images"][sid]
                    if _sha(frame) != m["pixel_sha256"]:
                        raise RuntimeError("pixel hash mismatch for %s" % L["path"])
                    pending.append((ex.submit(_write_image, out_dir, L, m, frame, fmt, ffmpeg_args, ffmpeg_filter),
                                    L["path"]))
                    while len(pending) >= workers:
                        pending.popleft()[0].result()
                    ok += 1
                    k += 1
                    log("  [%d/%d] %s" % (ok, len(ids_all), L["path"]))
                    del frame
                extra = proc.stdout.read(1)
                errf.seek(0)
                err = errf.read()
                rc = proc.wait()
                if rc:
                    raise RuntimeError("ffmpeg failed decoding group %s:\n%s" % (gid, err.decode(errors="replace")[-800:]))
                if k != len(ids) or extra:
                    raise RuntimeError("video frame count mismatch in group %s: got %d frames, expected %d" % (gid, k, len(ids)))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
                errf.close()
        while pending:
            pending.popleft()[0].result()
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    if ok != len(ids_all):
        raise RuntimeError("archive lists %d images but groups decode %d" % (len(ids_all), ok))
    return ok


# ---------------------------------------------------------------- restore: JXL delta tree

def _jxl_layer_raw(archive_dir, meta, layers, sid, raw_of):
    """Decode one JXL layer (root, delta or duplicate) to raw RGBA and verify its pixel SHA-256."""
    L, m = layers["images"][sid], meta["images"][sid]
    W, H = m["w"], m["h"]
    pid = L["parent"]
    if pid == -1:
        raw = _run([FFMPEG, "-v", "error", "-y", "-i", str(archive_dir / L["image"]), "-frames:v", "1",
                    "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
    elif L.get("image") is None:
        if m["pixel_sha256"] != meta["images"][str(pid)]["pixel_sha256"]:
            raise RuntimeError("pixel hash mismatch for %s" % L["path"])
        raw = raw_of[str(pid)].read_bytes()
    else:
        x, y, bw, bh = L["bbox"]
        raw = _run(_delta_cmd(raw_of[str(pid)], archive_dir / L["image"], W, H, x, y, bw, bh,
                              bool(L.get("full"))) + ["pipe:1"])
    if len(raw) != W * H * 4:
        raise RuntimeError("decoded raw size mismatch for %s" % L["path"])
    if _sha(raw) != m["pixel_sha256"]:
        raise RuntimeError("pixel hash mismatch for %s" % L["path"])
    return raw


def _restore_jxl(archive_dir, meta, layers, out_dir, fmt, log, t0, ffmpeg_args=None, ffmpeg_filter=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpdir = _tmpdir("restore")
    ids = sorted(layers["images"], key=int)
    imgs_l = layers["images"]
    ok = 0
    pending = deque()
    write_workers = min(2, _workers())
    ex = ThreadPoolExecutor(max_workers=write_workers)
    try:
        children = {}
        for sid in ids:
            p = imgs_l[sid]["parent"]
            if p != -1:
                children.setdefault(str(p), []).append(sid)
        roots = [sid for sid in ids if imgs_l[sid]["parent"] == -1]
        order, stack = [], list(reversed(roots))
        while stack:
            sid = stack.pop()
            order.append(sid)
            for c in reversed(children.get(sid, [])):
                stack.append(c)
        if len(order) != len(ids):
            raise RuntimeError("archive has images with missing parents")
        raw_of = {}
        for sid in order:
            L, m = imgs_l[sid], meta["images"][sid]
            keep = bool(children.get(sid))
            rp = tmpdir / ("raw_%s.rgba" % sid)
            raw = _jxl_layer_raw(archive_dir, meta, layers, sid, raw_of)
            if keep:
                rp.write_bytes(raw)  # spool parent raw for its children
                raw_of[sid] = rp
            # Decode stays serial (ffmpeg filters already use all cores); image encoding runs
            # in the background so PNG compression overlaps the next layer's decode.
            pending.append(ex.submit(_write_image, out_dir, L, m, raw, fmt, ffmpeg_args, ffmpeg_filter))
            del raw
            while len(pending) >= write_workers:
                pending.popleft().result()
            ok += 1
            log("  [%d/%d] %s" % (ok, len(ids), L["path"]))
        while pending:
            pending.popleft().result()
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(tmpdir, ignore_errors=True)
    if ok != len(ids):
        raise RuntimeError("archive lists %d images but only %d were reconstructed" % (len(ids), ok))
    stats = {"codec": "jxl", "images": ok, "format": fmt,
             "restore_seconds": round(time.time() - t0, 3), "verified": True}
    log("restored %d images to %s and verified pixel SHA-256 in %.2fs" % (ok, out_dir, stats["restore_seconds"]))
    return stats


def restore(archive_dir, out_dir, fmt="png", log=print, ffmpeg_args=None, ffmpeg_filter=None):
    if fmt not in OUT_FORMATS:
        raise ValueError("unsupported output format: %s (choose from %s)" % (fmt, ", ".join(OUT_FORMATS)))
    t0 = time.time()
    archive_dir = Path(archive_dir)
    meta, layers = _load_archive(archive_dir)
    out_dir = Path(out_dir)
    _ensure_empty_dir(out_dir)
    existed = out_dir.exists()
    try:
        if meta["codec"] == "hevc":
            ok = _restore_video(archive_dir, meta, layers, out_dir, fmt, log, ffmpeg_args, ffmpeg_filter)
            stats = {"codec": "hevc", "images": ok, "format": fmt,
                     "restore_seconds": round(time.time() - t0, 3), "verified": True}
            log("restored %d images to %s and verified pixel SHA-256 in %.2fs" % (ok, out_dir, stats["restore_seconds"]))
            return stats
        return _restore_jxl(archive_dir, meta, layers, out_dir, fmt, log, t0, ffmpeg_args, ffmpeg_filter)
    except BaseException:
        _cleanup_output(out_dir, existed)
        raise


def _restore_one_jxl(archive_dir, meta, layers, out_dir, fmt, sid, ffmpeg_args=None, ffmpeg_filter=None):
    imgs = layers["images"]
    chain, cur, seen = [], sid, set()
    while True:
        if cur not in imgs:
            raise RuntimeError("archive has images with missing parents")
        if cur in seen:
            raise RuntimeError("archive has a parent cycle")
        seen.add(cur)
        chain.append(cur)
        pid = imgs[cur]["parent"]
        if pid == -1:
            break
        cur = str(pid)
    chain.reverse()
    tmpdir = _tmpdir("restore")
    try:
        raw_of = {}
        for nid in chain:
            raw = _jxl_layer_raw(archive_dir, meta, layers, nid, raw_of)
            if nid == chain[-1]:
                return _write_image(out_dir, imgs[nid], meta["images"][nid], raw, fmt, ffmpeg_args, ffmpeg_filter)
            rp = tmpdir / ("raw_%s.rgba" % nid)
            rp.write_bytes(raw)
            raw_of[nid] = rp
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _restore_one_video(archive_dir, meta, layers, out_dir, fmt, sid, ffmpeg_args=None, ffmpeg_filter=None):
    L, m = layers["images"][sid], meta["images"][sid]
    gid = str(L["group"])
    G = layers["groups"][gid]
    k_target = int(L["frame"])
    W, H = G["w"], G["h"]
    fsz = W * H * 4
    errf = tempfile.TemporaryFile()
    proc = subprocess.Popen(_video_decode_cmd(archive_dir, G), stdout=subprocess.PIPE, stderr=errf)
    try:
        frame = b""
        for k in range(k_target + 1):
            frame = _read_exact(proc.stdout, fsz)
            if len(frame) != fsz:
                errf.seek(0)
                err = errf.read().decode(errors="replace")[-800:]
                raise RuntimeError("video frame count mismatch in group %s: missing frame %d\n%s" % (gid, k, err))
        if _sha(frame) != m["pixel_sha256"]:
            raise RuntimeError("pixel hash mismatch for %s" % L["path"])
        return _write_image(out_dir, L, m, frame, fmt, ffmpeg_args, ffmpeg_filter)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        errf.close()


def _restore_one(archive_dir, out_dir, fmt, image_id, log=print, ffmpeg_args=None, ffmpeg_filter=None):
    """Reconstruct a single image (and only its ancestor chain) into out_dir; returns the output path."""
    if fmt not in OUT_FORMATS:
        raise ValueError("unsupported output format: %s (choose from %s)" % (fmt, ", ".join(OUT_FORMATS)))
    archive_dir = Path(archive_dir)
    meta, layers = _load_archive(archive_dir)
    sid = str(image_id)
    if sid not in layers["images"]:
        ids = sorted(layers["images"], key=int)
        raise ValueError("image id %s not in archive (available: %s)" % (image_id, ", ".join(ids) or "none"))
    out_dir = Path(out_dir)
    _ensure_empty_dir(out_dir)
    existed = out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if meta["codec"] == "hevc":
            dest = _restore_one_video(archive_dir, meta, layers, out_dir, fmt, sid, ffmpeg_args, ffmpeg_filter)
        else:
            dest = _restore_one_jxl(archive_dir, meta, layers, out_dir, fmt, sid, ffmpeg_args, ffmpeg_filter)
        log("  restored %s" % dest)
        return dest
    except BaseException:
        _cleanup_output(out_dir, existed)
        raise
