#!/usr/bin/env python3
"""ffmpeg/ffprobe helpers: probing, decoding, filtergraphs, JXL encoding, lossless output conversion."""
import hashlib
from pathlib import Path

from .common import FFMPEG, FFPROBE, _run


def probe_size(path):
    out = _run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                "-of", "csv=p=0:s=,", str(path)])
    parts = out.decode().strip().splitlines()[0].split(",")
    return int(parts[0]), int(parts[1])


def decode_raw(path, w, h):
    """Decode first frame to RGBA8 via ffmpeg (lossless inputs: PNG, BMP, TIFF, JXL)."""
    raw = _run([FFMPEG, "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
    if len(raw) != w * h * 4:
        raise RuntimeError("unexpected raw size for %s: %d != %d" % (path, len(raw), w * h * 4))
    return raw


def _graph_root(alpha):
    return "[0:v]format=rgba[rgba]" if alpha else "[0:v]format=gbrp[rgb]"


def _graph_delta(w, h, x, y):
    """RGBA delta: changed pixels = target RGBA, unchanged = transparent black."""
    return ("[0:v]format=rgba,crop=%d:%d:%d:%d,split=3[c1][c2][c3];"
            "[1:v]format=rgba,crop=%d:%d:%d:%d,split=2[p1][p2];"
            "[c1][p1]blend=all_mode=difference:shortest=1,format=gbrap,extractplanes=planes=r+g+b[r][g][b];"
            "[r][g]blend=all_mode=lighten:shortest=1[rg];[rg][b]blend=all_mode=lighten:shortest=1[rgb];"
            "[c3]alphaextract[ca1];[p2]alphaextract[pa];"
            "[ca1][pa]blend=all_mode=difference:shortest=1,format=gray[adiff];"
            "[rgb][adiff]blend=all_mode=lighten:shortest=1[mx];"
            "[mx]lut=y='if(gt(val,0),255,0)',format=gray,split[m1][m2];"
            "color=black:s=%dx%d:r=1,format=gbrp[blkr];[c2]format=rgba,split[c2r][c2a];[c2r]format=gbrp[crgb];[c2a]alphaextract[ca];"
            "[blkr][crgb][m1]maskedmerge,format=gbrp[drgb];"
            "color=black:s=%dx%d:r=1,format=gray[blka];[blka][ca][m2]maskedmerge,format=gray[da];"
            "[drgb]format=rgb24[r2];[da]format=gray[a2];[r2][a2]alphamerge,format=rgba[dm]"
            % (w, h, x, y, w, h, x, y, w, h, w, h))


def _encode_jxl(inputs, graph, outputs, out_dir, effort, extra_args=None, extra_filter=None):
    """outputs: [(label, pix_fmt, basename)]; one ffmpeg pass encodes every mapped output into out_dir."""
    in_args = []
    for p in inputs:
        in_args += ["-i", str(p)]
    if extra_filter:
        parts, mapped = [graph], []
        for idx, (label, pix, name) in enumerate(outputs):
            out_label = "ffout%d" % idx
            parts.append("[%s]%s[%s]" % (label, extra_filter, out_label))
            mapped.append((out_label, pix, name))
        graph, outputs = ";".join(parts), mapped
    cmd = [FFMPEG, "-v", "error", "-y"] + in_args + ["-filter_complex", graph]
    paths = []
    for label, pix, name in outputs:
        path = Path(out_dir) / (name + ".jxl")
        cmd += ["-map", "[%s]" % label, "-frames:v", "1", "-c:v", "libjxl", "-distance", "0", "-effort", str(effort),
                "-pix_fmt", pix] + list(extra_args or []) + [str(path)]
        paths.append(path)
    _run(cmd)
    return paths


def _dedupe_layer(path, seen):
    """Content-addressed layer storage: identical encoded layers share one file."""
    with open(path, "rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    if h in seen:
        path.unlink()
        return seen[h], True
    seen[h] = "images/" + path.name
    return seen[h], False


def _png_seq_frame(src, dst, alpha_only):
    if alpha_only:
        # format=rgba first: alphaextract fails on opaque RGB/palette PNGs (no alpha plane).
        _run([FFMPEG, "-v", "error", "-y", "-i", str(src), "-frames:v", "1", "-vf", "format=rgba,alphaextract,format=gray", str(dst)])
    else:
        _run([FFMPEG, "-v", "error", "-y", "-i", str(src), "-frames:v", "1", "-vf", "format=rgba", str(dst)])


def _png_seq_frames(src, rgb_dst, alpha_dst):
    """Decode src once and write both the RGB frame and (optional) gray alpha frame as PNG."""
    if alpha_dst is None:
        _png_seq_frame(src, rgb_dst, False)
        return
    _run([FFMPEG, "-v", "error", "-y", "-i", str(src), "-frames:v", "1", "-filter_complex",
          "[0:v]format=rgba,split=2[r][a];[a]alphaextract,format=gray[al]",
          "-map", "[r]", "-frames:v", "1", str(rgb_dst), "-map", "[al]", "-frames:v", "1", str(alpha_dst)])


def _write_ffmpeg(dest, raw, w, h, ext, has_alpha, extra_args=None, extra_filter=None):
    """Encode raw RGBA bytes to another image format via ffmpeg."""
    ext = ext.lower().lstrip(".")
    args = []
    if ext in ("jpg", "jpeg"):
        args = ["-q:v", "2"]
    elif ext == "jxl":
        args = ["-c:v", "libjxl", "-distance", "0", "-effort", "9", "-pix_fmt", "rgba" if has_alpha else "rgb24"]
    elif ext == "webp":
        args = ["-c:v", "libwebp", "-lossless", "1"]
    elif ext in ("bmp", "tif", "tiff", "png"):
        args = ["-pix_fmt", "rgba" if has_alpha else "rgb24"]
    if extra_filter:
        args += ["-vf", extra_filter]
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "%dx%d" % (w, h),
           "-i", "pipe:0"] + args + list(extra_args or []) + [str(dest)]
    _run(cmd, data=raw)
