#!/usr/bin/env python3
"""Shared constants and process/file helpers for dig."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

# Cache root: OS temp dir (tempfile.gettempdir() reads TMPDIR, TEMP, TMP). Relocate it by
# editing TMP_ROOT here or by setting those variables before launch (dig/shell.cmd sets
# them to d:\temp\).
TMP_ROOT = Path(tempfile.gettempdir()) / "dig" / "tmp"
FFMPEG = os.environ.get("DIG_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = os.environ.get("DIG_FFPROBE") or shutil.which("ffprobe") or "ffprobe"
FFPLAY = os.environ.get("DIG_FFPLAY") or shutil.which("ffplay") or "ffplay"
CODECS = {"jxl": "jxl", "hevc": "mkv"}
# Lossless inputs only: lossy inputs would usually grow when stored losslessly.
INPUT_EXTS = {".png", ".bmp", ".tif", ".tiff", ".jxl"}
OUT_FORMATS = ("png", "orig", "jxl", "webp", "bmp", "tiff", "jpg", "jpeg")
X265_PARAMS = "lossless=1:keyint=999999:min-keyint=1"
FORMAT = "dig-expanded"
VERSION = "5.0"


def _workers():
    """Worker cap for parallel scan/restore/tree work: bounded to keep peak RAM reasonable."""
    return max(1, min(4, os.cpu_count() or 1))


def _run(cmd, data=None):
    r = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        raise RuntimeError("command failed: %s\n%s" % (" ".join(map(str, cmd[:12])), r.stderr.decode(errors="replace")[-1200:]))
    return r.stdout


def _spawn(cmd):
    """Run a foreground interactive command (ffplay) without capturing its output."""
    return subprocess.run(cmd)


def _tmpdir(tag):
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - 86400
    for p in TMP_ROOT.iterdir():
        try:
            if p.is_dir() and p.stat().st_mtime < cutoff:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass
    d = TMP_ROOT / ("%s_%d_%s" % (tag, os.getpid(), uuid.uuid4().hex[:8]))
    d.mkdir()
    return d


def _ensure_empty_dir(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError("output directory exists and is not empty: %s" % path)


def _cleanup_output(out_dir, existed):
    """Remove what a failed archive/restore wrote, so a retry is not blocked by partial output."""
    if not out_dir.exists():
        return
    if not existed:
        shutil.rmtree(out_dir, ignore_errors=True)
        return
    for p in out_dir.iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _load_archive(path):
    path = Path(path)
    if not (path / "meta.json").is_file() or not (path / "layers.json").is_file():
        raise ValueError("not a dig archive directory (expected *_dig with meta.json + layers.json): %s" % path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    layers = json.loads((path / "layers.json").read_text(encoding="utf-8"))
    return meta, layers
