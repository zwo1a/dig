#!/usr/bin/env python3
"""Command line interface for dig.py: archive (default JXL), restore, info, view."""
import argparse
import json
import shlex
import sys
from pathlib import Path

from . import core


def _log_fn(quiet):
    if quiet:
        return lambda *a: None

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    return log


def _archive_human(stats):
    return "archived %d images -> %s  %.2f MB -> %.2f MB (%.2fx) in %.2fs" % (
        stats["images"], stats["archive_dir"], stats["input_bytes"] / 1e6, stats["archive_bytes"] / 1e6,
        stats["ratio"], stats["archive_seconds"])


def _restore_human(stats, out_dir):
    return "restored %d images to %s (%s) and verified pixel SHA-256 in %.2fs" % (
        stats["images"], out_dir, stats["format"], stats["restore_seconds"])


def _default_restore_dir(archive):
    p = Path(archive)
    base = p.name[:-4] if p.name.endswith("_dig") else p.stem
    return p.parent / (base + "_restored")


def _dhash_threshold(text):
    v = int(text)
    if not 0 <= v <= 64:
        raise argparse.ArgumentTypeError("must be between 0 and 64")
    return v


def _ffmpeg_args(text):
    try:
        return shlex.split(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError("invalid ffmpeg args: %s" % e)


def _ffmpeg_filter_opt(values):
    vals = [v.strip() for v in (values or []) if v and v.strip()]
    return ",".join(vals) if vals else None


def _print_info(info):
    print("codec   %s" % info["codec"])
    print("format  %s v%s" % (info["format"], info["version"]))
    print("images  %d" % info["images"])
    if info["codec"] == "jxl":
        print("roots   %d" % len(info["roots"] or []))
    print("files   %d" % info["files"])
    print("bytes   %d" % info["archive_bytes"])
    print("opts    %s" % json.dumps(info.get("opts") or {}, ensure_ascii=False))
    if info["codec"] == "jxl":
        print("%-4s %-6s %-26s %-20s %s" % ("id", "parent", "bbox", "image", "path"))
        for e in info["entries"]:
            print("%-4d %-6s %-26s %-20s %s" % (
                e["id"], e["parent"], ",".join(map(str, e["bbox"])) if e["bbox"] else "-", e["image"] or "-", e["path"]))
    else:
        print("%-4s %-6s %-6s %s" % ("id", "group", "frame", "path"))
        for e in info["entries"]:
            print("%-4d %-6d %-6d %s" % (e["id"], e["group"], e["frame"], e["path"]))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = ("archive", "restore", "info", "view")
    if argv and argv[0] not in commands + ("-h", "--help", "-V", "--version"):
        argv = ["archive"] + argv  # archive is the default command
    ap = argparse.ArgumentParser(
        prog="dig.py", description="dig lossless image archive (expanded *_dig directory; JXL delta tree by default, or HEVC video)")
    ap.add_argument("-V", "--version", action="version", version="dig %s" % core.VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("archive", help="create an expanded *_dig archive directory from a directory of lossless images")
    p.add_argument("input_dir")
    p.add_argument("-o", "--output", default=None, help="output *_dig directory (default: <input>_dig next to input)")
    p.add_argument("-e", "--encoder", choices=tuple(core.CODECS), default="jxl",
                   help="encoder: jxl (default, smallest) or hevc (continuous video)")
    p.add_argument("--effort", type=int, choices=range(1, 10), default=None,
                   help="libjxl effort 1..9 (default 9; jxl only)")
    p.add_argument("--dhash-threshold", type=_dhash_threshold, default=None,
                   help="dHash hamming threshold for candidate pairs, 0..64 (default 24)")
    p.add_argument("--no-reorder", action="store_true", help="keep path frame order (hevc only; disable similarity reordering)")
    p.add_argument("-m", "--low-memory", action="store_true",
                   help="stream pair diffs from disk cache (low RAM, identical archive)")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress progress logs on stderr")
    p.add_argument("--json", action="store_true", help="print the result as one JSON line on stdout")
    p.add_argument("--ffmpeg-args", type=_ffmpeg_args, default=None, metavar="ARGS",
                   help="extra ffmpeg options for encode commands, quoted (e.g. \"-threads 4\")")
    p.add_argument("--ffmpeg-filter", action="append", default=None, metavar="FILTER",
                   help="extra ffmpeg filter appended to the generated encode filter chain (repeatable; pixel-changing filters break restore verification)")

    u = sub.add_parser("restore", help="reconstruct images from an archive and verify pixel SHA-256")
    u.add_argument("archive")
    u.add_argument("-o", "--output", default=None, help="output directory (default: <archive without _dig>_restored)")
    u.add_argument("-f", "--format", choices=core.OUT_FORMATS, default="png",
                   help="output format: png (default), orig, jxl, webp, bmp, tiff, jpg")
    u.add_argument("-q", "--quiet", action="store_true", help="suppress progress logs on stderr")
    u.add_argument("--json", action="store_true", help="print the result as one JSON line on stdout")
    u.add_argument("--ffmpeg-args", type=_ffmpeg_args, default=None, metavar="ARGS",
                   help="extra ffmpeg options for format conversion, quoted (e.g. \"-q:v 3\"); ignored for native png output unless --ffmpeg-filter is set")
    u.add_argument("--ffmpeg-filter", action="append", default=None, metavar="FILTER",
                   help="extra ffmpeg filter for format conversion (repeatable; png then goes through ffmpeg without chunk metadata)")

    i = sub.add_parser("info", help="show archive summary")
    i.add_argument("archive")
    i.add_argument("--json", action="store_true", help="print the full archive metadata as JSON")

    v = sub.add_parser("view", help="show image files or *_dig archives with ffplay")
    v.add_argument("paths", nargs="+", help="image files or *_dig archive directories")
    v.add_argument("-a", "--all", action="store_true", help="show every image in an archive (default: only one image)")
    v.add_argument("--id", type=int, default=0, help="image id to show from an archive (default 0; see `info`)")
    v.add_argument("--ffmpeg-args", type=_ffmpeg_args, default=None, metavar="ARGS",
                   help="extra ffplay options before the input, quoted (e.g. \"-fs -autoexit\")")
    v.add_argument("--ffmpeg-filter", action="append", default=None, metavar="FILTER",
                   help="extra ffplay display filter (-vf), repeatable")

    a = ap.parse_args(argv)
    try:
        if a.cmd == "archive":
            codec = a.encoder
            if codec == "jxl":
                if a.no_reorder:
                    raise ValueError("--no-reorder only applies to --encoder hevc")
                opts = {"effort": 9 if a.effort is None else a.effort}
            else:
                if a.effort is not None:
                    raise ValueError("--effort only applies to --encoder jxl")
                opts = {}
                if a.no_reorder:
                    opts["no_reorder"] = True
            if a.dhash_threshold is not None and a.dhash_threshold != 24:
                opts["dhash_threshold"] = a.dhash_threshold
            if a.low_memory:
                opts["low_memory"] = True
            src = Path(a.input_dir)
            out = Path(a.output) if a.output else src.parent / (src.name + "_dig")
            stats = core.archive(codec, src, out, opts, log=_log_fn(a.quiet), ffmpeg_args=a.ffmpeg_args,
                                 ffmpeg_filter=_ffmpeg_filter_opt(a.ffmpeg_filter))
            print(json.dumps(stats, ensure_ascii=False) if a.json else _archive_human(stats))
        elif a.cmd == "restore":
            out = Path(a.output) if a.output else _default_restore_dir(a.archive)
            stats = core.restore(a.archive, out, a.format, log=_log_fn(a.quiet), ffmpeg_args=a.ffmpeg_args,
                                 ffmpeg_filter=_ffmpeg_filter_opt(a.ffmpeg_filter))
            print(json.dumps(stats, ensure_ascii=False) if a.json else _restore_human(stats, out))
        elif a.cmd == "info":
            info = core.archive_info(a.archive)
            if a.json:
                print(json.dumps(info, ensure_ascii=False, indent=2))
            else:
                _print_info(info)
        else:
            core.view(a.paths, log=_log_fn(False), all_images=a.all, image_id=a.id, ffmpeg_args=a.ffmpeg_args,
                      ffmpeg_filter=_ffmpeg_filter_opt(a.ffmpeg_filter))
        return 0
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
