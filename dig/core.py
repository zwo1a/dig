#!/usr/bin/env python3
"""Public API facade for dig (Delta Image Gallery) plus the small ffplay-based viewer.

Archive format (expanded *_dig directory):
  meta.json      image properties + original PNG metadata chunks (base64)
  layers.json    original relative path, layer/video references, bbox/frame info
  images/        JXL codec: one standalone .jxl per root or unique delta layer
  videos/        HEVC codec: continuous lossless x265 .mkv per resolution group (+ optional alpha video)
"""
import shutil
from pathlib import Path

from .common import (CODECS, FFMPEG, FFPROBE, FFPLAY, FORMAT, INPUT_EXTS, OUT_FORMATS, TMP_ROOT, VERSION,
                     X265_PARAMS, _cleanup_output, _ensure_empty_dir, _load_archive, _run, _sha, _spawn,
                     _tmpdir, _workers)
from .png import _chunk, png_meta_from_bytes, png_read_meta, png_write
from .media import (decode_raw, probe_size, _dedupe_layer, _encode_jxl, _graph_delta, _graph_root,
                    _png_seq_frame, _png_seq_frames, _write_ffmpeg)
from .forest import (_RawStore, _bbox_np, _bboxes, _candidate_pairs, _changed_px, _dhash_raw, _group_order,
                     _load_raw, _nearest_pairs, _needs_reorder, _preorder, _thumb_raw, _union_bbox,
                     _zero_target_changed, build_forest)
from .archive import _meta_json, _natural_key, _scan, _write_jsons, archive, archive_info
from .restore import (_delta_cmd, _dest_for, _restore_jxl, _restore_one, _restore_one_jxl, _restore_one_video,
                      _restore_video, _video_decode_cmd, _write_image, restore)


def _view_file(path, log, ffmpeg_args=None, ffmpeg_filter=None):
    log("  view %s" % path)
    cmd = [FFPLAY, "-loglevel", "error", "-window_title", "dig - %s" % path.name]
    if ffmpeg_filter:
        cmd += ["-vf", ffmpeg_filter]
    cmd += list(ffmpeg_args or []) + [str(path)]
    r = _spawn(cmd)
    if r.returncode:
        raise RuntimeError("ffplay failed for %s (exit %d)" % (path, r.returncode))


def view(paths, log=print, all_images=False, image_id=0, ffmpeg_args=None, ffmpeg_filter=None):
    """Show image files, or one image (default) / all images from *_dig archives, with ffplay."""
    for item in paths:
        p = Path(item)
        if p.is_dir():
            _, layers = _load_archive(p)
            ids = sorted(layers["images"], key=int)
            if not ids:
                raise ValueError("archive has no images: %s" % p)
            tmp = _tmpdir("view")
            try:
                out = tmp / "restored"
                if all_images:
                    restore(p, out, "png", log=lambda *a: None)
                    files = sorted(x for x in out.rglob("*") if x.is_file())
                else:
                    sid = str(image_id)
                    if sid not in layers["images"]:
                        raise ValueError("image id %s not in archive (available: %s)" % (image_id, ", ".join(ids)))
                    files = [_restore_one(p, out, "png", sid, log=lambda *a: None)]
                for f in files:
                    _view_file(f, log, ffmpeg_args, ffmpeg_filter)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        elif p.is_file():
            _view_file(p, log, ffmpeg_args, ffmpeg_filter)
        else:
            raise ValueError("no such file or directory: %s" % p)
