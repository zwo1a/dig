#!/usr/bin/env python3
"""PNG metadata chunk preservation and RGBA PNG writing (no Pillow dependency)."""
import base64
import struct
import zlib
from pathlib import Path

import numpy as np

PNG_SIG = b"\x89PNG\r\n\x1a\n"
# Chunks whose payload depends on the source color type; dropped when the PNG is normalized to RGBA8.
COLOR_TYPE_CHUNKS = {b"PLTE", b"tRNS", b"bKGD", b"hIST", b"sBIT"}


def png_meta_from_bytes(data, path):
    """Parse PNG chunks from already-read file bytes (keeps ancillary chunks byte-for-byte)."""
    if data[:8] != PNG_SIG:
        raise ValueError("not a PNG: %s" % path)
    pos = 8
    pre, post, ihdr = [], [], None
    seen_idat = False
    tail = b""
    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        if pos + 12 + n > len(data):
            raise ValueError("truncated PNG: %s" % path)
        raw = data[pos:pos + 12 + n]
        if typ == b"IHDR":
            if n != 13:
                raise ValueError("bad IHDR: %s" % path)
            ihdr = list(struct.unpack(">IIBBBBB", raw[8:21]))
        elif typ == b"IDAT":
            seen_idat = True
        elif typ == b"IEND":
            pos += 12 + n
            tail = data[pos:]
            break
        else:
            (post if seen_idat else pre).append(base64.b64encode(raw).decode("ascii"))
        pos += 12 + n
    else:
        raise ValueError("PNG has no IEND: %s" % path)
    if ihdr is None:
        raise ValueError("PNG has no IHDR: %s" % path)
    return {"ihdr": ihdr, "pre": pre, "post": post, "tail": base64.b64encode(tail).decode("ascii")}


def png_read_meta(path):
    return png_meta_from_bytes(Path(path).read_bytes(), path)


def _chunk(typ, data):
    return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF)


def png_write(path, raw, w, h, meta=None):
    """Write raw RGBA bytes as an 8-bit RGBA PNG, re-inserting stored ancillary chunks when meta is given."""
    stride = w * 4
    scan = np.zeros((h, stride + 1), dtype=np.uint8)
    scan[:, 1:] = np.frombuffer(raw, dtype=np.uint8).reshape(h, stride)
    scan = scan.tobytes()
    comp = zlib.compress(scan, 6)
    if meta is None:
        ihdr, pre, post, tail = [w, h, 8, 6, 0, 0, 0], [], [], ""
    else:
        src = meta["ihdr"]
        if src[2:] == [8, 6, 0, 0, 0]:
            ihdr, pre, post, tail = src, meta["pre"], meta["post"], meta["tail"]
        else:
            # Source was not 8-bit RGBA: keep only chunks valid for the new color type 6.
            ihdr, tail = [w, h, 8, 6, 0, 0, 0], meta["tail"]
            pre = [c for c in meta["pre"] if base64.b64decode(c)[4:8] not in COLOR_TYPE_CHUNKS]
            post = [c for c in meta["post"] if base64.b64decode(c)[4:8] not in COLOR_TYPE_CHUNKS]
    out = bytearray(PNG_SIG)
    out += _chunk(b"IHDR", struct.pack(">IIBBBBB", *ihdr))
    for b in pre:
        out += base64.b64decode(b)
    step = 1 << 22
    for i in range(0, len(comp), step):
        out += _chunk(b"IDAT", comp[i:i + step])
    for b in post:
        out += base64.b64decode(b)
    out += _chunk(b"IEND", b"")
    if tail:
        out += base64.b64decode(tail)
    Path(path).write_bytes(out)
