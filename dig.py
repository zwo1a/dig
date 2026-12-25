#!/usr/bin/env python3
"""dig (Delta Image Gallery): lossless expanded-directory image archive.

Single entry for archive (default JXL, -e hevc for video), restore, info and view.
Requires Python 3.12+, numpy and ffmpeg (libjxl, libx265); view needs ffplay.
"""
import sys

from dig.cli import main

if __name__ == "__main__":
    sys.exit(main())
