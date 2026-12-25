# dig

Lossless image archive tool for collections of similar images. Creates an expanded `*_dig` archive directory and restores the original images with pixel-level SHA-256 verification. Input accepts lossless images only (PNG, BMP, TIFF, JXL).

Author: No Guile at Work

## Requirements

- Python 3.12+
- numpy >= 2.0 (`python -m pip install -r requirements.txt`)
- ffmpeg and ffprobe with `libjxl` and `libx265` support (on PATH, or set `DIG_FFMPEG` / `DIG_FFPROBE`)
- ffplay for the `view` command (on PATH, or set `DIG_FFPLAY`)

## Run

On Windows, run `setup.cmd` to create `venv` and install dependencies, then `shell.cmd` to open a shell with `venv` active.

```bash
python dig.py archive <input_dir> [-o out_dig] [-e jxl|hevc]
python dig.py restore <archive> [-o <output_dir>] [-f png|orig|jxl|webp|bmp|tiff|jpg]
python dig.py info <archive>
python dig.py view <image_or_archive> [-a] [--id N]
python dig.py -h
```
