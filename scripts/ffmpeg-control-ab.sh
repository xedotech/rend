#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
file="${1:?usage: ffmpeg-control-ab.sh RAW_YUV420P_FILE}"
python3 scripts/independent_reader_ab.py "$file" encode
