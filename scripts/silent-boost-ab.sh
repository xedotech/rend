#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
file="${1:?usage: silent-boost-ab.sh FILE}"
python3 scripts/independent_reader_ab.py "$file" boost
