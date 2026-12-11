#!/usr/bin/env bash
# Downloads PASCAL VOC 2012 (train/val, about 2 GB) into data/ and verifies its MD5 checksum.
# Usage (from the repository root): bash scripts/download_voc.sh
set -euo pipefail
URL="http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
MD5="6cd6e144f989b92b3379bac3b3de84fd"
DEST="data"
ARCHIVE="$DEST/VOCtrainval_11-May-2012.tar"

mkdir -p "$DEST"
if [ ! -f "$ARCHIVE" ]; then
  if command -v aria2c >/dev/null; then
    aria2c -x 16 -s 16 -d "$DEST" -o "$(basename "$ARCHIVE")" "$URL"   # parallel ranges; the server is slow
  else
    curl -L --fail -o "$ARCHIVE" "$URL"
  fi
fi
echo "$MD5  $ARCHIVE" | md5sum -c -
tar -xf "$ARCHIVE" -C "$DEST"
echo "VOC 2012 root: $DEST/VOCdevkit/VOC2012"
