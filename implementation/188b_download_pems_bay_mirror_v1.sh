#!/usr/bin/env bash
set -euo pipefail

# Download only.  No model, split, target, or performance file is opened here.
ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TARGET_DIR="$ROOT/data/traffic_real/pems_bay_tsl_mirror_v1"
ARCHIVE="$TARGET_DIR/pems_bay_tsl.zip"
PARTIAL="$ARCHIVE.part"
URL="https://drive.switch.ch/index.php/s/5NPcgGFAIJ4oFcT/download"

mkdir -p "$TARGET_DIR"

if test -f "$ARCHIVE"; then
  echo "Archive already complete: $ARCHIVE"
else
  echo "Downloading PEMS-BAY from the mirror used by Torch Spatiotemporal."
  echo "Target: $PARTIAL"
  curl \
    --location \
    --fail \
    --continue-at - \
    --retry 30 \
    --retry-all-errors \
    --retry-delay 5 \
    --connect-timeout 30 \
    --speed-time 120 \
    --speed-limit 1024 \
    --output "$PARTIAL" \
    "$URL"

  unzip -t "$PARTIAL"
  mv "$PARTIAL" "$ARCHIVE"
fi

sha256sum "$ARCHIVE" > "$TARGET_DIR/pems_bay_tsl.zip.sha256"
unzip -l "$ARCHIVE" > "$TARGET_DIR/archive_inventory.txt"

echo
echo "DOWNLOAD_COMPLETE_NO_PERFORMANCE_READ"
du -h "$ARCHIVE"
cat "$TARGET_DIR/pems_bay_tsl.zip.sha256"
sed -n '1,80p' "$TARGET_DIR/archive_inventory.txt"

