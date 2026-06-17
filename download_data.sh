#!/bin/bash
set -e
DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/data/BRCA"
mkdir -p "$DATA_DIR"
BASE_URL="https://raw.githubusercontent.com/txWang/MOGONET/main/BRCA"
FILES=(1_tr.csv 1_te.csv 2_tr.csv 2_te.csv 3_tr.csv 3_te.csv labels_tr.csv labels_te.csv 1_featname.csv 2_featname.csv 3_featname.csv README.md)
for f in "${FILES[@]}"; do
  echo "Downloading $f"
  wget -q -O "$DATA_DIR/$f" "$BASE_URL/$f"
done
echo "Done. Files saved under $DATA_DIR"
