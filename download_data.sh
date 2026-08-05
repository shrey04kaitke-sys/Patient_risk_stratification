#!/usr/bin/env bash
# Downloads the real PhysioNet/CinC Challenge 2012 ICU dataset (Set A: 4,000
# real adult ICU stays) plus their true in-hospital mortality outcomes.
# No PhysioNet account or credentialing needed -- this dataset is fully open.
# Source: https://physionet.org/content/challenge-2012/1.0.0/
set -e

DATA_DIR="data/raw"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "Downloading PhysioNet 2012 Challenge Set A (real ICU records)..."
curl -L -o set-a.tar.gz "https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz?download"
tar -xzf set-a.tar.gz
rm set-a.tar.gz

echo "Downloading real in-hospital mortality outcomes..."
curl -L -o Outcomes-a.txt "https://physionet.org/files/challenge-2012/1.0.0/Outcomes-a.txt?download"

echo "Done. $(ls set-a | wc -l) patient records in $DATA_DIR/set-a/"
echo "Now run: python train.py"
