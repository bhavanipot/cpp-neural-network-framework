#!/bin/sh
# download the MIT-BIH Arrhythmia Database into data/mitdb/ (48 recordings, about 100 MB)
# each recording has 3 files: .hea (header), .dat (signal), .atr (the cardiologists' labels)
# from PhysioNet: https://physionet.org/content/mitdb/1.0.0/
# run from the project folder: sh scripts/download_mitdb.sh
mkdir -p data/mitdb
cd data/mitdb
for record in 100 101 102 103 104 105 106 107 108 109 \
              111 112 113 114 115 116 117 118 119 \
              121 122 123 124 \
              200 201 202 203 205 207 208 209 210 \
              212 213 214 215 217 219 220 221 222 223 \
              228 230 231 232 233 234; do
    for ext in hea dat atr; do
        # -L follows PhysioNet's redirect, -f stops on an error instead of saving an empty file
        curl -s -f -L -O https://physionet.org/files/mitdb/1.0.0/$record.$ext || exit 1
    done
    echo "downloaded $record"
done
