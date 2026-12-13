#!/bin/sh
# download the label files of the MIT-BIH Atrial Fibrillation Database into data/afdb/ (about 2 MB)
# 25 patients, about 10 hours each. we only need 2 files per patient, not the signal:
#   .atr - the rhythm notes the cardiologists added, e.g. "(AFIB" where atrial fibrillation starts
#   .qrs - where each beat is (found by a computer program, not checked by hand)
# from PhysioNet: https://physionet.org/content/afdb/1.0.0/
# run from the project folder: sh scripts/download_afdb.sh
mkdir -p data/afdb
cd data/afdb
for record in 00735 03665 04015 04043 04048 04126 04746 04908 04936 05091 \
              05121 05261 06426 06453 06995 07162 07859 07879 07910 08215 \
              08219 08378 08405 08434 08455; do
    for ext in atr qrs; do
        # -L follows PhysioNet's redirect, -f stops on an error instead of saving an empty file
        curl -s -f -L -O https://physionet.org/files/afdb/1.0.0/$record.$ext || exit 1
    done
    echo "downloaded $record"
done
