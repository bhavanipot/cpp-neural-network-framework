# Heart rhythm monitor

The goal is a model that reads a heart recording (an ECG) and labels every heartbeat as
normal or as one of the abnormal kinds, fast enough to run in real time on a CPU.

This is a learning project, not a medical device.

## The data

We use the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). It has
48 recordings, each 30 minutes long, from 47 patients. Each recording measures the heart's
electrical signal from 2 sensors on the chest, 360 times a second. Cardiologists marked every
heartbeat (about 110,000 of them) with its position and its type.

### Where the data comes from

We download the files straight from PhysioNet, version 1.0.0 of the database:

- Database page: https://physionet.org/content/mitdb/1.0.0/
- The files themselves, e.g. https://physionet.org/files/mitdb/1.0.0/100.hea

`scripts/download_mitdb.sh` fetches every file from that address. The data is not part of
this repository; it's open access under the
[Open Data Commons Attribution License v1.0](https://physionet.org/content/mitdb/view-license/1.0.0/),
which asks us to credit:

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in
  Medicine and Biology* 20(3):45-50 (2001).
- Goldberger A, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research
  resource for complex physiologic signals. *Circulation* 101(23):e215-e220 (2000).

For the AFib detector (step 7) we also use the label files of the
[MIT-BIH Atrial Fibrillation Database](https://physionet.org/content/afdb/1.0.0/), fetched by
`scripts/download_afdb.sh`, under the same license. It asks us to credit:

- Moody GB, Mark RG. A new method for detecting atrial fibrillation using R-R intervals.
  *Computers in Cardiology* 10:227-230 (1983).

## What we predict

For each heartbeat, which of these 5 groups it belongs to (the standard AAMI groups):

- **N** - normal
- **S** - an early beat from the upper part of the heart (often looks normal, but comes too soon)
- **V** - a beat from the lower part of the heart (wide and oddly shaped)
- **F** - a mix of a normal beat and a V beat
- **Q** - can't be classified

About 90% of beats are N, so accuracy alone isn't enough. We also check how many of each
kind we catch.

## The steps

Each step has its own page, written as we build it.

1. [Reading MIT-BIH](01-reading-mitbih.md) - download the recordings and read the signal
2. [Reading the labels](02-beat-labels.md) - where each beat is, and what kind it is
3. [Cutting out beats](03-cutting-out-beats.md) - a short window around every beat, grouped into the 5 classes
4. [1-D convolution](04-1d-convolution.md) - filters that slide along time instead of across a picture
5. [Splitting by patient](05-splitting-by-patient.md) - train on some people, test on people the model has never seen
6. [Validation, timing and weights](06-timing-and-weights.md) - so the rare beats count
7. [An AFib detector](07-afib-detector.md) - a small network that spots atrial fibrillation from the last 30 gaps
8. [A real-time monitor](08-real-time-demo.md) - play a recording at its true speed and label beats as they come in
9. [Finding the beats ourselves](09-finding-beats.md) - so the monitor runs on the raw signal alone
