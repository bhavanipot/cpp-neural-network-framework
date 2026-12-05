# Heart rhythm monitor

The goal is a model that reads a heart recording (an ECG) and labels every heartbeat as
normal or as one of the abnormal kinds, fast enough to run in real time on a CPU.

This is a learning project, not a medical device.

## The data

We use the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). It has
48 recordings, each 30 minutes long, from 47 patients. Each recording measures the heart's
electrical signal from 2 sensors on the chest, 360 times a second. Cardiologists marked every
heartbeat (about 110,000 of them) with its position and its type.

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
2. Reading the labels - where each beat is, and what kind it is
3. Cutting out beats - a short window around every beat, grouped into the 5 classes
4. 1-D convolution - filters that slide along time instead of across a picture
5. Splitting by patient - train on some people, test on people the model has never seen
6. Weighted loss and per-class scores - so the rare beats count
7. Real-time demo - play a recording at its true speed and label beats as they come in
