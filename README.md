# cpp-neural network framework

A deep learning framework built from scratch in C++20, and a real-time heart rhythm monitor
built with it.

_🚧 Work in progress._

## What is this?

This repository is a small framework for training neural networks on a CPU, with no external
libraries: tensors, automatic differentiation, layers (fully connected and convolutional),
optimizers, and multithreaded math kernels.

On top of it sits a heart rhythm monitor. It reads an electrocardiogram (ECG) as it streams in,
finds each heartbeat, labels it as normal or abnormal, and raises an alarm for atrial
fibrillation, all on the CPU, in well under a millisecond per beat.

## Why?

High-level libraries make training a model a few lines of code, which also hides how
it actually works. This project is a way to understand deep learning from the ground up, and
to explore how fast training can be on ordinary, CPU-only hardware.

## Roadmap

- [x] Tensors
- [x] Autograd
- [x] Training (layers, optimizers, MNIST)
- [x] Convolutional layers (2-D for images, 1-D for signals)
- [x] Real-time heart rhythm monitor (MIT-BIH)
- [ ] Fast CPU kernels (loop ordering and threads done; cache blocking and SIMD to come)

## Results

### MNIST

A two-layer fully connected network (784 → 128 → 10) reaches **96.1% test accuracy** on MNIST
after three epochs of training. With cache-friendly loop ordering and multithreaded matrix
multiplication, one epoch over the 60,000 training images takes **~0.7 s** on an Apple M2 CPU,
down from ~14 s with the naive implementation (a ~20× speed-up).

A convolutional network with two convolution layers reaches **98.9% test accuracy** after ten
epochs of training with the Adam optimizer. Computing convolution as a matrix multiplication
(im2col) brings one epoch down to **~10 s**, from ~22 s.

### Heart rhythm monitor

Trained on the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), and
tested once on 22 patients the models never saw during training or tuning (the standard
inter-patient split of de Chazal et al., 2004).

**Beat classification** (5 AAMI classes, 3 training runs added together, 49,692 test beats):

| class | caught (sensitivity) | right when called (PPV) |
|---|---|---|
| N - normal | 89.7% | 96.6% |
| S - early beat from the upper heart | 45.8% | 31.0% |
| V - beat from the lower heart | 88.4% | 68.2% |

Overall accuracy is 87.4%. A first model without timing features or a weighted loss scored
higher overall (92.5%), but caught only 1.0% of S beats. With about 90% of beats normal,
overall accuracy is the wrong score to watch, so we report per-class sensitivity and PPV.

**Atrial fibrillation (AFib) detector**, from the timing of the last 30 beats, also trained on
the [MIT-BIH Atrial Fibrillation Database](https://physionet.org/content/afdb/1.0.0/):
catches **81.1%** of AFib beats on the test patients.

**Beat finder** (Pan-Tompkins, 1985, simplified): finds **99.71%** of the test patients' beats,
and **99.68%** of the beats it finds are real (scored as in ANSI/AAMI EC57: within 0.15 s).

**Real time:** both networks take **0.075 ms per beat** on an Apple M2 CPU, while a new beat
arrives about every 800 ms. Running end to end on the raw signal, with our own beat positions
and only past information, it scores within a few points of the results above (overall 87.4%;
V caught drops from 83.6% to 78.5%).

## How to run it

Build in Release mode, so training runs fast:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build                # the tests

The heart monitor (the data is downloaded from PhysioNet, about 100 MB):

    sh scripts/download_mitdb.sh
    sh scripts/download_afdb.sh
    ./build/train_afib                    # the AFib detector, about 10 s
    ./build/train_ecg                     # the beat classifier, about 2.5 min
    ./build/monitor_ecg 219 detect        # play record 219 at real speed, from the raw signal
    ./build/monitor_ecg 219 fast detect   # the same without waiting, with a summary at the end

`./build/demo` shows each part of the framework on small examples.

## How it was built

Each step is written up in [docs/ecg](docs/ecg/README.md), with what we tried, what failed, and
why:

1. Reading MIT-BIH's signal and label files directly (the WFDB format)
2. Grouping the beat labels into the 5 AAMI classes
3. Cutting a window around every beat
4. 1-D convolution, so filters slide along time
5. Splitting by patient, so the model is tested on people it has never seen
6. A validation set, beat timing, and a weighted loss, so the rare beats count
7. An AFib detector
8. A real-time monitor
9. Finding the beats from the raw signal

## Next steps

**Faster CPU kernels**
- [x] Cache-friendly loop ordering for matrix multiplication
- [x] Multithreaded matrix multiplication and convolution
- [x] Convolution as matrix multiplication (im2col)
- [ ] SIMD: process several numbers per instruction in the inner loops
- [ ] Cache blocking: multiply in tiles that fit in the CPU's cache

**Improving MNIST accuracy**
- [x] Longer training and the Adam optimizer
- [x] Convolutional layers that exploit the spatial structure of images
- [ ] Past 99%

**Real-time heart rhythm monitoring**

Version 1 is done: the monitor runs end to end on the raw signal.

- [x] **Data:** read MIT-BIH's WFDB signal and annotation files directly
- [x] **Preprocessing:** a window centred on each heartbeat, with its average taken away so
      baseline drift doesn't matter
- [x] **Model:** 1-D convolutional layers for the beat's shape, plus its timing (the gaps to
      the beats before and after), classifying beats into the 5 AAMI groups
- [x] **Honest evaluation:** an inter-patient split, a separate validation set for choices,
      results averaged over 3 training runs, and per-class sensitivity and PPV
- [x] **AFib detector:** a small network on the timing of the last 30 beats
- [x] **Real-time demo:** stream a recording at its true speed, flag abnormal beats and AFib as
      they occur, and measure the time per beat
- [x] **Beat finder:** find the beats in the raw signal (Pan-Tompkins), so no labels are needed

Version 2, to improve the weak spots (S beats, and V beats with our own beat positions):

- [ ] **Train on our own beat positions,** so the windows match what the monitor sees live
- [ ] **Use both ECG leads,** for a second view of each beat (the P wave that marks S beats is
      often clearer in the second lead)
- [ ] **A new test set:** the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/)
      (75 recordings, different patients and hospital), since the MIT-BIH test patients have
      now been seen
- [ ] **Fewer false alarms during irregular rhythms,** which the exam showed to be the main
      source of false S beats

## Data and credits

The ECG data comes from PhysioNet under the Open Data Commons Attribution License v1.0. It is
downloaded by the scripts, not stored in this repository. See [docs/ecg](docs/ecg/README.md)
for the full credits.
