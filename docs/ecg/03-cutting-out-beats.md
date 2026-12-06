# Step 3: cutting out beats

## What we're doing

After steps 1 and 2 we have two separate lists: the signal (650,000 numbers) and the labels
(a position and a letter for each beat). The only link between them is the position.

In this step we join them into one table, like MNIST: one row per beat with the signal around
it, and next to it the beat's class. That's what the network will train on.

## The files

- `include/nnf/ecg.h`, `src/ecg.cpp`:
  - `BeatData` - the table: `windows` (one row per beat) and `labels` (one class per beat)
  - `aami_class` - turns a letter like `'V'` into one of the 5 classes
  - `load_beats` - reads a recording and its labels, and cuts out every beat
- `tests/test_ecg.cpp` - tests on the tiny recording from step 1
- the ecg section of `examples/demo.cpp` - counts recording 208's beats and draws an N and a V

## How it works

### 1. Group the letters into 5 classes

There are 16 kinds of beat letters, but the standard (AAMI) groups them into 5:

    0  N:  N L R e j    normal, and beats that act normal
    1  S:  A a J S      early beats from the upper heart
    2  V:  V E          beats from the lower heart
    3  F:  F            a mix of V and normal
    4  Q:  / f Q        paced, or can't be classified

Anything else (`+`, `~`, `"`, ...) isn't a beat, so we skip it.

### 2. Cut a window around each beat

The label's position is where the beat's spike is. We copy 90 measurements before it and 180
from it on: 0.25 seconds before and 0.5 seconds after.

       P wave     spike        T wave
    ....∩........╱╲.........∩∩∩.......
    |←── 90 ──→|  ↑  |←───── 180 ─────→|
                position

It's lopsided on purpose: the small P wave is just before the spike, and the T wave is well
after it. Doctors look at both.

The key line is `signal[peak - before + i]`: the label's position says where to start copying.

### 3. Centre it

Recordings slowly drift up and down (breathing, moving). We take away the window's average, so
every beat sits around 0 and the network learns the shape, not how high up it happened to be.

### 4. Skip beats at the edges

If a beat is too close to the start or end for a full window, we skip it.

### A tiny example

Window: 2 before, 3 from the peak on.

    signal:  position  0    1    2    3    4    5    6    7    8    9    10   11
             value    0.1  0.1  0.2  1.5  0.3  0.1  0.2  0.4  2.5  0.6  0.2  0.1
    labels:  {3, 'N'}  {8, 'V'}

    {3, 'N'}: copy 1 to 6 -> 0.1 0.2 1.5 0.3 0.1 0.2, average 0.4
              -> row 0: -0.3 -0.2 1.1 -0.1 -0.3 -0.2,   class 0
    {8, 'V'}: copy 6 to 11 -> 0.2 0.4 2.5 0.6 0.2 0.1, average 0.67
              -> row 1: -0.47 -0.27 1.83 -0.07 -0.47 -0.57,   class 2

Row i goes with class i, just like `images` and `labels` in MNIST.

### Which lead

We always use the MLII lead, and find it by its name. It's usually the first lead, but in
recording 114 it's the second. Using `leads[0]` would have quietly mixed in the wrong lead.
Recordings 102 and 104 have no MLII lead at all, so `load_beats` throws for them. They're
paced recordings, which we leave out in step 5 anyway.

## How to run it

    cmake --build build
    ./build/demo                  # the ecg part counts recording 208's beats and draws two
    ctest --test-dir build

## Results

Recording 208: 2,953 beats of 270 measurements each. N 1,585, S 2, V 992, F 372, Q 2.
PhysioNet counts 1,586 N and 373 F; the 1 missing of each was too close to an edge.

The first N beat and the first V beat from recording 208, drawn by the demo:

                                                                    ##
                   #                                                ###
                  ##                                               ## ##
                  ##                                               #   ##
                  ##                                              ##    #
                  ##           ####                    ##        ##     #
      ############# #      #####  ###############     ############      #                 #########
    #####    #####  #######          ########   #                        #         #########
                                                                         #####   ###
                                                                             #####
       a normal beat (N, narrow)                          a V beat (wide, with a deep dip)

All the recordings except 102 and 104 take under half a second to cut up. Leaving out all 4
paced recordings (102, 104, 107, 217), we get:

    N  90,088
    S   2,781
    V   7,008
    F     802
    Q      15

About 90% are N, and Q is almost empty. Step 6 deals with that.
