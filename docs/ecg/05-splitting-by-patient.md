# Step 5: splitting by patient, and the first training run

## What we're doing

Everyone's heartbeat has its own shape, a bit like handwriting. If we mixed all the beats
together and split them randomly, the test set would have beats from the same people the
network trained on. It could remember "this is patient 208's normal beat" and look much better
than it really is.

A real monitor meets new people. So we train on some patients and test on different patients
that the network has never seen.

Then we train our 1-D CNN on heartbeats for the first time.

## The files

- `include/nnf/ecg.h`, `src/ecg.cpp`:
  - `load_patients` - cuts out the beats of a list of recordings, joined into one table
  - `batch` and `shuffle` for `BeatData`, the same as the MNIST ones
- `examples/train_ecg.cpp` - trains on the training patients and tests on the new ones
- `tests/test_ecg.cpp` - tests for `load_patients`, `batch` and `shuffle`
- a few lines in the ecg section of `examples/demo.cpp`

## How it works

### The split

We use the usual split from de Chazal et al. (2004), so our numbers can be compared with
papers:

    DS1 (train, 22 patients): 101 106 108 109 112 114 115 116 118 119 122
                              124 201 203 205 207 208 209 215 220 223 230

    DS2 (test, 22 patients):  100 103 105 111 113 117 121 123 200 202 210
                              212 213 214 219 221 222 228 231 232 233 234

    left out (pacemakers):    102 104 107 217

That's 51,002 training beats and 49,692 test beats.

### The model

    beat {batch, 1, 270}
      -> conv1d, 16 filters 7 long -> relu -> pool    {batch, 16, 132}   small shapes
      -> conv1d, 32 filters 7 long -> relu -> pool    {batch, 32, 63}    combinations of them
      -> linear -> 5 scores                                               N S V F Q

### Training

The same loop as MNIST: shuffle, then batches of 64. For each batch: forward, loss, backward,
Adam step.

To keep it honest, we fixed everything before looking at any test score: 5 epochs, Adam at
0.001, batches of 64, and plain cross-entropy (every beat counts the same). We trained once and
checked the test patients once.

### Reading the results

Overall accuracy isn't enough. About 89% of the test beats are N, so a network that always
says N would already get 89%. So we print a confusion table: for each true class, what the
network guessed. From each row we get "caught": of all the real beats of that class, how many
it found. (This is also called sensitivity.)

## How to run it

    sh scripts/download_mitdb.sh
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ./build/train_ecg             # about 30 seconds: 5 epochs of about 6 seconds, plus loading

## Results

On the training patients, it learned well: 98.5% overall.

    true N  ->  99.9% caught
    true S  ->  59.9%
    true V  ->  92.8%
    true F  ->  82.1%

On the 22 new patients it's a different story:

                   guessed:      N       S       V       F       Q    caught
      true N                  43410     303     231     296       0    98.1%
      true S                   1808      19      10       0       0    1.0%
      true V                    431      18    2433     338       0    75.6%
      true F                    276       0      26      86       0    22.2%
      true Q                      3       0       4       0       0    0.0%
      overall accuracy 92.47%

92.5% sounds good, but look at the rows:

- **V: 75.6% caught.** V beats look very different (wide, with a deep dip), so the shape
  carries over to new people fairly well.
- **S: 1.0% caught.** Almost every S beat was called N. An S beat looks almost normal; what
  gives it away is that it comes too early. A window of one beat can't see when the beat
  before it was, so the network has nothing to go on. On the training patients it got 60%,
  probably by remembering those patients' particular beats, which doesn't carry over.
- **F: 22.2% caught.** Only 414 F beats to learn from, and most of them (372) come from one
  patient, 208.
- **Q:** only 7 beats in the test set, so it can't really be judged.

So the split did its job: it shows the network learned the training people, not S beats in
general. Step 6 goes after this: making rare beats count more in the loss, and giving the
network the timing between beats.
