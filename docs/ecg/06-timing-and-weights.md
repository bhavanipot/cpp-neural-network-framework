# Step 6: validation, timing and weights

## What we're doing

In step 5 the network caught 75.6% of V beats on new patients, but only 1% of S beats and 22%
of F beats. This step tries three fixes, one at a time, so we can see what each one does:

- **A** - a validation set, and a second score per class
- **B** - the timing between beats
- **C** - a weighted loss, so rare beats count more
- **D** - luck: why one run isn't enough, and averaging 3

## The files

- `examples/train_ecg.cpp` - the validation split, the new score, DS2 kept locked away, and
  the timing layer
- `include/nnf/ecg.h`, `src/ecg.cpp` - `beat_timing`, and `rr` in `BeatData`
- `include/nnf/losses.h`, `src/losses.cpp` - `cross_entropy` with class weights
- `tests/test_ecg.cpp`, `tests/test_losses.cpp` - timing tests and weighted loss tests
- a timing line in the ecg section of `examples/demo.cpp`

## How it works

### A practice exam

To compare fixes we need a score to look at. If we used the test patients (DS2), we'd slowly
pick whatever suits those 22 people, like peeking at the exam. So we take 4 of the 22
training patients out and use them as a practice exam (a validation set):

    training (18):   101 106 108 109 112 114 115 116 118 122 124 203 205 207 208 209 215 230
    validation (4):  119 201 220 223
    test (22):       DS2, only scored with ./build/train_ecg final

The validation patients have 295 S and 1,115 V beats, enough to measure.

### Choosing the practice exam carefully

Our first choice was 118, 119, 220 and 223. On validation, 2,151 normal beats were called V,
and 2,147 of them were from patient 118.

Patient 118 has right bundle branch block: their heart's wiring is a bit different, so every
normal beat is wide. The cardiologists mark these `R`, and they count as N. But wide looks
like V to the network. Most of the training set's `R` beats were 118's, so taking 118 out
left the network with almost no "wide but normal" examples. It learned "wide = V".

So we put 118 back in training and used 201 instead. The lesson: taking patients out for
validation shouldn't take away something training can't do without. That's also why 208
stays in training: it has 372 of the 414 F beats.

### A second score: right when called

"Caught" (sensitivity) asks: of all the real S beats, how many did we call S? On its own it
can be fooled: calling every beat S would catch them all.

So we also print "right when called" (positive predictive value, PPV): of all the beats we
called S, how many really were S. Calling everything S would score about 3% here.

### B: the timing between beats

The heart has a natural pacemaker that fires like a metronome. An S beat is a different spot
firing too early. Its electricity then takes the normal path, so it looks almost normal. The
giveaway is when it happens: too early, then a long pause.

    N ──────── N ───── S ──────────── N
        800       500        1100
    usual gap: 800

    S beat:  before = 500 / 800 = 0.625   (came early)
             after  = 1100 / 800 = 1.375  (long pause)
    N beat:  about 1.0 and 1.0

This gap is called the RR interval: the time from one beat's R peak (its tall spike) to the
next. We divide by the patient's usual gap, so 1.0 means "on time" for everyone, whether
their heart is fast or slow.

`beat_timing` works these out from the labels: it picks out the beats (skipping marks like
`+`), finds the usual gap (first beat to last, shared out over the gaps), then divides each
beat's gap before and after by it. The first and last beats get 1 where there's no neighbour.

`BeatData` gets a third piece, `rr {count, 2}`: each beat's 2 timing numbers, in the same row
as its window and class. `load_patients`, `batch` and `shuffle` carry it along.

The network gets the timing through a second, tiny linear layer (2 numbers in, 5 scores out,
15 weights in all), added to the shape scores:

    beat shape (270) -> conv -> pool -> conv -> pool -> linear --+
                                                                 + -> 5 scores
    timing (2)      -> linear -------------------------------------+

Adding the two layers' scores is the same as one linear layer on all the numbers joined
together: w1·a + w2·b + w3·c = (w1·a + w2·b) + (w3·c). So we didn't need a new "join" operation.

Two things here aren't real-time yet: the usual gap uses the whole recording, and the gap
after needs the next beat. The real-time demo will use an average of recent beats instead.

### Making the timing usable: feature scaling

The first try didn't help S at all (10.5% -> 10.2%), even though the clue was there: in
patient 220, 89 of 94 S beats came early, against 2 of 1,952 N beats.

The network just wasn't using it. All the timing numbers sit near 1 (early is 0.6, on time is
1), so the difference that matters is only 0.4. To turn that into a big push toward S, the
weight would need to be about 10. Adam moves each weight by roughly 0.001 per step, so in 5
epochs it only got to -1.69: a push of about 0.7, too weak against the shape scores.

So we feed it `(ratio - 1) × 10` instead: on time is 0, early is -4, a long pause is +3.75.
It's the same information in bigger units, like centimetres instead of kilometres. Now a
weight of about 1 is enough.

### C: a weighted loss

About 91% of the training beats are N. With plain cross-entropy every mistake costs the same,
so calling a borderline beat N is almost always the cheap choice. A weighted loss makes a
mistake on a rare beat cost more.

`cross_entropy` already builds a one_hot table (a 1 at each right answer) and multiplies it by
the log probabilities. The weighted version puts the class's weight there instead of 1, and
divides by the total weight instead of the number of beats:

    answers {0, 1}, weights {1, 3}:  (1 × 0.417 + 3 × 0.220) ÷ (1 + 3) = 0.269

With all weights 1 it's exactly the plain cross-entropy.

The weights come from how rare each class is in training: (N beats ÷ this class's beats) ^ power.

    power 0.5 (square root):  N 1, S 7.7, V 3.8, F 9.9
    power 1 (fully balanced): N 1, S 59.6, V 14.5, F 97.2

Q stays at 1: there are only 8 Q beats in training, so a big weight would just memorise them.

## How to run it

    cmake --build build
    ./build/train_ecg             # 3 training runs and their validation scores (about 2.5 minutes)
    ./build/train_ecg final       # also the test patients, only once, at the end

## Results

The starting point (baseline): the network from step 5, now trained on 18 patients.

On the validation patients:

                   guessed:      N       S       V       F       Q    caught
      true N                   7164       6       2       2       0    99.9%
      true S                    257      31       7       0       0    10.5%
      true V                     94       0    1020       1       0    91.5%
      true F                      8       0       8       0       0    0.0%
      right when called         95.2%   83.8%   98.4%    0.0%
      overall accuracy 95.52%

Like on the test patients in step 5, S beats are almost all called N. When it does say S,
it's usually right (83.8%), it just hardly ever says it. That's what parts B and C try to fix.

With the timing, on the validation patients:

                   guessed:      N       S       V       F       Q    caught
      true N                   6810     359       2       3       0    94.9%
      true S                    175     116       4       0       0    39.3%
      true V                     84       0    1028       3       0    92.2%
      true F                      9       0       7       0       0    0.0%
      right when called         96.2%   24.4%   98.8%    0.0%
      overall accuracy 92.49%

| run | S caught | S right when called | V caught | V right when called | N caught |
|---|---|---|---|---|---|
| baseline | 10.5% | 83.8% | 91.5% | 98.4% | 99.9% |
| + timing | 10.2% | 68.2% | 96.6% | 97.4% | 99.7% |
| + timing, scaled | 39.3% | 24.4% | 92.2% | 98.8% | 94.9% |

Scaling made the timing count: S caught went from 10% to 39%. Patient by patient:

    220:  50 of 94 S caught, 1 normal beat called S
    201:  62 of 128 S caught, 358 normal beats called S
    223:  4 of 73 S caught

Almost all the wrong S calls (358 of 359) come from patient 201, who has atrial fibrillation
(AFib) for parts of the recording. In AFib the top of the heart quivers, and normal beats
arrive at random times, so many of them look early. Timing alone can't tell "early because
it's an S beat" from "early because the whole rhythm is irregular".

And in 223, S beats are only a little early (0.81 on average), so timing barely flags them.

So timing is a real clue, but it brings a new kind of mistake.

Then the weighted loss, with the square root weights:

                   guessed:      N       S       V       F       Q    caught
      true N                   6560     588      10      16       0    91.4%
      true S                    100     192       2       1       0    65.1%
      true V                     32       0    1080       3       0    96.9%
      true F                      6       0      10       0       0    0.0%
      right when called         97.9%   24.6%   98.0%    0.0%
      overall accuracy 91.07%

All the runs side by side, on the validation patients (each one a single training run; see
part D for why that turned out to matter):

| run | S caught | S right when called | V caught | V right when called | N caught |
|---|---|---|---|---|---|
| baseline | 10.5% | 83.8% | 91.5% | 98.4% | 99.9% |
| + timing | 10.2% | 68.2% | 96.6% | 97.4% | 99.7% |
| + timing, scaled | 39.3% | 24.4% | 92.2% | 98.8% | 94.9% |
| + weights (square root) | 65.1% | 24.6% | 96.9% | 98.0% | 91.4% |
| + weights (fully balanced) | 74.2% | 24.3% | 92.9% | 98.6% | 89.8% |

We picked the square root weights: fully balanced catches a few more S beats, but it's worse
for V and N, and no better at being right when it says S.

Patient by patient, with the square root weights:

    220:  73 of 94 S caught, 16 normal beats called S
    223:  22 of 73 S caught, 1 normal beat called S
    201:  97 of 128 S caught, 571 normal beats called S   (the AFib patient)

Without 201, it catches 95 of 167 S beats (57%), and is right 85% of the time it says S. With
201, 571 of the 588 wrong S calls come from AFib. That's the main problem left.

F is still 0 of 16, but with only 16 F beats in the validation patients, we can't really
judge it here.

### D: one run isn't enough

To fix the AFib false alarms, we tried a third timing number: how irregular the last 10 gaps
were. In one run it made things worse. But patient 220 has a steady rhythm, so the new number
should hardly matter there, and still its false alarms went from 16 to 114. That looked like
luck, so we trained each version 3 times, from 3 different random starts:

    without irregularity:  S caught 34.6%, 32.9%, 43.7%
    with irregularity:     S caught 28.8%, 33.6%, 50.8%

The same code, with only a different random start, catches anywhere from 33% to 44% of S
beats. Our 65% from part C was a lucky run. The swings between runs were bigger than the
differences we were trying to measure.

So `train_ecg` now trains 3 networks from different random starts, and adds their 3
confusion tables together. The scores are then an average over the 3 runs, and every choice
from here is judged that way.

Judged fairly (3 runs each):

- **Irregularity hurt.** Normal beats right went from 93.3% to 85.4% (1,739 normal beats
  called F, against 259 without it), and S didn't improve (37.7% vs 35.8%). We took it out.
- **Halving the learning rate from the first epoch hurt.** The steps shrank too fast, the
  loss was still falling at the end, and V caught dropped to 63%.
- **10 epochs, halving from epoch 5, helped a little.** It learns at full speed first, then
  settles. V caught went from 79.3% to 81.2%, the rest stayed the same. We kept it.

The spread between runs is still large. That's mostly because the validation S beats come
from only 3 patients, not something a learning rate can fix.

Where we are now, on the validation patients, all 3 runs added together:

                   guessed:      N       S       V       F       Q    caught
      true N                  19753    1269     105     395       0    91.8%
      true S                    339     336     200      10       0    38.0%
      true V                    560       7    2764      14       0    82.6%
      true F                     42       0       5       1       0    2.1%
      right when called         95.5%   20.8%   89.9%    0.2%
      overall accuracy 88.58%

Compared with the start of this step (10.5% of S caught), timing and weights really do help
S, just less than one lucky run said: about 38%, not 65%. And the false S alarms in AFib are
still the main problem. The next step tries a proper AFib detector for that.

### E: a longer look before the beat (tried after step 7, didn't help)

An S beat's main clue is its P wave, the small bump from the top of the heart just before the
beat. Our window only shows 90 samples (0.25 s) before the R peak, which often cuts it off. So
we tried 180 before (0.5 s), keeping 180 after. The window and the network sizes now come from
`before` and `after` at the top of `train_ecg.cpp`, so trying a size is a one-line change.

On the validation patients, 3 runs added together:

| window before the beat | S caught | S right when called | N right | V caught | V right when called |
|---|---|---|---|---|---|
| 90 samples (0.25 s) | 38.0% | 20.8% | 91.8% | 82.6% | 89.9% |
| 180 samples (0.5 s) | 35.3% | 24.5% | 93.4% | 71.1% | 85.3% |

S didn't get better, and V got clearly worse. Our guess at why: an S beat comes early, so the
previous beat is close. With 0.5 s before, the previous beat's spike often lands inside the
window, so the window holds two beats, and the network can't tell which one it's meant to
label. 233 S beats were called V, and 814 V beats were called N (against 560 before).

So we went back to 90 before. Seeing the P wave would need the network to know where the
previous beat ends, not just a bigger window.
