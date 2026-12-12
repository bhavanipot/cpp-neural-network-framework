# Step 6: validation, timing and weights

## What we're doing

In step 5 the network caught 75.6% of V beats on new patients, but only 1% of S beats and 22%
of F beats. This step tries three fixes, one at a time, so we can see what each one does:

- **A** - a validation set, and a second score per class (this page so far)
- **B** - the timing between beats
- **C** - a weighted loss, so rare beats count more

## The files

- `examples/train_ecg.cpp` - the validation split, the new score, and DS2 kept locked away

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

## How to run it

    cmake --build build
    ./build/train_ecg             # training and validation scores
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

| run | S caught | S right when called | V caught | V right when called | N caught |
|---|---|---|---|---|---|
| baseline | 10.5% | 83.8% | 91.5% | 98.4% | 99.9% |
