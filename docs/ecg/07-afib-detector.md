# Step 7: an AFib detector

## What we're doing

In step 6, timing helped the network catch S beats, but it also called hundreds of normal beats
S in patient 201. Patient 201 has atrial fibrillation (AFib) for parts of the recording: the
top of the heart quivers, and normal beats arrive at random times, so many of them look early.

AFib is a rhythm, not one beat. Over 30 beats it's easy to see:

    steady:  gaps 1.00 1.00 0.99 0.99 1.00 0.98 0.98 1.00     (patient 220)
    AFib:    gaps 1.20 1.00 1.20 0.91 1.00 0.86 1.00 0.92     (patient 201)

So we build a second, small network that only looks at the last 30 gaps and says "AFib" or
"not AFib". Then, during AFib, we stop believing "came early" means S.

## The files

- `scripts/download_afdb.sh` - downloads the label files of the MIT-BIH Atrial Fibrillation
  Database (25 patients, about 2 MB)
- `include/nnf/ecg.h`, `src/ecg.cpp`:
  - `Label` gets a `note`: the cardiologists' text, like `(AFIB` or `(N`
  - `load_labels` can read other label files, like the AF Database's `.qrs`
  - `afib_flags` - is each beat inside an AFib episode, going by the notes
  - `recent_gaps` - the last 30 gaps up to each beat, ÷ their average
  - `RhythmData`, `load_rhythm`, `load_rhythms`, `batch`, `shuffle` - the AFib training table
  - `BeatData` gets `recent`: each beat's last 30 gaps, so the detector can look at the same beat
- `examples/afib_net.h` - the AFib network, shared by the two programs below
- `examples/train_afib.cpp` - trains the AFib detector
- `examples/train_ecg.cpp` - now also scores the beats with the AFib rule
- `tests/test_ecg.cpp` - tests for notes, AFib flags, recent gaps and rhythm data
- two lines in the ecg section of `examples/demo.cpp`

## How it works

### 1. Reading the rhythm notes

In step 2 we skipped the text after a `+` mark. Now we keep it as that mark's `note`:

    sample 60:      '+'  "(AFIB"     AFib starts
    sample 136226:  '+'  "(NOD"      a different rhythm
    sample 138552:  '+'  "(N"        normal rhythm

### 2. Which beats are AFib

`afib_flags` walks through the beats and the notes together, in time order, remembering the
latest rhythm. A beat is AFib if the latest note before it was `(AFIB`.

### 3. The input: the last 30 gaps

For each beat, the 30 gaps up to it, each divided by their average, so 1 means an average gap
whatever the heart rate. The first beats, with fewer than 30 gaps before them, get 1s for the
missing ones.

### 4. The network

    30 gaps -> Linear(30, 16) -> relu -> Linear(16, 2) -> "not AFib" / "AFib"

This one needs a hidden layer. Irregular means neighbouring gaps differ in either direction,
and a single linear layer can't measure "how different, whichever way". relu can build it:
|a - b| = relu(a - b) + relu(b - a). The gaps are scaled like the beat timing:
(gap - 1) × 10.

It has about 500 weights, and an epoch takes under a quarter of a second.

### 5. The data

Our 18 MIT-BIH training patients only have one with AFib (203). That's not enough to learn
from, so we also use a second database: the MIT-BIH Atrial Fibrillation Database, 25 patients,
about 10 hours each, with the AFib episodes marked by cardiologists. We only need the label
files, not the signal, since the detector only uses timing. (Its beat positions were found by
a computer program and not checked by hand, but the AFib episodes were.)

    training:    the AF Database (every 5th beat) + the 18 MIT-BIH training patients
    validation:  the same 4 patients as train_ecg: 119, 201, 220, 223
    exam:        the 22 DS2 patients, only with ./build/train_afib final

At first we trained on the AF Database alone. It caught 98% of AFib, but it called lots of
beats AFib in patients with many V beats: 890 in patient 119, 847 in 106, 831 in 208. A V beat
comes early, then a long pause, so for a moment the rhythm looks irregular. The AF Database
patients are mostly clean apart from their AFib, so the network had learned "irregular = AFib".
Adding the MIT-BIH training patients, with lots of S and V beats in steady rhythms, taught it
the difference: in patient 119, false AFib went from 890 beats to 281.

### 6. The AFib rule

In `train_ecg`, when the AFib detector says AFib and the beat network says S, we call the
beat N. In AFib there's no steady rhythm, so "came early" isn't evidence of an S beat.

## How to run it

    sh scripts/download_afdb.sh
    cmake --build build
    ./build/train_afib            # about 10 seconds, saves data/afib_weights.txt
    ./build/train_ecg             # now prints the scores with and without the AFib rule

## Results

The AFib detector on the validation patients (3 runs added together):

                         guessed: not AFib    AFib
      true not AFib                 19182    3624
      true AFib                       127    2516
      AFib beats caught: 95.2%, right when it says AFib: 41.0%, not-AFib beats right: 84.1%

It catches almost all AFib. Its false alarms are mostly in patient 201's other irregular
rhythms (555 beats), and around S and V beats in 220 and 119.

The beat network, with and without the AFib rule (validation, 3 runs added together):

| | S caught | S right when called | N right | V caught |
|---|---|---|---|---|
| without the AFib rule | 38.0% | 20.8% | 91.8% | 82.6% |
| with the AFib rule | 18.2% | 50.0% | 97.0% | 82.6% |

The rule cut the false S alarms from 1,269 to 155: when it says S, it's now right half the time
instead of 1 in 5. But it also lost half of the real S beats. Several S beats close together
make the rhythm look irregular too, so the AFib detector fires there, and the rule throws those
S beats away.

We tried only using the rule when the detector is very sure:

| use the rule when AFib chance is over | S caught | S right when called | N right |
|---|---|---|---|
| 50% | 18.2% | 50.0% | 97.0% |
| 80% | 24.3% | 33.3% | 95.7% |
| 95% | 29.3% | 24.2% | 93.9% |
| never | 38.0% | 20.8% | 91.8% |

It just slides along the same trade-off: more S caught means more false alarms. There's no
setting that gets both. So the AFib detector is useful in two ways, a monitor that says "AFib
right now" and far fewer false S alarms, but it doesn't make S beats easier to find. That would
need the beat network itself to see more, like a longer window with the P wave.

`train_ecg` prints both versions, and the exam will report both.

## The final exam

With every choice made on the validation patients, we ran the exam once, on the 22 DS2
patients the networks had never seen:

    ./build/train_afib final
    ./build/train_ecg final

The AFib detector (3 runs added together):

                         guessed: not AFib    AFib
      true not AFib                100742   23047
      true AFib                      4427   18940
      AFib beats caught: 81.1%, right when it says AFib: 45.1%, not-AFib beats right: 81.4%

The beat network (3 runs added together, 49,692 beats):

| | N right | S caught | S right when called | V caught | V right when called | overall |
|---|---|---|---|---|---|---|
| without the AFib rule | 89.7% | 45.8% | 31.0% | 88.4% | 68.2% | 87.40% |
| with the AFib rule | 93.0% | 6.0% | 20.6% | 88.4% | 68.2% | 88.83% |

Compared with the step 5 exam (one run, no timing, no weights): S caught went from 1.0% to
45.8%, and V caught from 75.6% to 88.4%. Overall accuracy went down (92.47% to 87.40%),
because the network now calls more normal beats S or V. That's the price of catching the rare
beats, and why overall accuracy alone isn't the score to watch.

### Why the AFib rule failed on the exam

On validation the rule was a fair trade. On the exam it threw away almost every S beat. We
looked at where (only to explain it, nothing was changed afterwards):

- 1,382 of the exam's 1,837 S beats come from one patient, 232
- 232 doesn't have AFib, but very long pauses between beats and runs of S beats, so the rhythm
  is very irregular
- the AFib detector called 1,310 of 232's S beats AFib, and the rule turned them into N

The same patient explains why the runs differ so much on the exam (S caught 14%, 37% and 87%
without the rule): when 3/4 of the S beats come from one person, whether a run gets that one
person right decides the score.

### What we learned

- Timing and the weighted loss really do help: S and V both improved a lot on new patients.
- The AFib detector is useful on its own (81% of AFib caught on new patients), but the AFib
  rule isn't safe: an irregular rhythm that isn't AFib can wipe out the S beats. A rule that
  looked good on 4 validation patients didn't hold up on 22 new ones.
- With so few patients holding most of the S beats, a single score can swing a lot. Any S
  number here should be read as "roughly", not exactly.

The exam is done, so these numbers are final: we don't change the networks to improve them.
