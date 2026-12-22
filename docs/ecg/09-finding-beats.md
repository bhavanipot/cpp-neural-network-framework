# Step 9: finding the beats ourselves

## What we're doing

The monitor in step 8 had one shortcut: it got where each beat is from the doctors' label file.
It never read their letters, but a real monitor only gets the signal, and has to find the beats
itself.

So we add a beat finder: not a neural network, but a classic recipe (Pan & Tompkins, 1985)
that turns the raw signal into "a beat happened here". Then the monitor runs on the signal alone.

    record 100, first 10 s, beats we found:      77 370 663 947 1231 1515 1809 2045 2403 2706 2998 3283 3560
    record 100, first 10 s, the doctors' beats:  77 370 662 946 1231 1515 1809 2044 2402 2706 2998 3282 3560

### Where the recipe comes from

The beat finder follows a classic method, simplified:

- Pan J, Tompkins WJ. A real-time QRS detection algorithm. *IEEE Transactions on Biomedical
  Engineering* BME-32(3):230-236 (1985).

The ideas we use from it: the slope, squaring, smoothing over 0.15 s, the adaptive threshold
(moving 1/8 of the way each time), waiting 0.2 s between beats, the T-wave check, and
search-back at 1.66 times the usual gap. What we left out: the original first filters the
signal to remove noise (a band-pass filter, 5 to 15 Hz), and keeps two sets of thresholds, one on
the filtered signal and one on the smoothed humps. We use only the humps.

The way we score it comes from the standard for testing heart monitors:

- ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm and ST segment
  measurement algorithms. Association for the Advancement of Medical Instrumentation.

## The files

- `include/nnf/ecg.h`, `src/ecg.cpp`:
  - `find_beats(signal, rate)` - where the beats are, from the signal alone
  - `match_beats(found, labels, tolerance)` - the standard score: how many of the doctors' beats
    we found, how many we missed, and how many we found where there was no beat
- `examples/detect_beats.cpp` - scores `find_beats` on the training and validation patients, and on
  the exam patients with `final`
- `examples/monitor_ecg.cpp` - a `detect` option: use our beats instead of the doctors'
- `tests/test_ecg.cpp` - made-up signals: clean spikes, drift, T waves, a spike pointing down, two
  spikes too close together, one small beat, and a flat line
- two lines in the ecg section of `examples/demo.cpp`

## How it works

Just looking for high points doesn't work: a tall T wave, or the whole line drifting up as the
patient breathes, can be higher than a small spike. What makes a spike different is that it's
steep. So we look for steepness, not height.

### 1. Slope

    slope[n] = signal[n] - signal[n - 4]       the change over 4 samples (0.011 s)

Flat line or drift: about 0.01. T wave: about 0.05. Spike: about 0.8. Drift disappears for free,
because it changes slowly.

### 2. Square it

    squared[n] = slope[n] × slope[n]

Always positive, so a spike pointing down counts too. And big things get much bigger than small
ones: 0.05² = 0.0025, but 0.8² = 0.64, 256 times more.

### 3. Smooth it

    energy[n] = the average of squared over the last 54 samples (0.15 s)

A spike has an up-slope and a down-slope. Averaging over about one spike's width joins them into
one smooth hump per beat.

### 4. Is the hump a beat?

We keep two running levels: how tall the beat humps have been lately, and how tall the other
humps have been.

    threshold = noise level + 0.25 × (beat level - noise level)

A hump is a beat if:

- its top is over the threshold
- it's at least 0.2 s after the last beat (a heart can't beat faster)
- it isn't a T wave: a hump less than 0.36 s after a beat, and less than half its height, is
  taken to be that beat's T wave

Each beat moves the beat level 1/8 of the way towards its height, and every other hump does the
same to the noise level. So the threshold adapts: it drops for a patient with small beats, and
rises when the signal gets noisy. The first 2 seconds set the starting levels.

### 5. Search-back

Sometimes one beat is much smaller than the others, and its hump stays under the threshold. If
no beat comes for 1.66 times the usual gap, one was probably missed. So we go back to the biggest
hump since the last beat, and take it as a beat if it's at least half the threshold.

### 6. The exact peak

The hump comes a little after the spike, because of the averaging. So in the 0.15 s before the
hump's top, we take the point of the raw signal furthest from the middle, up or down. That's
the R peak, where the beat network expects the centre of its window.

### Live

`find_beats` only looks back, except that it needs 0.15 s after a hump's top to be sure it was
the top. So a beat is known about 0.3 s after its peak. The monitor waits 0.5 s after a peak for
the window anyway, so that adds no delay.

### Scoring

The standard way (ANSI/AAMI EC57): one of our beats matches a doctor's beat if it's within
0.15 s of it. Then:

- found: of the doctors' beats, how many we matched
- right: of the beats we found, how many were real

## How to run it

    ./build/detect_beats                     # the training and validation patients
    ./build/detect_beats final               # and the exam patients (once)
    ./build/monitor_ecg 219 fast detect      # the monitor, on the signal alone

## Results

### Choosing the settings (the 22 training and validation patients)

| | found | right | missed | extra |
|---|---|---|---|---|
| steps 1-4 | 98.87% | 99.37% | 577 | 321 |
| with search-back | 99.64% | 98.95% | 184 | 541 |

Search-back found 393 more real beats, and added 220 extra ones. Fewer mistakes overall, so we
kept it.

353 of the extra beats are in one patient, 207, during ventricular flutter: the lower heart
quivering very fast. The doctors don't mark beats there, so anything we find counts as extra.
The standard actually leaves those stretches out of the score. We kept the simple score, so the
numbers above are a little worse than the standard way would give.

### The exam (the 22 exam patients, once, after the settings were fixed)

    all together: found 99.71%, right 99.68%  (missed 142, extra 158)
    our peaks are on average 1.3 samples (3.6 ms) from the doctors'

Better than on the training patients, and close to the original paper (Pan & Tompkins reported
99.3% on the whole of MIT-BIH). The hardest patient was 228, which has noisy stretches: 97.6%
found.

### The whole monitor, on the signal alone

The beat network (run 1, live timing) on all 22 exam patients, with the beats from the doctors
or from `find_beats`:

| beats from | N right | S caught | S right when called | V caught | V right when called | overall |
|---|---|---|---|---|---|---|
| the doctors | 89.6% | 14.4% | 17.3% | 83.6% | 63.8% | 85.7% |
| `find_beats` | 91.8% | 14.6% | 17.4% | 78.5% | 63.1% | 87.4% |

Almost the same, except V caught drops about 5 points. The network learned with its window
centred exactly on the doctors' marks. V beats are wide and oddly shaped, so our "furthest from
the middle" point can land a few samples away from where the doctors put the mark, and the
window shifts. On top of that, 157 extra beats were found where the doctors have none, and 64 of
those were called abnormal.

So the monitor now runs from the raw signal alone, end to end, and does about as well as with
the doctors' beat positions.
