# Step 8: a real-time monitor

## What we're doing

Until now we've scored the networks on whole recordings at once. A real monitor doesn't get
the recording at once: the signal arrives 360 measurements a second, and each beat has to be
labelled soon after it happens, using only what has arrived so far.

So we play an exam patient's recording at its true speed and label each beat as it comes in,
with the networks we already trained. Nothing is retrained: the exam is done, so the networks
stay as they are.

    playing record 219 at real speed: 30 minutes, 2154 beats

    [00:00.8]    (doctors: AFib starts here)
    [00:28.4]  AFIB STARTED
    [00:38.5]  V beat                (doctors: V)
    [01:07.9]  V beat                (doctors: V)
    ...

## The files

- `include/nnf/ecg.h`, `src/ecg.cpp` - `live_timing`: the beat timing, using only the past
- `examples/ecg_net.h` - the beat network and its window size, moved out of `train_ecg.cpp` so
  the monitor can use it too (no changes to it)
- `examples/monitor_ecg.cpp` - the monitor
- `tests/test_ecg.cpp` - a test for `live_timing`, including one that the future doesn't change it
- a line in the ecg section of `examples/demo.cpp`: the same beat's timing, both ways

## How it works

### 1. Measurements arrive

Every 0.1 s, 36 more measurements arrive (and the program waits 0.1 s, so it runs at real
speed; with `fast` it doesn't wait).

### 2. When can we label a beat?

We know where the beats are from the label file. We use where they are, never the doctors'
letters (a real monitor would find the beats itself; that could be a later step).

A beat can be labelled once we have:

- its window: up to 0.5 s after the peak
- the next beat, for the "gap after"

So each label comes out a little under a second late, about one beat. That's normal for monitors.

### 3. Timing without the future

The timing numbers divide each gap by the usual gap. In training, the usual gap was the average
over the whole 30-minute recording, which a live monitor can't know yet. So `live_timing` uses
the average of the last 30 gaps instead, like the AFib detector:

    beats at 0, 800, 1600, 2100 (an S beat), 3200, with the last 3 gaps:
      beat at 2100: last gaps 800, 800, 500 -> usual 700 -> gap before 500 ÷ 700 = 0.71
    whole recording: usual 800 -> gap before 500 ÷ 800 = 0.625

Patient 220's first S beat: 0.61, 1.11 with the whole recording, 0.65, 1.19 live. Close, but not
the same as what the network learned from, so we score both.

### 4. Label it, and time it

The window, the 2 timing numbers and the last 30 gaps go into the beat network and the AFib
detector (run 1's saved weights from `train_ecg` and `train_afib`). We time those two calls.

### 5. What it shows

- beats that aren't normal, next to what the doctors said
- the AFib alarm. It only switches when the detector says the other thing 10 beats in a row,
  so it doesn't flicker on and off
- where the doctors' AFib starts and ends, to compare

The AFib rule (S becomes N in AFib) stays off: the exam showed it can throw away real S beats.

## How to run it

    ./build/train_afib && ./build/train_ecg   # once, if data/ doesn't have the weights yet
    ./build/monitor_ecg 219                   # real speed: 30 minutes, Ctrl-C to stop
    ./build/monitor_ecg 219 fast              # no waiting, with the summary at the end

Any record number works, e.g. `./build/monitor_ecg 100`.

## Results

### Speed

    time per beat (both networks): 0.075 ms on average, 0.162 ms at most
    a new beat arrives about every 838 ms

Labelling a beat takes about 1/10,000th of the time until the next one arrives. A CPU has
plenty of room for this, even a small one.

### Live timing costs almost nothing

On 4 exam patients (run 1 of the beat network):

| record | live timing | whole-recording timing |
|---|---|---|
| 100 | N 100%, S 72.7% caught | N 100%, S 75.8% caught |
| 219 | N 76.7%, V 82.8% caught | N 71.5%, V 84.4% caught |
| 232 | S 1.7% caught | S 0.8% caught |
| 233 | N 64.9%, V 85.4% caught | N 64.9%, V 85.5% caught |

Some numbers go up a little, some down a little. On all 22 exam patients together (run 1):

| | N right | S caught | S right when called | V caught | V right when called | overall |
|---|---|---|---|---|---|---|
| whole-recording timing | 88.6% | 14.0% | 12.5% | 83.6% | 64.0% | 84.8% |
| live timing | 89.6% | 14.4% | 17.3% | 83.6% | 63.8% | 85.7% |

So not looking into the future costs nothing, and the exam's numbers describe the live monitor
fairly too. (The monitor uses run 1, which was the weakest run for S in the exam: 14%, against
37% and 87% for runs 2 and 3. We don't switch to run 3: picking it because of its exam score
would turn the exam into a practice test. The honest number is the average, about 46%.)

### What it's like to watch

- **Record 100** (mostly normal): quiet. It shows the S beats, and gets most of them right.
- **Record 233** (lots of V beats): it catches 85% of the V beats, and when it says V it's right
  98% of the time. But it calls about a third of the normal beats F, so it's noisy.
- **Record 219** (AFib): the AFib alarm comes on 28 seconds in and stays on: it was on for 97%
  of the beats the doctors marked AFib. It didn't switch off in the short normal stretches
  between AFib episodes, but most of those are 10 to 25 seconds long, shorter than the 30 gaps
  the detector looks at. Without the AFib rule, it also shows about 450 false S beats in 30
  minutes, during the AFib.
- **Record 232** (long pauses, lots of S beats): the AFib alarm is on almost the whole time,
  though it isn't AFib, and almost none of the S beats are caught. The same patient that broke
  the AFib rule in the exam.

So it works as a real-time monitor, and it's fast, but it would raise too many false alarms
to use for real. The weak spots are the same as in the exam: S beats, and irregular rhythms
that aren't AFib.
