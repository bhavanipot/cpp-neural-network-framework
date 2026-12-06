# Step 2: reading the labels

## What we're doing

In step 1 we read the signal, but the computer doesn't know what any of the spikes mean. For
every recording, cardiologists went through all 30 minutes and marked every heartbeat: where
it is, and what kind it is. That's saved in the `.atr` file.

These labels are our answer key, like the labels file in MNIST. The signal is the pictures,
and the labels say what each one is. We need both to train.

## The files

- `include/nnf/ecg.h`, `src/ecg.cpp` - `load_labels`, which reads a `.atr` file into a list of
  `Label`s (a position and a letter)
- `examples/show_ecg.cpp` - now prints each beat's letter under the drawing
- `tests/test_ecg.cpp` - tests on a tiny hand-made labels file
- a few lines in the ecg section of `examples/demo.cpp`

## How it works

### What we get back

    struct Label {
        size_t sample;  // where it is (sample 360 = 1 second in)
        char symbol;    // what it is: 'N', 'V', 'A', ...
    };

For recording 100 the list starts like this:

    + at 18     (rhythm change: normal rhythm starts)
    N at 77
    N at 370
    N at 662

### How the file is stored

The file is a list of 2-byte numbers. Each number holds two things:

    kind = number / 1024    (the top 6 bits: what the mark is, 1 = N, 5 = V, 8 = A, ...)
    gap  = number % 1024    (the bottom 10 bits: how many samples since the last mark)

We keep adding up the gaps, and that tells us where each mark is. These are the real first
bytes of `100.atr`:

    12 70  -> 0x7012 -> kind 28 (+), gap 18    -> at 18
    03 FC  -> 0xFC03 -> kind 63, 3 bytes of text follow: "(N"
    3B 04  -> 0x043B -> kind 1 (N),  gap 59    -> at 77
    25 05  -> 0x0525 -> kind 1 (N),  gap 293   -> at 370

The low byte comes first, so `12 70` is 0x7012. A gap of 293 samples is about 0.8 seconds,
which is a normal heartbeat.

A few kinds aren't marks:

- **63** - some text follows (like `(N`), and the gap is its length. We skip it.
- **59** - the gap was too big for 10 bits, so the real gap is in the next 4 bytes.
- **60, 61, 62** - extra details we don't need. No time passes.
- **0 with gap 0** - the end of the file.

### The letters

The kind number turns into PhysioNet's letter with a small table: 1 is `N`, 2 is `L`, 5 is
`V`, 8 is `A`, and so on. We keep every mark for now, even ones that aren't beats (like `+` or
`~` for noise). Step 3 picks out the beats and groups them into N/S/V/F/Q.

## How to run it

    cmake --build build
    ./build/show_ecg 208 60       # recording 208 with its labels underneath
    ctest --test-dir build        # includes the new label tests

## Results

Recording 208, 60 seconds in. The wide beats with a deep dip are marked V, and one is F, a mix
of a normal beat and a V beat:

              ##                 #               #               #
              ##                ##               #               #            #
              ###               ##               #               #           ####
             ## #               ##               ##              ##          #  #
     ####   ##  #           ##  ##   #####  ###  ##   ####   ## # #          #  #
    ##  #####   ##     ###############   #### #########  ######## #    #### ##  #
                 #    ##                                          ###### ####   #     ########
                 ##  ##                                                         ##    ##
                  ####                                                           ##  ##
                                                                                  ####
              V                  N               N               F     +      V

Across all 48 recordings we read 112,647 marks. The counts match PhysioNet's own table
exactly:

| letter | what it is | count |
|---|---|---|
| N | normal | 75,052 |
| L | left bundle branch block | 8,075 |
| R | right bundle branch block | 7,259 |
| V | from the lower heart (ventricular) | 7,130 |
| / | paced (from a pacemaker) | 7,028 |
| A | early, from the upper heart (atrial) | 2,546 |
| f | mix of paced and normal | 982 |
| F | mix of V and normal | 803 |
| ! | ventricular flutter wave | 472 |
| j | junctional escape | 229 |
| a | aberrated atrial early | 150 |
| E | ventricular escape | 106 |
| J | junctional early | 83 |
| Q | can't be classified | 33 |
| e | atrial escape | 16 |
| S | supraventricular early | 2 |

That's 109,966 beats. The other 2,681 marks aren't beats: rhythm changes (`+`), noise (`~`),
comments (`"`), and a few others.

Most beats are normal. V has about 7,000 beats, S-type beats (A, a, J, S, ...) about 2,800,
and F only 803. That's why step 6 needs a weighted loss.
