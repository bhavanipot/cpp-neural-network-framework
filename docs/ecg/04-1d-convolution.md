# Step 4: 1-D convolution

## What we're doing

A heartbeat is a wavy line, not a picture. To spot shapes in it, like a sharp spike, a wide
bump or a deep dip, we want small filters that slide along the line and check every position.

That's what we built for MNIST with `conv2d`, but there the filters slid across and down. Here
they only slide one way, along time. A beat is like a picture 1 row tall.

We don't train on heartbeats yet. This step builds the layer and tests it.

## The files

- `include/nnf/tensor.h`, `src/tensor.cpp`:
  - `conv1d(x, w, bias)` - slides filters along signals
  - `max_pool1d(x)` - keeps the bigger number of each pair, halving the length
- `include/nnf/layers.h`, `src/layers.cpp` - the `Conv1d` layer, which holds the filters and
  biases
- `tests/test_tensor.cpp`, `tests/test_layers.cpp` - tests, including a tiny learning test
- 2 lines in the convolution part of `examples/demo.cpp`

## How it works

### Sliding a filter

A filter is a few numbers, e.g. 5. At each position we multiply the 5 numbers under it by the
filter and add them up:

    beat:    0.0  0.1  0.2  1.5  0.3  0.1  0.0
    filter: [-1   -1   4    -1   -1]              <- big where the middle sticks out

    position 0: -0.0 - 0.1 + 4×0.2 - 1.5 - 0.3 = -1.1
    position 1: -0.1 - 0.2 + 4×1.5 - 0.3 - 0.1 =  5.3   <- the spike
    position 2: -0.2 - 1.5 + 4×0.3 - 0.1 - 0.0 = -0.6

The result is a map: how much each position looks like the filter's shape. The same 5 numbers
check every position, so it doesn't matter where the spike is.

We don't pick the filters. They start random and training shapes them, like the stroke filters
in MNIST.

### The shapes

    x     {batch, channels, length}           e.g. {64, 1, 270}: 64 beats, 1 lead
    w     {filters, channels, k}              e.g. {16, 1, 7}: 16 filters, 7 long
    bias  {filters}                           one number added to each map
    out   {batch, filters, length - k + 1}    e.g. {64, 16, 264}

Channels are the same as in conv2d: 1 for one lead, or the number of maps from the layer before.
A second conv layer reads all 16 maps at once, so it can combine them, e.g. "wide spike AND
deep dip after it" looks like a V beat.

### Making it fast

We use the same trick as conv2d (im2col): copy every patch into a table, so the whole
convolution is one matmul. That reuses the fast matmul code we already have. `im2col_1d` is
conv2d's `im2col` with the "down" loops taken out:

    cols[c × k + j][pos] = x[b][c][pos + j]

The blame (backward) is also the same as conv2d's, and the beats are split across threads.

### Pooling

`max_pool1d` keeps the bigger number of each pair:

    [1, 3, 2, 0, 5, 4]  ->  [3, 2, 5]

Its blame only goes to the number that won. If the length is odd, the last number has no pair
and is dropped.

## How to run it

    cmake --build build
    ./build/demo                  # the convolution part prints the spike example
    ctest --test-dir build

## Results

The tests check:

- the spike example above gives `[-1.1, 5.3, -0.6]`
- big random signals match a slow, plain version of the formula, with threads on
- the gradient checker agrees with the blame for the signal, the filters and the bias
- a tiny network (conv1d -> relu -> pool -> linear) learns to tell a narrow spike from a wide
  bump, wherever it is in the signal

We also broke the code on purpose to make sure the tests notice: `=` instead of `+=` when
sending blame back gave 36,664 failures, and sending the pool's blame to the wrong number gave 3.

Speed, on real beats from recording 208, with the model we're planning
(conv 1->16 -> pool -> conv 16->32 -> pool -> linear -> 5 scores): about 8 ms per batch of 64,
so roughly 6 seconds for 50,000 beats.
