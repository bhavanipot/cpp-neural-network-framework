# Step 1: reading MIT-BIH

## What we're doing

MIT-BIH is a set of 48 heart recordings. Each one is 30 minutes long and was recorded from 2
sensors on the chest. The heart's electrical signal was measured 360 times a second, so each
recording is just a long list of numbers.

In this step we download the recordings, read the numbers into memory, and draw a few seconds
of heartbeat in the terminal.

## The files

Each recording comes as 3 files:

- `100.hea` - a short text file that says how to read the other two
- `100.dat` - the signal
- `100.atr` - the labels the cardiologists added (we read these in step 2)

What we added:

- `scripts/download_mitdb.sh` - downloads all 48 recordings into `data/mitdb/` (about 91 MB),
  straight from PhysioNet: https://physionet.org/files/mitdb/1.0.0/ (e.g. `100.hea` is at
  https://physionet.org/files/mitdb/1.0.0/100.hea). See the [overview](README.md) for the
  license and credits.
- `include/nnf/ecg.h`, `src/ecg.cpp` - `load_record`, which reads a recording into an `EcgRecord`
- `examples/show_ecg.cpp` - draws 3 seconds of a recording in the terminal
- `tests/test_ecg.cpp` - tests on a tiny hand-made recording
- a short ecg section in `examples/demo.cpp`

## How it works

### The header

`100.hea` looks like this:

    100 2 360 650000
    100.dat 212 200 11 1024 995 -22131 0 MLII
    100.dat 212 200 11 1024 1011 20052 0 V5

The first line says: recording 100 has 2 leads, 360 measurements a second, and 650,000
measurements per lead (30 minutes). Then there is one line per lead. The parts we use:

- `212` - how the numbers are packed (see below)
- `200` - the gain: 200 raw units = 1 millivolt
- `1024` - the zero point: the raw value that means 0 mV
- `995` - the first value, and `-22131` - all the values added up (the checksum)
- `MLII` - the lead's name

### How the signal is stored

To save space, every 2 numbers are packed into 3 bytes. Each number gets 12 bits.

    number A = byte 0 + (low half of byte 1) × 256
    number B = byte 2 + (high half of byte 1) × 256

For example, the bytes E3 33 F3 give:

    A = 227 + 3 × 256 = 995
    B = 243 + 3 × 256 = 1011

The 2 leads take turns, so A is lead 1 and B is lead 2, then the next 3 bytes are the next
moment in time.

12 bits can hold 0 to 4095. Numbers above 2047 mean negative numbers, so we take away 4096
(4095 means -1).

### Turning it into millivolts

Take away the zero point and divide by the gain:

    (995 - 1024) / 200 = -0.145 mV

### Checking we read it right

The header gives each lead's first value and checksum. After reading, we check both. If
either doesn't match, `load_record` throws an error, so a reading mistake can't slip through.

## How to run it

    sh scripts/download_mitdb.sh
    cmake --build build
    ./build/show_ecg              # recording 100, the first 3 seconds
    ./build/show_ecg 208 60       # recording 208, starting 60 seconds in
    ctest --test-dir build        # all tests, including test_ecg

## Results

All 48 recordings read correctly: every first value and checksum matches its header.

Recording 100, first 3 seconds. The tall spikes are heartbeats:

                                  #                        #                      #
          #                       ##                       #                      ##
          #                       ##                       #                      ##
          #                       ##                       #                      ##
          #                       ##                      ##                      ##
    ###   #                  ##   ##                  #   ##                      ##
      ###### # #    ############# ##        ######   ###  ##        ####    ####  ##       ###
         ###########     ###   ############ ##########  ############# #######  #############
         ##                      ###     ###              ## #    ##             ###
                                                          #                      ##

Recording 208 looks very different: some beats are wide, with a deep dip after them. [Step 2](02-beat-labels.md)'s
labels will tell us which beats are abnormal.

       #                                                      #
       ##            #                                       ##
       ##            #                      #                ##
       ##            ##                     #                ##            #
       ##           # #                     #               # #           # #
    #  ##    ###   ##  #                #  ##    ## #    #### #          ##  #
    ########## #####   #        ##################  ########  #       #  #   #          ######
         ####          #     ####             #                #     #####   #     ##########
                       ##   #                                  ###  #        ##   ##
                        ## ##                                    ####         ##  #
                         ###                                                   ####
