#pragma once
#include <string>
#include <vector>
#include "nnf/tensor.h"

namespace nnf {

// one ECG recording: every lead's signal in millivolts
//a lead is one sensor position on the chest; MIT-BIH has 2 per recording
struct EcgRecord {
    size_t rate;                            //measurements per second (360 for MIT-BIH)
    std::vector<std::string> lead_names;    //e.g. {"MLII", "V5"}
    std::vector<std::vector<float>> leads;  //leads[0] is lead 1's signal, one number per measurement, in mV
};

//read a recording in the PhysioNet (WFDB) format, e.g. load_record("data/mitdb/100")
//reads 100.hea (the header) and 100.dat (the signal, stored in "format 212")
//(download MIT-BIH with scripts/download_mitdb.sh)
EcgRecord load_record(const std::string& path);

// one mark a cardiologist put on the recording
struct Label {
    size_t sample;  //where it is, counted in measurements from the start (sample 360 = 1 second in)
    char symbol;    //what it is, PhysioNet's letters: 'N' normal beat, 'V', 'A', ... and '+' for a rhythm change
};

//read a recording's labels, e.g. load_labels("data/mitdb/100") reads 100.atr
//keeps every mark, beats and non-beats; step 3 picks out the beats
std::vector<Label> load_labels(const std::string& path);

// heartbeats cut out of a recording, and their classes (like MnistData, one row per beat)
struct BeatData {
    Tensor windows;               //{count, before + after}: the signal around each beat, centred around 0, in mV
    Tensor rr;                    //{count, 2}: each beat's timing, {gap before, gap after} ÷ the usual gap
    std::vector<size_t> labels;   //the class of each beat: 0 = N, 1 = S, 2 = V, 3 = F, 4 = Q
};

//the timing of every beat: how early or late it came, compared with the usual gap between beats
//gives 2 numbers per label, in the same order: {gap before ÷ usual gap, gap after ÷ usual gap}
//  usual gap = the average gap between beats over the whole recording
//  1.0 = on time, 0.6 = came early (like an S beat), 1.4 = a long pause
//marks that aren't beats (like '+') are skipped when measuring gaps, and get {1, 1}
//the first beat has no gap before and the last has no gap after: those get 1 (as if on time)
//(the usual gap uses the whole recording, and the gap after needs the next beat; a real-time
//version would use an average of recent beats and wait for the next one)
std::vector<float> beat_timing(const std::vector<Label>& labels);

//the standard AAMI group for one of PhysioNet's beat letters:
//  0 N: N L R e j   (normal, and beats that act normal)
//  1 S: A a J S     (early beats from the upper heart)
//  2 V: V E         (beats from the lower heart)
//  3 F: F           (a mix of V and normal)
//  4 Q: / f Q       (paced, or can't be classified)
//returns -1 for marks that aren't beats, like '+' or '~'
int aami_class(char symbol);

//read a recording and its labels, and cut a window around every beat from the MLII lead:
//`before` measurements before the beat's peak and `after` from the peak on
//(90 and 180 = 0.25 s before and 0.5 s after, enough for the P wave before and the T wave after)
//marks that aren't beats, and beats too close to the start or end for a full window, are skipped
//each beat's timing (beat_timing) goes in rr, in the same row as its window
BeatData load_beats(const std::string& path, size_t before = 90, size_t after = 180);

//load_beats for every recording in the list, joined into one table
//e.g. load_patients("data/mitdb", {"101", "106"}) = 101's beats, then 106's
BeatData load_patients(const std::string& folder, const std::vector<std::string>& records,
                       size_t before = 90, size_t after = 180);

//beats start, start + 1, ... as a smaller set, for training a few at a time (like MNIST's batch)
BeatData batch(const BeatData& data, size_t start, size_t count);

//the same beats and classes in a random order (each beat keeps its own class), like MNIST's shuffle
BeatData shuffle(const BeatData& data, unsigned seed);

}  // namespace nnf
