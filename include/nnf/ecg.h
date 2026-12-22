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
    std::string note = "";  //text the cardiologists added, e.g. "(AFIB" on a '+' where atrial fibrillation
                            //starts, or "(N" where normal rhythm starts. empty for most marks
};

//read a recording's labels, e.g. load_labels("data/mitdb/100") reads 100.atr
//keeps every mark, beats and non-beats; step 3 picks out the beats
//extension: "atr" for the cardiologists' labels; other label files in the same format work too,
//e.g. "qrs" for the AF Database's beat positions
std::vector<Label> load_labels(const std::string& path, const std::string& extension = "atr");

// heartbeats cut out of a recording, and their classes (like MnistData, one row per beat)
struct BeatData {
    Tensor windows;               //{count, before + after}: the signal around each beat, centred around 0, in mV
    Tensor rr;                    //{count, 2}: each beat's timing, {gap before, gap after} ÷ the usual gap
    Tensor recent;                //{count, 30}: the last 30 gaps up to each beat (recent_gaps), for the AFib detector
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

//beat_timing for a live monitor, which can't see the future: the same 2 numbers per label,
//{gap before ÷ usual gap, gap after ÷ usual gap}, but the usual gap is the average of the last
//`count` gaps up to the beat (like recent_gaps), not of the whole recording.
//only the past is used, plus the one next beat for the gap after
//the first beat has no gaps to average yet: it gets {1, 1}, and so do marks that aren't beats
std::vector<float> live_timing(const std::vector<Label>& labels, size_t count = 30);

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
//each beat's timing (beat_timing) goes in rr, and its last 30 gaps (recent_gaps) in recent,
//in the same row as its window
BeatData load_beats(const std::string& path, size_t before = 90, size_t after = 180);

//load_beats for every recording in the list, joined into one table
//e.g. load_patients("data/mitdb", {"101", "106"}) = 101's beats, then 106's
BeatData load_patients(const std::string& folder, const std::vector<std::string>& records,
                       size_t before = 90, size_t after = 180);

//beats start, start + 1, ... as a smaller set, for training a few at a time (like MNIST's batch)
BeatData batch(const BeatData& data, size_t start, size_t count);

//the same beats and classes in a random order (each beat keeps its own class), like MNIST's shuffle
BeatData shuffle(const BeatData& data, unsigned seed);

// ---- atrial fibrillation (AFib): a rhythm, seen over many beats ----

//for each label in `beats`: 1 if it's inside an AFib episode, 0 if not, going by the
//cardiologists' rhythm notes in `notes` ("(AFIB" starts an episode, any other note like "(N" ends it)
//beats and notes can come from the same file (MIT-BIH .atr) or different ones (AF Database .qrs and .atr)
std::vector<size_t> afib_flags(const std::vector<Label>& beats, const std::vector<Label>& notes);

//for each label: the last `count` gaps between beats up to it (oldest first), each ÷ their
//average, so 1 = an average gap, whatever the heart rate:
//  steady: 1.00 1.01 0.99 1.02 ...      AFib: 0.62 1.12 0.81 1.37 ...
//count numbers per label. marks that aren't beats get all 1s, and so do the missing gaps of
//the first beats (fewer than `count` gaps before them)
std::vector<float> recent_gaps(const std::vector<Label>& labels, size_t count);

// stretches of rhythm and whether each is AFib, for training an AFib detector
struct RhythmData {
    Tensor gaps;                  //{count, gap_count}: the recent gaps up to each beat (recent_gaps)
    std::vector<size_t> labels;   //1 = in AFib, 0 = not
};

//one row per beat (every `every`-th beat, starting once there are `gap_count` gaps to look at):
//its recent gaps, and whether the cardiologists marked it as AFib
//beats come from path.beat_extension, the rhythm notes from path.atr, e.g.
//  load_rhythm("data/afdb/04015", "qrs", 5)    the AF Database: beats in .qrs, notes in .atr
//  load_rhythm("data/mitdb/201", "atr", 1)     MIT-BIH: both in .atr
RhythmData load_rhythm(const std::string& path, const std::string& beat_extension, size_t every,
                       size_t gap_count = 30);

//load_rhythm for every recording in the list, joined into one table
RhythmData load_rhythms(const std::string& folder, const std::vector<std::string>& records,
                        const std::string& beat_extension, size_t every, size_t gap_count = 30);

//rows start, start + 1, ... and a random order, like the BeatData ones
RhythmData batch(const RhythmData& data, size_t start, size_t count);
RhythmData shuffle(const RhythmData& data, unsigned seed);

// ---- finding the beats ourselves, from the raw signal ----

//where the beats are (the sample of each R peak), found from the signal alone, no labels.
//the classic recipe (Pan & Tompkins 1985), simplified:
//  1. slope: how steep the signal is (the change over 4 samples). spikes are steep, drift isn't
//  2. square it: always positive, and big slopes become much bigger than small ones
//  3. average it over 0.15 s: one smooth hump per beat
//  4. a hump is a beat if it's above a threshold that adapts to the recent beats and noise,
//     and at least 0.2 s after the last beat
//  then the R peak: the point furthest from the middle in the 0.15 s before the hump's top
//the first 2 s are used to set the starting levels. otherwise it only looks back, by up to 0.3 s,
//so it works live: each beat is known about 0.3 s after its peak
std::vector<size_t> find_beats(const std::vector<float>& signal, size_t rate);

// how well found beats match the doctors' beats
struct BeatMatch {
    size_t matched;   //doctors' beats we found (within the tolerance)
    size_t missed;    //doctors' beats we didn't find
    size_t extra;     //beats we found where the doctors have none
};

//the standard score for beat finders (ANSI/AAMI EC57): a found beat matches a doctor's beat if
//it's within `tolerance` samples of it (54 = 0.15 s at 360 a second). each beat matches at most once
//marks that aren't beats (like '+') are ignored
BeatMatch match_beats(const std::vector<size_t>& found, const std::vector<Label>& labels, size_t tolerance);

}  // namespace nnf
