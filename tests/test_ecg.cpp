// Tests for reading ECG recordings (MIT-BIH, PhysioNet's WFDB format).
// Run with: cmake --build build && ctest --test-dir build --output-on-failure

#include <cmath>      //std::sin, for made-up signals
#include <cstdio>     //std::remove
#include <fstream>
#include <stdexcept>
#include <string>
#include "test_helpers.h"  //fail, check_number, check_tensor, report
#include "nnf/ecg.h"

//write a tiny recording: 2 leads, 3 measurements each, header plus signal
//the signal, as raw numbers:
//  lead 1:  995, 1024, 1224    -> (raw - 1024) / 200 = -0.145, 0, 1 mV
//  lead 2: 1011,   -1,  824    ->                     -0.065, -5.125, -1 mV
//checksums (each lead's raw numbers added up): 995 + 1024 + 1224 = 3243, 1011 - 1 + 824 = 1834
//the lead names can be changed, to test finding the MLII lead by name
static void write_tiny_record(const std::string& format, int checksum1, size_t count,
                              const std::string& name1 = "MLII", const std::string& name2 = "V5") {
    std::ofstream header("tiny-ecg.hea");
    header << "# a comment line, skipped\n";
    header << "tiny-ecg 2 360 " << count << "\n";
    header << "tiny-ecg.dat " << format << " 200 11 1024 995 " << checksum1 << " 0 " << name1 << "\n";
    header << "tiny-ecg.dat " << format << " 200 11 1024 1011 1834 0 " << name2 << "\n";

    //format 212: each pair (A, B) is 3 bytes: A's low 8 bits, then B's top 4 bits and A's top 4 bits, then B's low 8 bits
    //  (995, 1011)  = (0x3E3, 0x3F3) -> E3 33 F3
    //  (1024, -1)   = (0x400, 0xFFF) -> 00 F4 FF   (-1 is stored as 4095 = 0xFFF)
    //  (1224, 824)  = (0x4C8, 0x338) -> C8 34 38
    std::ofstream signal("tiny-ecg.dat", std::ios::binary);
    unsigned char bytes[] = {0xE3, 0x33, 0xF3,
                             0x00, 0xF4, 0xFF,
                             0xC8, 0x34, 0x38};
    for (unsigned char b : bytes) {
        signal.put(static_cast<char>(b));
    }
}

static void test_load_record() {
    write_tiny_record("212", 3243, 3);
    nnf::EcgRecord record = nnf::load_record("tiny-ecg");

    check_number("ecg rate", record.rate, 360.0f);
    check_number("ecg lead count", record.leads.size(), 2.0f);
    if (record.lead_names.size() != 2 || record.lead_names[0] != "MLII" || record.lead_names[1] != "V5")
        fail("ecg lead names should be MLII and V5");

    //lead 1: 995, 1024, 1224 -> -0.145, 0, 1 mV
    check_number("ecg lead 1 count", record.leads[0].size(), 3.0f);
    check_number("ecg lead 1 first", record.leads[0][0], -0.145f, 1e-6f);
    check_number("ecg lead 1 second", record.leads[0][1], 0.0f, 1e-6f);
    check_number("ecg lead 1 third", record.leads[0][2], 1.0f, 1e-6f);

    //lead 2: 1011, -1, 824 -> -0.065, -5.125, -1 mV (the -1 checks negative 12-bit numbers)
    check_number("ecg lead 2 first", record.leads[1][0], -0.065f, 1e-6f);
    check_number("ecg lead 2 negative", record.leads[1][1], -5.125f, 1e-6f);
    check_number("ecg lead 2 third", record.leads[1][2], -1.0f, 1e-6f);
}

static void test_bad_records() {
    //a recording that doesn't exist
    try {
        nnf::load_record("no-such-record");
        fail("load_record with a missing file should throw");
    } catch (const std::runtime_error&) {}

    //a format we don't read
    write_tiny_record("16", 3243, 3);
    try {
        nnf::load_record("tiny-ecg");
        fail("load_record with format 16 should throw");
    } catch (const std::runtime_error&) {}

    //a wrong checksum: the numbers don't match the header, so something was read wrong
    write_tiny_record("212", 1234, 3);
    try {
        nnf::load_record("tiny-ecg");
        fail("load_record with a wrong checksum should throw");
    } catch (const std::runtime_error&) {}

    //the header says 4 measurements, but the file only has 3
    write_tiny_record("212", 3243, 4);
    try {
        nnf::load_record("tiny-ecg");
        fail("load_record with a short signal file should throw");
    } catch (const std::runtime_error&) {}
}

//write a tiny labels file, worked out by hand. each mark is kind × 1024 + gap, low byte first
static void write_tiny_labels(bool cut_short) {
    std::ofstream file("tiny-ecg.atr", std::ios::binary);
    unsigned char bytes[] = {
        0x12, 0x70,              // 28 × 1024 + 18  = 0x7012: '+' (rhythm change) at 18
        0x03, 0xFC,              // 63 × 1024 + 3   = 0xFC03: 3 bytes of text follow...
        0x28, 0x4E, 0x00, 0x00,  //   "(N" and a 0, plus 1 byte of padding (to make it even)
        0x3B, 0x04,              //  1 × 1024 + 59  = 0x043B: 'N' at 18 + 59 = 77
        0x25, 0x15,              //  5 × 1024 + 293 = 0x1525: 'V' at 77 + 293 = 370
        0x00, 0xEC,              // 59 × 1024 + 0   = 0xEC00: a long gap, in the next 4 bytes:
        0x01, 0x00, 0xA0, 0x86,  //   high half 0x0001, low half 0x86A0 -> 65536 + 34464 = 100000
        0x1E, 0x04,              //  1 × 1024 + 30  = 0x041E: 'N' at 370 + 100000 + 30 = 100400
        0x01, 0xF0,              // 60 × 1024 + 1   = 0xF001: an extra detail, skipped, no time passes
        0xEB, 0x20,              //  8 × 1024 + 235 = 0x20EB: 'A' at 100400 + 235 = 100635
        0x00, 0x00               // the end
    };
    size_t count = cut_short ? 6 : sizeof(bytes);  //cut short = stop in the middle of the text
    for (size_t i = 0; i < count; ++i) {
        file.put(static_cast<char>(bytes[i]));
    }
}

static void test_load_labels() {
    write_tiny_labels(false);
    std::vector<nnf::Label> labels = nnf::load_labels("tiny-ecg");

    //the text, the long gap marker, the extra detail and the end aren't marks, so 5 are left
    check_number("labels count", labels.size(), 5.0f);
    if (labels.size() != 5)
        return;
    size_t samples[] = {18, 77, 370, 100400, 100635};
    char symbols[] = {'+', 'N', 'V', 'N', 'A'};
    for (size_t i = 0; i < 5; ++i) {
        check_number("label " + std::to_string(i) + " sample", labels[i].sample, static_cast<float>(samples[i]));
        if (labels[i].symbol != symbols[i])
            fail("label " + std::to_string(i) + " should be " + symbols[i] + ", got " + labels[i].symbol);
    }
}

static void test_bad_labels() {
    try {
        nnf::load_labels("no-such-record");
        fail("load_labels with a missing file should throw");
    } catch (const std::runtime_error&) {}

    //the file stops in the middle of the "(N" text
    write_tiny_labels(true);
    try {
        nnf::load_labels("tiny-ecg");
        fail("load_labels with a cut-short file should throw");
    } catch (const std::runtime_error&) {}
}

static void test_aami_class() {
    std::string letters = "NLRej" "AaJS" "VE" "F" "/fQ" "+~\"|x![]";
    int groups[] = {0, 0, 0, 0, 0,  1, 1, 1, 1,  2, 2,  3,  4, 4, 4,  -1, -1, -1, -1, -1, -1, -1, -1};
    for (size_t i = 0; i < letters.size(); ++i) {
        if (nnf::aami_class(letters[i]) != groups[i])
            fail(std::string("aami_class of ") + letters[i] + " should be " + std::to_string(groups[i]));
    }
}

//labels for the 3-measurement tiny record: '+' at 0, 'V' at 1, 'N' at 2
static void write_tiny_beat_labels() {
    std::ofstream file("tiny-ecg.atr", std::ios::binary);
    unsigned char bytes[] = {
        0x00, 0x70,  // 28 × 1024 + 0 = 0x7000: '+' at 0 (not a beat, skipped)
        0x01, 0x14,  //  5 × 1024 + 1 = 0x1401: 'V' at 1
        0x01, 0x04,  //  1 × 1024 + 1 = 0x0401: 'N' at 2 (too close to the end, skipped)
        0x00, 0x00   // the end
    };
    for (unsigned char b : bytes) {
        file.put(static_cast<char>(b));
    }
}

static void test_load_beats() {
    //window: 1 measurement before the peak and 2 from the peak on, so the V at 1 takes measurements 0, 1, 2
    write_tiny_record("212", 3243, 3);
    write_tiny_beat_labels();
    nnf::BeatData beats = nnf::load_beats("tiny-ecg", 1, 2);

    check_number("beats count", beats.labels.size(), 1.0f);
    if (beats.labels.size() != 1)
        return;
    check_number("beats class is V", beats.labels[0], 2.0f);

    //MLII: -0.145, 0, 1 mV. average = 0.855 / 3 = 0.285, so centred: -0.43, -0.285, 0.715
    check_tensor("beats window", beats.windows, {1, 3}, {-0.43f, -0.285f, 0.715f});

    //timing: the beats are the V at 1 and the N at 2 (the '+' isn't a beat), so the usual gap is 1.
    //the V has no beat before it (1, as if on time) and the N 1 after it: 1 / 1 = 1
    check_tensor("beats timing", beats.rr, {1, 2}, {1, 1});

    //recent gaps: the V is the first beat, so it has no gaps yet: 30 ones
    check_number("beats recent gaps: 30 per beat", beats.recent.shape()[1], 30.0f);
    check_number("beats recent gaps: first beat all 1", nnf::batch(beats, 0, 1).recent.sum(), 30.0f);

    //the same, but MLII is the second lead (like record 114): -0.065, -5.125, -1 mV
    //average = -6.19 / 3 = -2.063333, so centred: 1.998333, -3.061667, 1.063333
    write_tiny_record("212", 3243, 3, "V5", "MLII");
    beats = nnf::load_beats("tiny-ecg", 1, 2);
    check_tensor("beats window from the second lead", beats.windows, {1, 3}, {1.998333f, -3.061667f, 1.063333f});

    //no MLII lead at all
    write_tiny_record("212", 3243, 3, "V1", "V5");
    try {
        nnf::load_beats("tiny-ecg", 1, 2);
        fail("load_beats without an MLII lead should throw");
    } catch (const std::runtime_error&) {}
}

static void test_load_patients() {
    //the tiny record twice, from the folder "." (here), with the same small window as test_load_beats:
    //its 1 beat (the V) each time, stacked into 2 rows
    write_tiny_record("212", 3243, 3);
    write_tiny_beat_labels();
    nnf::BeatData both = nnf::load_patients(".", {"tiny-ecg", "tiny-ecg"}, 1, 2);
    check_number("load_patients count", both.labels.size(), 2.0f);
    if (both.labels.size() == 2) {
        check_number("load_patients first class", both.labels[0], 2.0f);
        check_number("load_patients second class", both.labels[1], 2.0f);
    }
    check_tensor("load_patients rows", both.windows, {2, 3}, {-0.43f, -0.285f, 0.715f,
                                                              -0.43f, -0.285f, 0.715f});
    check_tensor("load_patients timing", both.rr, {2, 2}, {1, 1, 1, 1});

    //no recordings at all: an empty table
    nnf::BeatData empty = nnf::load_patients(".", {});
    check_number("load_patients with no recordings", empty.labels.size(), 0.0f);
}

static void test_beat_timing() {
    //beats at 0, 800, 1600, 2100, 3200, 4000, with a '+' mark at 1000 that isn't a beat
    //gaps: 800, 800, 500, 1100, 800. usual gap: 4000 / 5 = 800
    std::vector<nnf::Label> labels = {{0, 'N'}, {800, 'N'}, {1000, '+'}, {1600, 'N'},
                                      {2100, 'A'}, {3200, 'N'}, {4000, 'N'}};
    std::vector<float> timing = nnf::beat_timing(labels);
    check_number("timing has 2 numbers per label", timing.size(), 14.0f);

    //{gap before, gap after} ÷ 800 for each label
    float expected[] = {1, 1,          //first beat: nothing before (1), 800 after
                        1, 1,          //800 and 800
                        1, 1,          //the '+': not a beat, left at 1
                        1, 0.625f,     //800 before, 500 after
                        0.625f, 1.375f,//the early A beat: 500 before, 1100 after
                        1.375f, 1,     //1100 and 800
                        1, 1};         //800 before, nothing after (1)
    for (size_t i = 0; i < 14; ++i) {
        check_number("timing " + std::to_string(i), timing[i], expected[i]);
    }

    //fewer than 2 beats: no gaps to measure, so everything stays 1
    std::vector<float> one = nnf::beat_timing({{5, '+'}, {360, 'N'}});
    check_number("timing with one beat", one[2] + one[3], 2.0f);
}

static void test_live_timing() {
    //the same beats as test_beat_timing: 0, 800, 1600, 2100 (A), 3200, 4000, and a '+' at 1000
    //gaps: 800, 800, 500, 1100, 800. the usual gap is now the average of the last 3 gaps:
    //  beat at 800:   only 1 gap so far (800)        -> usual 800
    //  beat at 1600:  800, 800                        -> usual 800
    //  beat at 2100:  800, 800, 500                   -> usual 700
    //  beat at 3200:  800, 500, 1100                  -> usual 800
    //  beat at 4000:  500, 1100, 800                  -> usual 800
    std::vector<nnf::Label> labels = {{0, 'N'}, {800, 'N'}, {1000, '+'}, {1600, 'N'},
                                      {2100, 'A'}, {3200, 'N'}, {4000, 'N'}};
    std::vector<float> timing = nnf::live_timing(labels, 3);
    check_number("live timing has 2 numbers per label", timing.size(), 14.0f);

    float expected[] = {1, 1,                     //first beat: no gaps yet
                        1, 1,                     //800 ÷ 800, 800 ÷ 800
                        1, 1,                     //the '+': not a beat
                        1, 0.625f,                //800 ÷ 800, 500 ÷ 800
                        500.0f / 700, 1100.0f / 700,  //the A beat: its own short gap pulls the usual down to 700
                        1.375f, 1,                //1100 ÷ 800, 800 ÷ 800
                        1, 1};                    //800 ÷ 800, nothing after
    for (size_t i = 0; i < 14; ++i) {
        check_number("live timing " + std::to_string(i), timing[i], expected[i]);
    }

    //the future doesn't change the past: adding a very late beat at the end leaves every
    //earlier beat's numbers alone, except the last one's gap after
    labels.push_back({9000, 'N'});
    std::vector<float> longer = nnf::live_timing(labels, 3);
    for (size_t i = 0; i < 13; ++i) {
        check_number("live timing ignores the future " + std::to_string(i), longer[i], expected[i]);
    }
    check_number("the last beat now has a gap after", longer[13], 5000.0f / 800);
}

//a sharp spike, like an R peak: up 0.1 per sample for 10 samples, then back down
//(height -1 makes it point down, like some V beats)
static void add_spike(std::vector<float>& signal, size_t at, float height) {
    for (size_t k = 0; k <= 10; ++k) {
        float value = height * (1.0f - static_cast<float>(k) / 10.0f);
        signal[at - k] += value;
        if (k > 0)
            signal[at + k] += value;
    }
}

//a slow rounded bump, like a T wave: half a sine wave, `length` samples long
static void add_bump(std::vector<float>& signal, size_t start, size_t length, float height) {
    for (size_t k = 0; k < length; ++k) {
        signal[start + k] += height * std::sin(3.14159265f * static_cast<float>(k) / static_cast<float>(length));
    }
}

static void test_find_beats() {
    //10 seconds at 360 a second, a spike every 300 samples: 200, 500, ..., 3500 (12 beats)
    std::vector<size_t> spikes;
    for (size_t at = 200; at <= 3500; at += 300) {
        spikes.push_back(at);
    }

    //1. clean spikes: found, each exactly at its top
    std::vector<float> clean(3600, 0.0f);
    for (size_t i = 0; i < spikes.size(); ++i) {
        add_spike(clean, spikes[i], 1.0f);
    }
    std::vector<size_t> found = nnf::find_beats(clean, 360);
    check_number("finds every spike", found.size(), 12.0f);
    for (size_t i = 0; i < found.size() && i < spikes.size(); ++i) {
        check_number("spike " + std::to_string(i) + " found at its top", found[i], spikes[i]);
    }

    //2. the same with breathing drift, T waves 0.3 s after each spike (0.3 mV, slow), and one
    //spike pointing down: still the same 12 beats, at the same places
    std::vector<float> messy(3600, 0.0f);
    for (size_t n = 0; n < messy.size(); ++n) {
        messy[n] = 0.5f * std::sin(2.0f * 3.14159265f * static_cast<float>(n) / 720.0f);  //a 2 s wave
    }
    for (size_t i = 0; i < spikes.size(); ++i) {
        add_spike(messy, spikes[i], i == 5 ? -1.0f : 1.0f);
        add_bump(messy, spikes[i] + 70, 80, 0.3f);
    }
    found = nnf::find_beats(messy, 360);
    check_number("drift and T waves: still 12 beats", found.size(), 12.0f);
    for (size_t i = 0; i < found.size() && i < spikes.size(); ++i) {
        check_number("messy spike " + std::to_string(i) + " found at its top", found[i], spikes[i]);
    }

    //3. a second spike 0.1 s (36 samples) after one: a heart can't beat that fast, so one beat
    std::vector<float> doubled = clean;
    add_spike(doubled, 1136, 1.0f);
    check_number("two spikes 0.1 s apart count once", nnf::find_beats(doubled, 360).size(), 12.0f);

    //4. one small beat (0.45 high) among big ones: its hump is only about 1/5 of the others, under
    //the threshold, so it's skipped at first. then no beat comes for much longer than usual, and
    //search-back goes back for it
    std::vector<float> small_one(3600, 0.0f);
    for (size_t i = 0; i < spikes.size(); ++i) {
        add_spike(small_one, spikes[i], i == 7 ? 0.45f : 1.0f);
    }
    found = nnf::find_beats(small_one, 360);
    check_number("a small beat: still 12 beats", found.size(), 12.0f);
    check_number("the small beat found at its top", found.size() == 12 ? found[7] : 0, spikes[7]);

    //5. a flat line: no beats. and too short to look at: no beats
    check_number("flat line: no beats", nnf::find_beats(std::vector<float>(3600, 0.0f), 360).size(), 0.0f);
    check_number("too short: no beats", nnf::find_beats(std::vector<float>(100, 0.0f), 360).size(), 0.0f);
}

static void test_match_beats() {
    //doctors' beats at 102, 500, 940 (and a '+' at 600, not a beat); ours at 100, 400, 950
    //tolerance 54: 100 matches 102, 950 matches 940; 400 is 100 away from 500, so it's extra,
    //and 500 is missed
    std::vector<nnf::Label> labels = {{102, 'N'}, {500, 'N'}, {600, '+'}, {940, 'V'}};
    nnf::BeatMatch m = nnf::match_beats({100, 400, 950}, labels, 54);
    check_number("matched", m.matched, 2.0f);
    check_number("missed", m.missed, 1.0f);
    check_number("extra", m.extra, 1.0f);

    //each beat matches only once: two of ours near one doctor's beat -> 1 matched, 1 extra
    nnf::BeatMatch twice = nnf::match_beats({95, 110}, {{102, 'N'}}, 54);
    check_number("two near one: matched", twice.matched, 1.0f);
    check_number("two near one: extra", twice.extra, 1.0f);

    //nothing found: everything missed
    nnf::BeatMatch none = nnf::match_beats({}, labels, 54);
    check_number("nothing found: missed", none.missed, 3.0f);
}

static void test_beat_batch_and_shuffle() {
    //3 beats, 2 numbers each: row i is {i, i + 0.5}, timing {i × 10, i × 10 + 1},
    //recent gaps {i × 100} (just 1 per beat here), with class i
    nnf::BeatData data{Tensor::from_vector({0, 0.5f, 1, 1.5f, 2, 2.5f}, {3, 2}),
                       Tensor::from_vector({0, 1, 10, 11, 20, 21}, {3, 2}),
                       Tensor::from_vector({0, 100, 200}, {3, 1}), {0, 1, 2}};

    nnf::BeatData middle = nnf::batch(data, 1, 1);
    check_tensor("beat batch", middle.windows, {1, 2}, {1, 1.5f});
    check_tensor("beat batch timing", middle.rr, {1, 2}, {10, 11});
    check_tensor("beat batch recent gaps", middle.recent, {1, 1}, {100});
    check_number("beat batch class", middle.labels[0], 1.0f);

    nnf::BeatData last = nnf::batch(data, 2, 64);  //asking past the end gives what's left
    check_number("beat batch at the end", last.labels.size(), 1.0f);

    //shuffled: every beat still has its own class, so row i is still {class, class + 0.5}
    nnf::BeatData mixed = nnf::shuffle(data, 7);
    check_number("shuffle keeps the count", mixed.labels.size(), 3.0f);
    float class_total = 0.0f;
    for (size_t i = 0; i < 3; ++i) {
        float c = static_cast<float>(mixed.labels[i]);
        check_number("shuffle keeps beat and class together", mixed.windows.data()[i * 2], c);
        check_number("shuffle keeps the whole row", mixed.windows.data()[i * 2 + 1], c + 0.5f);
        check_number("shuffle keeps the timing with its beat", mixed.rr.data()[i * 2], c * 10);
        check_number("shuffle keeps both timing numbers", mixed.rr.data()[i * 2 + 1], c * 10 + 1);
        check_number("shuffle keeps the recent gaps with their beat", mixed.recent.data()[i], c * 100);
        class_total += c;
    }
    check_number("shuffle keeps every beat", class_total, 3.0f);
}

static void test_label_notes() {
    //the tiny labels file: '+' at 18 is followed by the text "(N", which becomes its note
    write_tiny_labels(false);
    std::vector<nnf::Label> labels = nnf::load_labels("tiny-ecg");
    if (labels.size() != 5) {
        fail("label notes: expected 5 labels");
        return;
    }
    if (labels[0].note != "(N")
        fail("the '+' should have the note (N, got '" + labels[0].note + "'");
    for (size_t i = 1; i < 5; ++i) {
        if (!labels[i].note.empty())
            fail("label " + std::to_string(i) + " should have no note");
    }

    //another extension: there's no tiny-ecg.qrs
    try {
        nnf::load_labels("tiny-ecg", "qrs");
        fail("load_labels with a missing .qrs file should throw");
    } catch (const std::runtime_error&) {}
}

static void test_afib_flags() {
    //beats at 100, 200, 300, 400, 500. normal rhythm from 0, AFib from 250, normal again from 450
    std::vector<nnf::Label> beats = {{100, 'N'}, {200, 'N'}, {300, 'N'}, {400, 'N'}, {500, 'N'}};
    std::vector<nnf::Label> notes = {{0, '+', "(N"}, {250, '+', "(AFIB"}, {450, '+', "(N"}};
    std::vector<size_t> flags = nnf::afib_flags(beats, notes);
    size_t expected[] = {0, 0, 1, 1, 0};
    for (size_t i = 0; i < 5; ++i) {
        check_number("afib flag " + std::to_string(i), flags[i], static_cast<float>(expected[i]));
    }

    //a note at the same moment as a beat counts for that beat; marks without notes change nothing
    std::vector<nnf::Label> notes2 = {{200, '+', "(AFIB"}, {300, '~'}};
    std::vector<size_t> flags2 = nnf::afib_flags(beats, notes2);
    check_number("afib note on a beat", flags2[1], 1.0f);
    check_number("a mark without a note changes nothing", flags2[2], 1.0f);
}

static void test_recent_gaps() {
    //beats at 0, 800, 1600, 2100, and a '+' at 1000 that isn't a beat. last 3 gaps, ÷ their average
    std::vector<nnf::Label> labels = {{0, 'N'}, {800, 'N'}, {1000, '+'}, {1600, 'N'}, {2100, 'A'}};
    std::vector<float> gaps = nnf::recent_gaps(labels, 3);
    check_number("recent gaps: 3 per label", gaps.size(), 15.0f);

    //the beat at 2100: gaps 800, 800, 500, average 700
    check_number("recent gap 1", gaps[4 * 3], 800.0f / 700.0f);
    check_number("recent gap 2", gaps[4 * 3 + 1], 800.0f / 700.0f);
    check_number("recent gap 3", gaps[4 * 3 + 2], 500.0f / 700.0f);

    //the first beat has no gaps, and the '+' isn't a beat: all 1s
    check_number("first beat: no gaps", gaps[0] + gaps[1] + gaps[2], 3.0f);
    check_number("the + mark: all 1s", gaps[6] + gaps[7] + gaps[8], 3.0f);

    //fewer gaps than asked for: beats at 0, 400, 1200 -> gaps 400, 800, average 600,
    //written at the end of the row, with the missing one at the front left at 1
    std::vector<float> short_gaps = nnf::recent_gaps({{0, 'N'}, {400, 'N'}, {1200, 'N'}}, 3);
    check_number("missing gap at the front", short_gaps[6], 1.0f);
    check_number("older gap", short_gaps[7], 400.0f / 600.0f);
    check_number("newest gap", short_gaps[8], 800.0f / 600.0f);
}

static void test_load_rhythm() {
    //the tiny labels file as both beats and notes: beats N 77, V 370, N 100400, A 100635,
    //and the note "(N" at 18, so nothing is AFib. with 2 gaps per row, rows start at the 3rd beat
    write_tiny_labels(false);
    nnf::RhythmData rhythm = nnf::load_rhythm("tiny-ecg", "atr", 1, 2);
    check_number("rhythm rows", rhythm.labels.size(), 2.0f);
    if (rhythm.labels.size() != 2)
        return;
    check_number("rhythm not AFib", rhythm.labels[0] + rhythm.labels[1], 0.0f);

    //the beat at 100400: gaps 293 and 100030, average 50161.5
    check_tensor("rhythm gaps", nnf::batch(rhythm, 0, 1).gaps, {1, 2},
                 {293.0f / 50161.5f, 100030.0f / 50161.5f});

    //shuffling keeps every row with its answer
    nnf::RhythmData mixed = nnf::shuffle(rhythm, 3);
    check_number("rhythm shuffle keeps the count", mixed.labels.size(), 2.0f);
}

int main() {
    test_load_record();
    test_bad_records();
    test_load_labels();
    test_bad_labels();
    test_aami_class();
    test_load_beats();
    test_load_patients();
    test_beat_timing();
    test_live_timing();
    test_find_beats();
    test_match_beats();
    test_beat_batch_and_shuffle();
    test_label_notes();
    test_afib_flags();
    test_recent_gaps();
    test_load_rhythm();

    //tidy up the tiny files
    std::remove("tiny-ecg.hea");
    std::remove("tiny-ecg.dat");
    std::remove("tiny-ecg.atr");
    return report();
}
