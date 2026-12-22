#include <algorithm>   //std::min, std::shuffle
#include <cmath>       //std::fabs
#include <cstdint>     //uint16_t, for the checksum
#include <fstream>     //std::ifstream
#include <iterator>    //std::istreambuf_iterator, to read a whole file
#include <random>      //std::mt19937, for shuffle
#include <sstream>     //std::istringstream, to split header lines into words
#include <stdexcept>   //std::runtime_error
#include "nnf/ecg.h"

//ecg recordings from PhysioNet: a header file (.hea) that says how to read the signal file (.dat),
//and a labels file (.atr) with the cardiologists' marks

namespace nnf {

//what the header says about one lead
struct LeadInfo {
    std::string format;   //how the numbers are packed; MIT-BIH uses "212"
    float gain;           //raw units per millivolt, e.g. 200
    int zero;             //the raw value that means 0 mV, e.g. 1024
    int first;            //the first raw value, used to check we read the file right
    int checksum;         //all the raw values added up (kept to 16 bits), also for checking
    std::string name;     //e.g. "MLII"
};

// read one 12-bit number: values above 2047 are negative (12-bit two's complement)
//4095 -> -1, 2048 -> -2048
static int to_signed_12(int value) {
    if (value > 2047)
        return value - 4096;
    return value;
}

// read a recording: the header first, then the signal
EcgRecord load_record(const std::string& path) {
    std::ifstream header(path + ".hea");
    if (!header)
        throw std::runtime_error("load_record: can't open " + path + ".hea");

    //skip comment lines (they start with #) to find the first line:
    //"100 2 360 650000" = name, number of leads, measurements per second, measurements per lead
    std::string line;
    while (std::getline(header, line) && (line.empty() || line[0] == '#')) {}
    std::istringstream first_line(line);
    std::string name;
    size_t lead_count = 0;
    float rate = 0.0f;
    size_t count = 0;
    first_line >> name >> lead_count >> rate >> count;
    if (lead_count == 0 || rate <= 0.0f || count == 0)
        throw std::runtime_error("load_record: " + path + ".hea has a bad first line");

    //one line per lead:
    //"100.dat 212 200 11 1024 995 -22131 0 MLII" = file, format, gain, bits, zero, first value, checksum, block size, name
    std::vector<LeadInfo> info;
    while (info.size() < lead_count && std::getline(header, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream words(line);
        std::string file, gain_word;
        int bits = 0, block_size = 0;
        LeadInfo lead;
        words >> file >> lead.format >> gain_word >> bits >> lead.zero >> lead.first >> lead.checksum >> block_size >> lead.name;
        lead.gain = std::stof(gain_word);  //stof reads the number at the start, e.g. "200" -> 200
        if (lead.format != "212")
            throw std::runtime_error("load_record: only format 212 is supported (MIT-BIH uses it), got " + lead.format);
        info.push_back(lead);
    }
    if (info.size() != lead_count)
        throw std::runtime_error("load_record: " + path + ".hea is missing lead lines");

    //read the whole signal file
    std::ifstream signal(path + ".dat", std::ios::binary);
    if (!signal)
        throw std::runtime_error("load_record: can't open " + path + ".dat");
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(signal)), std::istreambuf_iterator<char>());

    //format 212: every 2 numbers are packed into 3 bytes, 12 bits each
    //  number A = byte 0 + (low 4 bits of byte 1) × 256
    //  number B = byte 2 + (high 4 bits of byte 1) × 256
    //the leads take turns: lead 1, lead 2, lead 1, lead 2, ...
    size_t total = count * lead_count;
    if (bytes.size() < (total + 1) / 2 * 3)
        throw std::runtime_error("load_record: " + path + ".dat is shorter than its header says");

    std::vector<int> raw(total);
    for (size_t pair = 0; pair < (total + 1) / 2; ++pair) {
        int byte0 = bytes[pair * 3];
        int byte1 = bytes[pair * 3 + 1];
        int byte2 = bytes[pair * 3 + 2];
        raw[pair * 2] = to_signed_12(byte0 + (byte1 % 16) * 256);
        if (pair * 2 + 1 < total)
            raw[pair * 2 + 1] = to_signed_12(byte2 + (byte1 / 16) * 256);
    }

    //split the numbers into leads, and turn them into millivolts: (raw - zero) / gain
    //e.g. (995 - 1024) / 200 = -0.145 mV
    EcgRecord record;
    record.rate = static_cast<size_t>(rate);
    for (size_t l = 0; l < lead_count; ++l) {
        record.lead_names.push_back(info[l].name);
        std::vector<float> millivolts(count);
        uint16_t sum = 0;  //adds up the raw values, wrapping around at 65,536 like the header's checksum

        for (size_t i = 0; i < count; ++i) {
            int value = raw[i * lead_count + l];
            millivolts[i] = static_cast<float>(value - info[l].zero) / info[l].gain;
            sum = static_cast<uint16_t>(sum + value);
        }

        //check we decoded the file right: the first value and the checksum must match the header
        if (raw[l] != info[l].first || sum != static_cast<uint16_t>(info[l].checksum))
            throw std::runtime_error("load_record: " + path + ".dat doesn't match its header (first value or checksum)");

        record.leads.push_back(millivolts);
    }

    return record;
}

//PhysioNet's letter for each kind of mark, by number: kind 1 is 'N', kind 5 is 'V', kind 8 is 'A', ...
//(a space means the number isn't used)
static const std::string symbols = " NLRaVFJASEj/Q~ | sT*D\"=pB^t+u?![]en@xf()r";

// read the labels file (.atr): a list of 2-byte numbers
//each number = kind × 1024 + gap
//  kind (top 6 bits) = what the mark is, e.g. 1 = N
//  gap (bottom 10 bits) = how many measurements since the previous mark
std::vector<Label> load_labels(const std::string& path, const std::string& extension) {
    std::string file_name = path + "." + extension;
    std::ifstream file(file_name, std::ios::binary);
    if (!file)
        throw std::runtime_error("load_labels: can't open " + file_name);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    std::vector<Label> labels;
    size_t time = 0;  //the gaps added up = where we are in the recording
    size_t i = 0;
    while (i + 1 < bytes.size()) {
        int word = bytes[i] + bytes[i + 1] * 256;  //the low byte comes first
        int kind = word / 1024;
        int gap = word % 1024;
        i += 2;

        if (word == 0)  //kind 0 and gap 0: the end of the file
            break;

        if (kind == 63) {
            //some text follows (e.g. "(N" = normal rhythm starts), gap is its length
            //it's padded to an even number of bytes
            if (i + gap + gap % 2 > bytes.size())
                throw std::runtime_error("load_labels: " + file_name + " ends in the middle of a text mark");

            //the text belongs to the mark just before it: keep it as that mark's note,
            //stopping at a 0 byte if there is one ("(N" then 0)
            std::string text;
            for (int t = 0; t < gap && bytes[i + t] != 0; ++t) {
                text += static_cast<char>(bytes[i + t]);
            }
            if (!labels.empty())
                labels.back().note = text;

            i += gap + gap % 2;
            continue;
        }

        if (kind == 59) {
            //the gap was too big for 10 bits: the real gap is in the next 4 bytes,
            //as two 2-byte numbers, the high half first
            if (i + 4 > bytes.size())
                throw std::runtime_error("load_labels: " + file_name + " ends in the middle of a long gap");
            size_t high = bytes[i] + bytes[i + 1] * 256;
            size_t low = bytes[i + 2] + bytes[i + 3] * 256;
            time += high * 65536 + low;
            i += 4;
            continue;
        }

        if (kind >= 60)  //60, 61, 62: extra details about the next mark, which we don't need
            continue;

        //a real mark: move forward by the gap and save it
        time += gap;
        char symbol = kind < static_cast<int>(symbols.size()) ? symbols[kind] : ' ';
        labels.push_back({time, symbol});
    }

    return labels;
}

int aami_class(char symbol) {
    std::string n = "NLRej";
    std::string s = "AaJS";
    std::string v = "VE";
    std::string q = "/fQ";
    if (n.find(symbol) != std::string::npos) return 0;
    if (s.find(symbol) != std::string::npos) return 1;
    if (v.find(symbol) != std::string::npos) return 2;
    if (symbol == 'F') return 3;
    if (q.find(symbol) != std::string::npos) return 4;
    return -1;  //not a beat
}

// the timing of every beat, compared with the usual gap
//beats at 0, 800, 1600, 2100, 3200, 4000: gaps 800, 800, 500, 1100, 800, usual gap 4000 / 5 = 800
//so the beat at 2100 gets {500 / 800, 1100 / 800} = {0.625, 1.375}: it came early, then a long pause
std::vector<float> beat_timing(const std::vector<Label>& labels) {
    std::vector<float> timing(labels.size() * 2, 1.0f);  //start everything at 1 (on time)

    //which labels are beats (marks like '+' aren't)
    std::vector<size_t> beats;
    for (size_t b = 0; b < labels.size(); ++b) {
        if (aami_class(labels[b].symbol) >= 0)
            beats.push_back(b);
    }
    if (beats.size() < 2)
        return timing;  //no gaps to measure

    //the usual gap: from the first beat to the last, shared out over the gaps between them
    float first = static_cast<float>(labels[beats.front()].sample);
    float last = static_cast<float>(labels[beats.back()].sample);
    float usual = (last - first) / static_cast<float>(beats.size() - 1);

    for (size_t i = 0; i < beats.size(); ++i) {
        float here = static_cast<float>(labels[beats[i]].sample);
        if (i > 0) {
            float previous = static_cast<float>(labels[beats[i - 1]].sample);
            timing[beats[i] * 2] = (here - previous) / usual;      //gap before
        }
        if (i + 1 < beats.size()) {
            float next = static_cast<float>(labels[beats[i + 1]].sample);
            timing[beats[i] * 2 + 1] = (next - here) / usual;      //gap after
        }
    }

    return timing;
}

// the live version: the usual gap is the average of the last `count` gaps, so only the past is used
std::vector<float> live_timing(const std::vector<Label>& labels, size_t count) {
    std::vector<float> timing(labels.size() * 2, 1.0f);  //start everything at 1 (on time)

    //which labels are beats (marks like '+' aren't)
    std::vector<size_t> beats;
    for (size_t b = 0; b < labels.size(); ++b) {
        if (aami_class(labels[b].symbol) >= 0)
            beats.push_back(b);
    }

    //beat 0 has no gap before it, so no usual gap yet: it stays {1, 1}
    for (size_t i = 1; i < beats.size(); ++i) {
        //the usual gap: the average of the gaps that end at beat i, i - 1, ... (up to count)
        size_t available = i < count ? i : count;
        float total = 0.0f;
        for (size_t k = 0; k < available; ++k) {
            size_t j = i - k;  //the gap from beat j - 1 to beat j
            total += static_cast<float>(labels[beats[j]].sample - labels[beats[j - 1]].sample);
        }
        float usual = total / static_cast<float>(available);

        float here = static_cast<float>(labels[beats[i]].sample);
        float previous = static_cast<float>(labels[beats[i - 1]].sample);
        timing[beats[i] * 2] = (here - previous) / usual;      //gap before
        if (i + 1 < beats.size()) {
            float next = static_cast<float>(labels[beats[i + 1]].sample);
            timing[beats[i] * 2 + 1] = (next - here) / usual;  //gap after
        }
    }
    return timing;
}

// cut out every beat: the label's position says where to copy from
//(recent_gaps is written further down, in the AFib part; it's declared in ecg.h, so it can be used here)
BeatData load_beats(const std::string& path, size_t before, size_t after) {
    EcgRecord record = load_record(path);
    std::vector<Label> labels = load_labels(path);

    //find the MLII lead by its name: it's usually first, but not always (in 114 it's second)
    size_t lead = record.lead_names.size();
    for (size_t l = 0; l < record.lead_names.size(); ++l) {
        if (record.lead_names[l] == "MLII")
            lead = l;
    }
    if (lead == record.lead_names.size())
        throw std::runtime_error("load_beats: " + path + " has no MLII lead");
    const std::vector<float>& signal = record.leads[lead];

    std::vector<float> timing = beat_timing(labels);  //2 numbers per label
    std::vector<float> gaps = recent_gaps(labels, 30);  //30 numbers per label

    size_t width = before + after;
    std::vector<float> numbers;   //every window, one after another
    std::vector<float> rr;        //every beat's 2 timing numbers, in the same order
    std::vector<float> recent;    //every beat's last 30 gaps, in the same order
    std::vector<size_t> classes;  //the class of each window, in the same order

    for (size_t b = 0; b < labels.size(); ++b) {
        int group = aami_class(labels[b].symbol);
        if (group < 0)
            continue;  //not a beat, e.g. '+'

        size_t peak = labels[b].sample;
        if (peak < before || peak + after > signal.size())
            continue;  //too close to the start or end for a full window

        //copy the window: from `before` measurements before the peak, `width` numbers long
        float total = 0.0f;
        for (size_t i = 0; i < width; ++i) {
            float value = signal[peak - before + i];
            numbers.push_back(value);
            total += value;
        }

        //centre it: take away the window's average, so slow drift up and down doesn't matter
        float average = total / static_cast<float>(width);
        for (size_t i = 0; i < width; ++i) {
            numbers[numbers.size() - width + i] -= average;
        }

        rr.push_back(timing[b * 2]);       //gap before
        rr.push_back(timing[b * 2 + 1]);   //gap after
        for (size_t k = 0; k < 30; ++k) {
            recent.push_back(gaps[b * 30 + k]);
        }
        classes.push_back(static_cast<size_t>(group));  //same slot as the window: row i goes with classes[i]
    }

    return BeatData{Tensor::from_vector(numbers, {classes.size(), width}),
                    Tensor::from_vector(rr, {classes.size(), 2}),
                    Tensor::from_vector(recent, {classes.size(), 30}), classes};
}

// cut out the beats of every recording in the list, and stack them into one table
BeatData load_patients(const std::string& folder, const std::vector<std::string>& records,
                       size_t before, size_t after) {
    std::vector<float> numbers;
    std::vector<float> rr;
    std::vector<float> recent;
    std::vector<size_t> classes;
    size_t width = before + after;

    for (size_t r = 0; r < records.size(); ++r) {
        BeatData one = load_beats(folder + "/" + records[r], before, after);

        //add this recording's rows, timings and classes on the end
        const float* rows = one.windows.data();
        for (size_t i = 0; i < one.windows.numel(); ++i) {
            numbers.push_back(rows[i]);
        }
        const float* timings = one.rr.data();
        for (size_t i = 0; i < one.rr.numel(); ++i) {
            rr.push_back(timings[i]);
        }
        const float* gaps = one.recent.data();
        for (size_t i = 0; i < one.recent.numel(); ++i) {
            recent.push_back(gaps[i]);
        }
        for (size_t i = 0; i < one.labels.size(); ++i) {
            classes.push_back(one.labels[i]);
        }
    }

    return BeatData{Tensor::from_vector(numbers, {classes.size(), width}),
                    Tensor::from_vector(rr, {classes.size(), 2}),
                    Tensor::from_vector(recent, {classes.size(), 30}), classes};
}

// beats start, start + 1, ... (the last batch may be shorter)
BeatData batch(const BeatData& data, size_t start, size_t count) {
    size_t width = data.windows.shape()[1];
    size_t end = std::min(start + count, data.labels.size());

    size_t gap_count = data.recent.shape()[1];
    std::vector<float> numbers;
    std::vector<float> rr;
    std::vector<float> recent;
    std::vector<size_t> classes;
    for (size_t row = start; row < end; ++row) {
        for (size_t i = 0; i < width; ++i) {
            numbers.push_back(data.windows.data()[row * width + i]);
        }
        rr.push_back(data.rr.data()[row * 2]);
        rr.push_back(data.rr.data()[row * 2 + 1]);
        for (size_t i = 0; i < gap_count; ++i) {
            recent.push_back(data.recent.data()[row * gap_count + i]);
        }
        classes.push_back(data.labels[row]);
    }

    return BeatData{Tensor::from_vector(numbers, {end - start, width}),
                    Tensor::from_vector(rr, {end - start, 2}),
                    Tensor::from_vector(recent, {end - start, gap_count}), classes};
}

// the same beats in a random order: order {0, 1, 2, 3} might become {2, 0, 3, 1}
BeatData shuffle(const BeatData& data, unsigned seed) {
    size_t count = data.labels.size();
    size_t width = data.windows.shape()[1];

    //the new order: start with 0, 1, 2, ... then mix it up
    std::vector<size_t> order(count);
    for (size_t i = 0; i < count; ++i) {
        order[i] = i;
    }
    std::mt19937 generator(seed);
    std::shuffle(order.begin(), order.end(), generator);

    //copy each beat, its timing, its recent gaps and its class to their new place, together
    size_t gap_count = data.recent.shape()[1];
    std::vector<float> numbers(count * width);
    std::vector<float> rr(count * 2);
    std::vector<float> recent(count * gap_count);
    std::vector<size_t> classes(count);
    const float* old_numbers = data.windows.data();
    const float* old_rr = data.rr.data();
    const float* old_recent = data.recent.data();
    for (size_t i = 0; i < count; ++i) {
        size_t from = order[i];
        for (size_t j = 0; j < width; ++j) {
            numbers[i * width + j] = old_numbers[from * width + j];
        }
        rr[i * 2] = old_rr[from * 2];
        rr[i * 2 + 1] = old_rr[from * 2 + 1];
        for (size_t j = 0; j < gap_count; ++j) {
            recent[i * gap_count + j] = old_recent[from * gap_count + j];
        }
        classes[i] = data.labels[from];
    }

    return BeatData{Tensor::from_vector(numbers, {count, width}),
                    Tensor::from_vector(rr, {count, 2}),
                    Tensor::from_vector(recent, {count, gap_count}), classes};
}

// ---- atrial fibrillation ----

// walk through the beats and the notes together, in time order, remembering the latest rhythm
//notes "(N" at 0, "(AFIB" at 5000, "(N" at 9000: beats from 5000 up to 9000 are AFib
std::vector<size_t> afib_flags(const std::vector<Label>& beats, const std::vector<Label>& notes) {
    std::vector<size_t> flags(beats.size(), 0);
    size_t in_afib = 0;  //the rhythm right now
    size_t n = 0;        //the next note to look at

    for (size_t b = 0; b < beats.size(); ++b) {
        //use every note up to this beat
        while (n < notes.size() && notes[n].sample <= beats[b].sample) {
            if (!notes[n].note.empty())
                in_afib = notes[n].note == "(AFIB" ? 1 : 0;
            n += 1;
        }
        flags[b] = in_afib;
    }
    return flags;
}

// the last `count` gaps up to each beat, ÷ their average
//beats at 0, 800, 1600, 2100 with count 3: the beat at 2100 has gaps 800, 800, 500,
//average 700, so 1.143, 1.143, 0.714
std::vector<float> recent_gaps(const std::vector<Label>& labels, size_t count) {
    std::vector<float> result(labels.size() * count, 1.0f);  //start everything at 1 (an average gap)

    //which labels are beats (marks like '+' aren't)
    std::vector<size_t> beats;
    for (size_t b = 0; b < labels.size(); ++b) {
        if (aami_class(labels[b].symbol) >= 0)
            beats.push_back(b);
    }

    for (size_t i = 1; i < beats.size(); ++i) {
        //gaps that end at beat i, i - 1, ... (as many as there are, up to count)
        size_t available = i < count ? i : count;
        float total = 0.0f;
        for (size_t k = 0; k < available; ++k) {
            size_t j = i - k;  //the gap from beat j - 1 to beat j
            total += static_cast<float>(labels[beats[j]].sample - labels[beats[j - 1]].sample);
        }
        float average = total / static_cast<float>(available);

        //write them oldest first, at the end of this label's row (the front stays 1 if there were fewer)
        float* row = &result[beats[i] * count];
        for (size_t k = 0; k < available; ++k) {
            size_t j = i - k;
            float gap = static_cast<float>(labels[beats[j]].sample - labels[beats[j - 1]].sample);
            row[count - 1 - k] = gap / average;
        }
    }
    return result;
}

RhythmData load_rhythm(const std::string& path, const std::string& beat_extension, size_t every,
                       size_t gap_count) {
    //the beats only (in .atr there are also marks like '+')
    std::vector<Label> all = load_labels(path, beat_extension);
    std::vector<Label> beats;
    for (size_t b = 0; b < all.size(); ++b) {
        if (aami_class(all[b].symbol) >= 0)
            beats.push_back(all[b]);
    }
    std::vector<Label> notes = load_labels(path, "atr");

    std::vector<float> gaps = recent_gaps(beats, gap_count);
    std::vector<size_t> flags = afib_flags(beats, notes);

    //keep every `every`-th beat that has a full set of gaps before it
    std::vector<float> rows;
    std::vector<size_t> answers;
    for (size_t b = gap_count; b < beats.size(); b += every) {
        for (size_t k = 0; k < gap_count; ++k) {
            rows.push_back(gaps[b * gap_count + k]);
        }
        answers.push_back(flags[b]);
    }
    return RhythmData{Tensor::from_vector(rows, {answers.size(), gap_count}), answers};
}

RhythmData load_rhythms(const std::string& folder, const std::vector<std::string>& records,
                        const std::string& beat_extension, size_t every, size_t gap_count) {
    std::vector<float> rows;
    std::vector<size_t> answers;
    for (size_t r = 0; r < records.size(); ++r) {
        RhythmData one = load_rhythm(folder + "/" + records[r], beat_extension, every, gap_count);
        const float* numbers = one.gaps.data();
        for (size_t i = 0; i < one.gaps.numel(); ++i) {
            rows.push_back(numbers[i]);
        }
        for (size_t i = 0; i < one.labels.size(); ++i) {
            answers.push_back(one.labels[i]);
        }
    }
    return RhythmData{Tensor::from_vector(rows, {answers.size(), gap_count}), answers};
}

RhythmData batch(const RhythmData& data, size_t start, size_t count) {
    size_t width = data.gaps.shape()[1];
    size_t end = std::min(start + count, data.labels.size());

    std::vector<float> rows;
    std::vector<size_t> answers;
    for (size_t row = start; row < end; ++row) {
        for (size_t i = 0; i < width; ++i) {
            rows.push_back(data.gaps.data()[row * width + i]);
        }
        answers.push_back(data.labels[row]);
    }
    return RhythmData{Tensor::from_vector(rows, {end - start, width}), answers};
}

RhythmData shuffle(const RhythmData& data, unsigned seed) {
    size_t count = data.labels.size();
    size_t width = data.gaps.shape()[1];

    std::vector<size_t> order(count);
    for (size_t i = 0; i < count; ++i) {
        order[i] = i;
    }
    std::mt19937 generator(seed);
    std::shuffle(order.begin(), order.end(), generator);

    std::vector<float> rows(count * width);
    std::vector<size_t> answers(count);
    const float* old_rows = data.gaps.data();
    for (size_t i = 0; i < count; ++i) {
        size_t from = order[i];
        for (size_t j = 0; j < width; ++j) {
            rows[i * width + j] = old_rows[from * width + j];
        }
        answers[i] = data.labels[from];
    }
    return RhythmData{Tensor::from_vector(rows, {count, width}), answers};
}

// ---- finding the beats ourselves (see ecg.h for the recipe) ----

// a beat's R peak: in the `width` samples up to its hump's top, the point furthest from that
//stretch's average, up or down (some V beats point down)
static size_t r_peak(const std::vector<float>& signal, size_t top, size_t width) {
    float average = 0.0f;
    for (size_t n = top - width; n <= top; ++n) {
        average += signal[n];
    }
    average = average / static_cast<float>(width + 1);
    size_t peak = top - width;
    for (size_t n = top - width; n <= top; ++n) {
        if (std::fabs(signal[n] - average) > std::fabs(signal[peak] - average))
            peak = n;
    }
    return peak;
}

std::vector<size_t> find_beats(const std::vector<float>& signal, size_t rate) {
    std::vector<size_t> found;
    size_t width = rate * 15 / 100;       //0.15 s (54 samples at 360 a second): the smoothing, and the look-back for the peak
    size_t refractory = rate * 2 / 10;    //0.2 s: a heart can't beat again this soon
    size_t t_wave = rate * 36 / 100;      //0.36 s: a smaller hump this soon after a beat may be its T wave
    size_t learning = rate * 2;           //the first 2 s set the starting levels
    if (signal.size() < learning + 2 * width)
        return found;  //too short to say anything

    //steps 1, 2, 3: slope, squared, averaged over the last `width` samples
    //(a running total: add the newest squared slope, take away the one that drops out)
    std::vector<float> squared(signal.size(), 0.0f);
    std::vector<float> energy(signal.size(), 0.0f);
    double total = 0.0;
    for (size_t n = 4; n < signal.size(); ++n) {
        float slope = signal[n] - signal[n - 4];
        squared[n] = slope * slope;
        total += squared[n];
        if (n >= width)
            total -= squared[n - width];
        energy[n] = static_cast<float>(total / static_cast<double>(width));
    }

    //the starting levels, from the first 2 s: beats about half the biggest hump, noise about the average
    float beat_level = 0.0f, noise_level = 0.0f;
    for (size_t n = 0; n < learning; ++n) {
        if (energy[n] > beat_level)
            beat_level = energy[n];
        noise_level += energy[n];
    }
    beat_level = beat_level * 0.5f;
    noise_level = noise_level / static_cast<float>(learning);

    size_t last_top = 0;       //the hump top of the last beat
    float last_height = 0.0f;  //and its height
    bool any = false;          //found a beat yet?
    float usual_gap = 0.0f;    //the average gap between recent beats, in samples (0 = not known yet)
    size_t skipped_top = 0;    //for search-back: the biggest hump skipped since the last beat
    float skipped_height = 0.0f;

    //step 4: go through the hump tops in time order
    for (size_t c = width; c + width < signal.size(); ++c) {
        //search-back: no beat for 1.66 × the usual gap means one was probably missed (a small beat
        //among big ones). the biggest hump skipped since the last beat becomes a beat, if it's at
        //least half the threshold
        if (any && usual_gap > 0.0f && static_cast<float>(c - last_top) > 1.66f * usual_gap && skipped_height > 0.0f) {
            float threshold = noise_level + 0.25f * (beat_level - noise_level);
            if (skipped_height > 0.5f * threshold) {
                found.push_back(r_peak(signal, skipped_top, width));
                beat_level = 0.25f * skipped_height + 0.75f * beat_level;
                usual_gap = 0.125f * static_cast<float>(skipped_top - last_top) + 0.875f * usual_gap;
                last_top = skipped_top;
                last_height = skipped_height;
            }
            skipped_height = 0.0f;  //either way, done with it
        }

        //a top: higher than the `width` samples before it, and at least as high as the `width` after
        //(looking 0.15 s ahead of the top is why a beat is known a little after it happens)
        if (energy[c] <= 0.0f)
            continue;
        bool top = true;
        for (size_t k = 1; k <= width && top; ++k) {
            if (energy[c - k] >= energy[c] || energy[c + k] > energy[c])
                top = false;
        }
        if (!top)
            continue;

        float height = energy[c];
        float threshold = noise_level + 0.25f * (beat_level - noise_level);
        bool too_soon = any && c - last_top < refractory;
        bool maybe_t_wave = any && c - last_top < t_wave && height < 0.5f * last_height;

        if (height > threshold && !too_soon && !maybe_t_wave) {
            found.push_back(r_peak(signal, c, width));
            //the beat level moves 1/8 of the way towards this beat's height, the usual gap too
            beat_level = 0.125f * height + 0.875f * beat_level;
            if (any) {
                float gap = static_cast<float>(c - last_top);
                usual_gap = usual_gap == 0.0f ? gap : 0.125f * gap + 0.875f * usual_gap;
            }
            last_top = c;
            last_height = height;
            any = true;
            skipped_height = 0.0f;
        } else if (!too_soon) {
            //not a beat: the noise level moves 1/8 of the way towards it
            noise_level = 0.125f * height + 0.875f * noise_level;
            //remember the biggest one since the last beat, for search-back (not T waves)
            if (!maybe_t_wave && height > skipped_height) {
                skipped_top = c;
                skipped_height = height;
            }
        }
    }
    return found;
}

// walk through the doctors' beats and ours together, in time order
BeatMatch match_beats(const std::vector<size_t>& found, const std::vector<Label>& labels, size_t tolerance) {
    BeatMatch result{0, 0, 0};
    size_t f = 0;  //the next found beat to look at
    for (size_t b = 0; b < labels.size(); ++b) {
        if (aami_class(labels[b].symbol) < 0)
            continue;  //not a beat
        size_t doctor = labels[b].sample;

        //found beats too early for this doctor's beat (and so for every later one) are extra
        while (f < found.size() && found[f] + tolerance < doctor) {
            result.extra += 1;
            f += 1;
        }
        //the next found beat, if it's close enough
        if (f < found.size() && found[f] <= doctor + tolerance) {
            result.matched += 1;
            f += 1;
        } else {
            result.missed += 1;
        }
    }
    result.extra += found.size() - f;  //found beats after the doctors' last one
    return result;
}

}  // namespace nnf
