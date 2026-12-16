// A heart monitor: plays one MIT-BIH recording at its true speed (360 measurements a second) and
// labels each heartbeat as it comes in, using the networks trained by train_ecg and train_afib.
// It prints the beats that aren't normal, and when AFib starts and ends, next to what the
// cardiologists said, then a summary: how often it agreed, and how long each beat took.
//   ./build/monitor_ecg 219          plays record 219 at real speed (30 minutes; Ctrl-C to stop)
//   ./build/monitor_ecg 219 fast     the same without waiting, to see the whole summary at once
// Train first: ./build/train_afib, then ./build/train_ecg (they save the weights in data/)

#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "nnf/tensor.h"
#include "nnf/losses.h"
#include "nnf/ecg.h"
#include "nnf/save.h"
#include "afib_net.h"
#include "ecg_net.h"

static const char* names = "NSVFQ";

//sample 22,000 at 360 a second -> "01:01.1"
static std::string clock_time(size_t sample, size_t rate) {
    float seconds = static_cast<float>(sample) / static_cast<float>(rate);
    int minutes = static_cast<int>(seconds / 60.0f);
    std::ostringstream text;
    text << std::setfill('0') << std::setw(2) << minutes << ":" << std::fixed << std::setprecision(1)
         << std::setw(4) << seconds - 60.0f * static_cast<float>(minutes);
    return text.str();
}

//one line per class that has beats: how many we caught, and how often we were right when we called it
static void summary(const std::vector<std::vector<size_t>>& table) {
    std::cout << std::fixed << std::setprecision(1);
    for (size_t c = 0; c < 5; ++c) {
        size_t row_total = 0, column_total = 0;
        for (size_t i = 0; i < 5; ++i) {
            row_total += table[c][i];
            column_total += table[i][c];
        }
        if (row_total == 0)
            continue;  //no beats of this class in this recording
        float caught = 100.0f * static_cast<float>(table[c][c]) / static_cast<float>(row_total);
        float right = column_total > 0 ? 100.0f * static_cast<float>(table[c][c]) / static_cast<float>(column_total) : 0.0f;
        std::cout << "    " << names[c] << ": " << row_total << " beats, caught " << caught << "%, right when called "
                  << right << "%\n";
    }
    std::cout << std::defaultfloat << std::setprecision(6);
}

int main(int argc, char** argv) {
    std::string record = argc > 1 ? argv[1] : "219";
    bool fast = argc > 2 && std::string(argv[2]) == "fast";
    std::string path = "data/mitdb/" + record;

    try {
        nnf::EcgRecord heart = nnf::load_record(path);
        std::vector<nnf::Label> labels = nnf::load_labels(path);

        //the MLII lead, like load_beats
        size_t lead = heart.lead_names.size();
        for (size_t l = 0; l < heart.lead_names.size(); ++l) {
            if (heart.lead_names[l] == "MLII")
                lead = l;
        }
        if (lead == heart.lead_names.size())
            throw std::runtime_error(path + " has no MLII lead");
        const std::vector<float>& signal = heart.leads[lead];

        //the trained networks: run 1 of train_ecg, and the AFib detector
        EcgCNN net(1);
        nnf::load_parameters(net.parameters(), "data/ecg_weights_1.txt");
        AfibNet afib(1);
        nnf::load_parameters(afib.parameters(), "data/afib_weights.txt");

        //the timing numbers. live_timing and recent_gaps only use the past (and the one next beat),
        //so working them out at the start gives the same numbers as working them out as we go
        std::vector<float> timing = nnf::live_timing(labels, 30);
        std::vector<float> gaps = nnf::recent_gaps(labels, 30);
        //the whole-recording timing the network was trained with: it uses the future, so the monitor
        //doesn't use it. we only score it too, to see what the live version costs
        std::vector<float> whole = nnf::beat_timing(labels);

        //what the cardiologists said, only for comparing at the end: never shown to the networks
        std::vector<size_t> doctor_afib = nnf::afib_flags(labels, labels);

        //which labels are beats: we use where they are, not their letters
        std::vector<size_t> beats;
        for (size_t b = 0; b < labels.size(); ++b) {
            if (nnf::aami_class(labels[b].symbol) >= 0)
                beats.push_back(b);
        }

        std::cout << "playing record " << record << (fast ? " (fast)" : " at real speed") << ": "
                  << signal.size() / heart.rate / 60 << " minutes, " << beats.size() << " beats\n";
        std::cout << "showing the beats that aren't normal, and AFib alarms, next to what the doctors said\n\n";

        std::vector<std::vector<size_t>> live_table(5, std::vector<size_t>(5, 0));
        std::vector<std::vector<size_t>> whole_table(5, std::vector<size_t>(5, 0));
        std::vector<std::vector<size_t>> afib_table(2, std::vector<size_t>(2, 0));  //[doctor][alarm]
        double total_ms = 0.0, slowest_ms = 0.0;
        size_t labelled = 0;

        //the AFib alarm only switches when the detector says the other thing 10 beats in a row, so
        //one odd beat doesn't make it flicker on and off
        size_t alarm = 0, disagree_run = 0, doctor_said = 0;

        size_t chunk = heart.rate / 10;  //36 measurements = 0.1 s arrive at a time
        size_t now = 0;                  //how many measurements have arrived so far
        size_t next = 0;                 //the next beat to label (an index into beats)

        while (next < beats.size()) {
            now += chunk;
            if (!fast)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));

            //label every beat we can now see enough of
            while (next < beats.size()) {
                size_t b = beats[next];
                size_t peak = labels[b].sample;
                if (peak < before || peak + after > signal.size()) {
                    next += 1;  //too close to the start or end for a full window, like load_beats
                    continue;
                }
                //we need the window up to 0.5 s after the peak, and the next beat for the gap after
                bool have_window = peak + after <= now;
                bool have_next = next + 1 == beats.size() || labels[beats[next + 1]].sample <= now;
                if (!have_window || !have_next)
                    break;  //not yet: wait for more measurements

                //the window, centred, like load_beats
                std::vector<float> numbers(window);
                float total = 0.0f;
                for (size_t i = 0; i < window; ++i) {
                    numbers[i] = signal[peak - before + i];
                    total += numbers[i];
                }
                for (size_t i = 0; i < window; ++i) {
                    numbers[i] -= total / static_cast<float>(window);
                }
                nnf::Tensor x = nnf::Tensor::from_vector(numbers, {1, window});
                nnf::Tensor rr = nnf::Tensor::from_vector({timing[b * 2], timing[b * 2 + 1]}, {1, 2});
                std::vector<float> last_gaps(gaps.begin() + static_cast<long>(b * 30), gaps.begin() + static_cast<long>(b * 30 + 30));
                nnf::Tensor recent = nnf::Tensor::from_vector(last_gaps, {1, 30});

                //both networks, timed
                std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
                size_t guess = nnf::argmax(net.forward(x, rr))[0];
                size_t says_afib = nnf::argmax(afib.forward(recent))[0];
                std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
                total_ms += took.count();
                if (took.count() > slowest_ms)
                    slowest_ms = took.count();

                //the doctors' rhythm changes, as they pass
                if (doctor_afib[b] != doctor_said) {
                    doctor_said = doctor_afib[b];
                    std::cout << "[" << clock_time(peak, heart.rate) << "]    (doctors: AFib "
                              << (doctor_said == 1 ? "starts" : "ends") << " here)\n";
                }

                //the AFib alarm
                if (says_afib != alarm) {
                    disagree_run += 1;
                    if (disagree_run == 10) {
                        alarm = says_afib;
                        disagree_run = 0;
                        std::cout << "[" << clock_time(peak, heart.rate) << "]  AFIB " << (alarm == 1 ? "STARTED" : "ENDED") << "\n";
                    }
                } else {
                    disagree_run = 0;
                }

                //the beat: only the ones that aren't normal are shown
                size_t truth = static_cast<size_t>(nnf::aami_class(labels[b].symbol));
                if (guess != 0) {
                    std::cout << "[" << clock_time(peak, heart.rate) << "]  " << names[guess] << " beat"
                              << "                (doctors: " << names[truth] << ")\n";
                }
                std::cout.flush();

                live_table[truth][guess] += 1;
                whole_table[truth][nnf::argmax(net.forward(x, nnf::Tensor::from_vector({whole[b * 2], whole[b * 2 + 1]}, {1, 2})))[0]] += 1;
                afib_table[doctor_afib[b]][alarm] += 1;
                labelled += 1;
                next += 1;
            }
        }

        std::cout << "\n" << labelled << " beats labelled\n";
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "time per beat (both networks): " << total_ms / static_cast<double>(labelled)
                  << " ms on average, " << slowest_ms << " ms at most\n";
        std::cout << std::setprecision(0) << "a new beat arrives about every "
                  << 1000.0 * static_cast<double>(labels[beats.back()].sample - labels[beats.front()].sample)
                         / static_cast<double>(heart.rate) / static_cast<double>(beats.size() - 1)
                  << " ms\n" << std::defaultfloat << std::setprecision(6);

        std::cout << "\nagreement with the doctors, with live timing (what the monitor used):\n";
        summary(live_table);
        std::cout << "the same with whole-recording timing (what the network was trained with; needs the future):\n";
        summary(whole_table);

        size_t doctor_afib_beats = afib_table[1][0] + afib_table[1][1];
        size_t other_beats = afib_table[0][0] + afib_table[0][1];
        std::cout << std::fixed << std::setprecision(1) << "AFib alarm: on for "
                  << (doctor_afib_beats > 0 ? 100.0f * static_cast<float>(afib_table[1][1]) / static_cast<float>(doctor_afib_beats) : 0.0f)
                  << "% of the " << doctor_afib_beats << " beats the doctors marked AFib, and for "
                  << (other_beats > 0 ? 100.0f * static_cast<float>(afib_table[0][1]) / static_cast<float>(other_beats) : 0.0f)
                  << "% of the " << other_beats << " other beats\n";
    } catch (const std::runtime_error& e) {
        std::cout << e.what() << "\n(download the data with scripts/download_mitdb.sh, then run ./build/train_afib and ./build/train_ecg)\n";
    }
}
