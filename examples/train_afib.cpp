// Detect atrial fibrillation (AFib) from the timing of the last 30 heartbeats.
// AFib is a rhythm, not one beat: the gaps between beats become random. Over 30 beats that's
// easy to see, so a small network looking only at the gaps can spot it.
// Trained on the MIT-BIH Atrial Fibrillation Database (25 patients, a different study) plus the
// 18 MIT-BIH Arrhythmia training patients, and checked on MIT-BIH patients it has never seen.
// Download the data first: sh scripts/download_afdb.sh and sh scripts/download_mitdb.sh
// Build in Release so it runs fast:
//   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build && ./build/train_afib

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "nnf/tensor.h"
#include "nnf/layers.h"
#include "nnf/losses.h"
#include "nnf/ecg.h"
#include "nnf/optim.h"
#include "nnf/save.h"
#include "afib_net.h"


//training: the 25 AF Database patients, plus the 18 MIT-BIH training patients (the same ones
//train_ecg learns from). the AF Database alone wasn't enough: its patients are mostly clean apart
//from their AFib, so the network learned "irregular = AFib", and then called the V beats of
//MIT-BIH patients AFib too (a V beat comes early, then a long pause). the MIT-BIH patients have
//lots of S and V beats in steady rhythms: irregular for a moment, but not AFib
static const std::vector<std::string> afdb = {"00735", "03665", "04015", "04043", "04048", "04126",
                                              "04746", "04908", "04936", "05091", "05121", "05261",
                                              "06426", "06453", "06995", "07162", "07859", "07879",
                                              "07910", "08215", "08219", "08378", "08405", "08434",
                                              "08455"};

static const std::vector<std::string> train_patients = {"101", "106", "108", "109", "112", "114",
                                                        "115", "116", "118", "122", "124", "203",
                                                        "205", "207", "208", "209", "215", "230"};
//validation: the same 4 MIT-BIH patients as train_ecg. 201 has AFib; 119 has lots of V beats,
//and 220 and 223 S beats, so they check it stays quiet for early beats that aren't AFib
static const std::vector<std::string> validation_patients = {"119", "201", "220", "223"};
//the exam: the 22 DS2 patients (202, 210, 219, 221 and 222 have AFib), only with ./build/train_afib final
static const std::vector<std::string> ds2 = {"100", "103", "105", "111", "113", "117", "121", "123",
                                             "200", "202", "210", "212", "213", "214", "219", "221",
                                             "222", "228", "231", "232", "233", "234"};

//table[true][guessed], 0 = not AFib, 1 = AFib, checked 1,000 rows at a time
static std::vector<std::vector<size_t>> confusion(const AfibNet& net, const nnf::RhythmData& data) {
    std::vector<std::vector<size_t>> table(2, std::vector<size_t>(2, 0));
    for (size_t start = 0; start < data.labels.size(); start += 1000) {
        nnf::RhythmData part = nnf::batch(data, start, 1000);
        std::vector<size_t> guesses = nnf::argmax(net.forward(part.gaps));
        for (size_t i = 0; i < guesses.size(); ++i) {
            table[part.labels[i]][guesses[i]] += 1;
        }
    }
    return table;
}

static void report(const std::vector<std::vector<size_t>>& table) {
    float afib = static_cast<float>(table[1][0] + table[1][1]);
    float not_afib = static_cast<float>(table[0][0] + table[0][1]);
    float called_afib = static_cast<float>(table[0][1] + table[1][1]);
    std::cout << std::fixed << std::setprecision(1);
    std::cout << "                     guessed: not AFib    AFib\n";
    std::cout << "  true not AFib             " << std::setw(9) << table[0][0] << std::setw(8) << table[0][1] << "\n";
    std::cout << "  true AFib                 " << std::setw(9) << table[1][0] << std::setw(8) << table[1][1] << "\n";
    std::cout << "  AFib beats caught: " << (afib > 0 ? 100.0f * table[1][1] / afib : 0.0f) << "%"
              << ", right when it says AFib: " << (called_afib > 0 ? 100.0f * table[1][1] / called_afib : 0.0f) << "%"
              << ", not-AFib beats right: " << (not_afib > 0 ? 100.0f * table[0][0] / not_afib : 0.0f) << "%\n";
    std::cout << std::defaultfloat << std::setprecision(6);
}

//a's rows, then b's rows, in one table
static nnf::RhythmData join(const nnf::RhythmData& a, const nnf::RhythmData& b) {
    std::vector<float> rows(a.gaps.data(), a.gaps.data() + a.gaps.numel());
    std::vector<size_t> answers = a.labels;
    for (size_t i = 0; i < b.gaps.numel(); ++i) {
        rows.push_back(b.gaps.data()[i]);
    }
    for (size_t i = 0; i < b.labels.size(); ++i) {
        answers.push_back(b.labels[i]);
    }
    return nnf::RhythmData{nnf::Tensor::from_vector(rows, {answers.size(), a.gaps.shape()[1]}), answers};
}

static void add_table(std::vector<std::vector<size_t>>& a, const std::vector<std::vector<size_t>>& b) {
    for (size_t t = 0; t < 2; ++t) {
        for (size_t g = 0; g < 2; ++g) {
            a[t][g] += b[t][g];
        }
    }
}

//20 epochs, batches of 256, Adam at 0.001 (a tiny network: well under a second per epoch)
static AfibNet train_network(const nnf::RhythmData& train, unsigned seed) {
    AfibNet net(seed);
    nnf::Adam opt(net.parameters(), 0.001f);
    size_t batch_size = 256;

    for (int epoch = 1; epoch <= 20; ++epoch) {
        std::chrono::steady_clock::time_point epoch_start = std::chrono::steady_clock::now();
        nnf::RhythmData shuffled = nnf::shuffle(train, seed * 100 + epoch);
        float loss_total = 0.0f;
        size_t batches = 0;
        for (size_t start = 0; start < train.labels.size(); start += batch_size) {
            nnf::RhythmData b = nnf::batch(shuffled, start, batch_size);
            opt.zero_grad();
            nnf::Tensor loss = nnf::cross_entropy(net.forward(b.gaps), b.labels);
            loss.backward();
            opt.step();
            loss_total += loss.sum();
            batches += 1;
        }
        std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - epoch_start;
        if (epoch % 5 == 0)
            std::cout << "  epoch " << epoch << ": average loss " << loss_total / static_cast<float>(batches)
                      << " (" << seconds.count() << " seconds)\n";
    }
    return net;
}

int main(int argc, char** argv) {
    bool final_exam = argc > 1 && std::string(argv[1]) == "final";

    try {
        //every 5th beat of the AF Database: neighbouring rows share 29 of their 30 gaps, so
        //using every beat would mostly repeat itself (and take 5 times as long).
        //every beat of the MIT-BIH patients: they're shorter, and their S and V beats are rarer
        nnf::RhythmData from_afdb = nnf::load_rhythms("data/afdb", afdb, "qrs", 5);
        nnf::RhythmData from_mitdb = nnf::load_rhythms("data/mitdb", train_patients, "atr", 1);
        nnf::RhythmData train = join(from_afdb, from_mitdb);
        nnf::RhythmData validation = nnf::load_rhythms("data/mitdb", validation_patients, "atr", 1);
        size_t train_afib = 0, validation_afib = 0;
        for (size_t i = 0; i < train.labels.size(); ++i) train_afib += train.labels[i];
        for (size_t i = 0; i < validation.labels.size(); ++i) validation_afib += validation.labels[i];
        std::cout << "training rows (AF Database + 18 MIT-BIH patients): " << train.labels.size() << ", " << train_afib << " in AFib\n";
        std::cout << "validation rows (MIT-BIH 119, 201, 220, 223): " << validation.labels.size() << ", " << validation_afib << " in AFib\n";

        //3 runs from different random starts, tables added together (see train_ecg)
        size_t runs = 3;
        std::vector<std::vector<size_t>> validation_total(2, std::vector<size_t>(2, 0));
        std::vector<std::vector<size_t>> test_total(2, std::vector<size_t>(2, 0));
        nnf::RhythmData test = final_exam ? nnf::load_rhythms("data/mitdb", ds2, "atr", 1) : nnf::batch(validation, 0, 0);

        for (size_t run = 1; run <= runs; ++run) {
            std::cout << "\nrun " << run << ":\n";
            AfibNet net = train_network(train, static_cast<unsigned>(run));
            add_table(validation_total, confusion(net, validation));
            if (final_exam)
                add_table(test_total, confusion(net, test));

            //keep the first run's weights, for train_ecg to use
            if (run == 1)
                nnf::save_parameters(net.parameters(), "data/afib_weights.txt");
        }

        std::cout << "\non the validation patients, all " << runs << " runs added together:\n";
        report(validation_total);

        if (final_exam) {
            std::cout << "\non the MIT-BIH DS2 patients (the exam), all " << runs << " runs added together:\n";
            report(test_total);
        }
        std::cout << "saved the first run's weights to data/afib_weights.txt\n";
    } catch (const std::runtime_error& e) {
        std::cout << e.what() << " (run scripts/download_afdb.sh and scripts/download_mitdb.sh first)\n";
    }
}
