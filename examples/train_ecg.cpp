// Classify heartbeats from MIT-BIH into the 5 AAMI classes (N, S, V, F, Q) with a 1-D CNN.
// Trained on 22 patients (DS1) and tested on 22 different patients (DS2), so the test score
// shows how it does on people it has never seen.
// Download the data first: sh scripts/download_mitdb.sh
// Build in Release so it runs fast:
//   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build && ./build/train_ecg

#include <chrono>
#include <cmath>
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

//how much of the signal each beat window shows: 90 samples (0.25 s) before the R peak, 180 after.
//we tried 180 before (0.5 s), to show the whole P wave (an S beat's main clue). it didn't help S
//(35.3% caught vs 38.0%) and V got worse (71.1% vs 82.6%): an early beat's window then often holds
//the previous beat too, and the network mixed the two up. averaged over 3 runs
static const size_t before = 90;
static const size_t after = 180;
static const size_t window = before + after;   //270
//the window's length after conv1 (7 wide: 6 shorter), pool (half), conv2 (6 shorter), pool (half)
static const size_t pooled = ((window - 6) / 2 - 6) / 2;   //63 for a 270 window

// two kinds of evidence, added up into 5 scores:
//  the shape:  beat -> conv 1 (small shapes) -> relu -> pool -> conv 2 (combinations) -> relu -> pool -> linear
//  the timing: {gap before, gap after} -> linear
//the seed picks the random starting weights: different seeds give differently trained networks
struct EcgCNN {
    nnf::Conv1d conv1;    //16 shape detectors, each 7 measurements long (about 0.02 s):
                          //{batch, 1, 270} -> {batch, 16, 264}
    nnf::Conv1d conv2;    //32 detectors, each reading all 16 maps:
                          //{batch, 16, 132} -> {batch, 32, 126}
    nnf::Linear output;   //after pooling to 63 long, combine every map into 5 scores
    nnf::Linear timing;   //the 2 timing numbers into 5 scores, e.g. "came early" -> more S

    EcgCNN(unsigned seed)
        : conv1(1, 16, 7, seed * 10 + 1),
          conv2(16, 32, 7, seed * 10 + 2),
          output(32 * pooled, 5, seed * 10 + 3),
          timing(2, 5, seed * 10 + 4) {}

    //shape scores + timing scores is the same as one linear layer on the shape numbers and the
    //timing numbers joined together: w1·a + w2·b + w3·c = (w1·a + w2·b) + (w3·c)
    nnf::Tensor forward(const nnf::Tensor& x, const nnf::Tensor& rr) const {
        size_t batch = x.shape()[0];
        nnf::Tensor beats = x.reshape({batch, 1, window});                           //1 lead: 1 channel
        nnf::Tensor small = nnf::max_pool1d(nnf::relu(conv1.forward(beats)));       //{batch, 16, 132}
        nnf::Tensor combined = nnf::max_pool1d(nnf::relu(conv2.forward(small)));    //{batch, 32, 63}
        nnf::Tensor shape_scores = output.forward(combined.reshape({batch, 32 * pooled}));  //{batch, 5}
        //feature scaling: the timing numbers all sit near 1 (early is 0.6, on time is 1), so the
        //difference that matters is small, and a weight would need to grow to about 10 to use it.
        //(ratio - 1) × 10 gives the same information in bigger units: on time 0, early -4, late +3.75
        nnf::Tensor scaled_rr = (rr - 1.0f) * 10.0f;
        nnf::Tensor timing_scores = timing.forward(scaled_rr);                           //{batch, 5}
        return shape_scores + timing_scores;
    }

    //every weight from all four layers, for the optimizer
    std::vector<nnf::Tensor> parameters() const {
        std::vector<nnf::Tensor> params = conv1.parameters();
        for (const nnf::Tensor& p : conv2.parameters()) {
            params.push_back(p);
        }
        for (const nnf::Tensor& p : output.parameters()) {
            params.push_back(p);
        }
        for (const nnf::Tensor& p : timing.parameters()) {
            params.push_back(p);
        }
        return params;
    }
};

//the usual split (de Chazal et al. 2004): 22 patients to learn from (DS1), 22 to test on (DS2)
//the 4 recordings with pacemakers (102, 104, 107, 217) are left out
//DS1 is split again: 4 of its patients are a validation set, never trained on, used to compare
//choices (like adding timing or weights). they were picked for having S and V beats to measure
//(295 S, 1,115 V), while leaving in training the patients it can't learn without:
//  208 has 372 of DS1's 414 F beats
//  118 has most of DS1's wide-but-normal beats (right bundle branch block, 'R'). with 118 in
//  validation instead, training only had 124's, and 2,147 of 118's 2,165 normal beats were called V
static const std::vector<std::string> train_patients = {"101", "106", "108", "109", "112", "114",
                                                        "115", "116", "118", "122", "124", "203",
                                                        "205", "207", "208", "209", "215", "230"};
static const std::vector<std::string> validation_patients = {"119", "201", "220", "223"};
static const std::vector<std::string> ds2 = {"100", "103", "105", "111", "113", "117", "121", "123",
                                             "200", "202", "210", "212", "213", "214", "219", "221",
                                             "222", "228", "231", "232", "233", "234"};

//how much each class's mistakes count in the loss: (N beats ÷ this class's beats) ^ power
//  power 0: every class counts the same (plain cross-entropy)
//  power 1: fully balanced: all the S beats together count as much as all the N beats
//  power 0.5 (the square root): in between
//Q stays at 1: with only 8 Q beats in training, a big weight would just memorise those 8
static const float weight_power = 0.5f;

static std::vector<float> class_weights(const std::vector<size_t>& labels, float power) {
    float counts[5] = {0, 0, 0, 0, 0};
    for (size_t i = 0; i < labels.size(); ++i) {
        counts[labels[i]] += 1.0f;
    }
    std::vector<float> weights(5, 1.0f);
    for (size_t c = 1; c < 4; ++c) {   //S, V, F
        weights[c] = std::pow(counts[0] / counts[c], power);
    }
    return weights;
}

//confusion[true class][guessed class] = how many beats, checked 1,000 at a time
//with an AFib detector (afib not nullptr): when it says the rhythm is AFib, a beat the network
//called S becomes N. in AFib there's no steady rhythm, so "came early" isn't evidence of an S beat
static std::vector<std::vector<size_t>> confusion(const EcgCNN& net, const nnf::BeatData& data,
                                                  const AfibNet* afib) {
    std::vector<std::vector<size_t>> table(5, std::vector<size_t>(5, 0));
    for (size_t start = 0; start < data.labels.size(); start += 1000) {
        nnf::BeatData part = nnf::batch(data, start, 1000);
        std::vector<size_t> guesses = nnf::argmax(net.forward(part.windows, part.rr));
        if (afib != nullptr) {
            std::vector<size_t> in_afib = nnf::argmax(afib->forward(part.recent));
            for (size_t i = 0; i < guesses.size(); ++i) {
                if (in_afib[i] == 1 && guesses[i] == 1)
                    guesses[i] = 0;
            }
        }
        for (size_t i = 0; i < guesses.size(); ++i) {
            table[part.labels[i]][guesses[i]] += 1;
        }
    }
    return table;
}

//print the table, the overall accuracy, and two scores for each class:
//  caught (sensitivity): of all the real beats of this class, how many we called it      (along a row)
//  right when called (positive predictive value, PPV): of all the beats we called this class,
//                     how many really were                                               (down a column)
//both matter: calling every beat S would catch every S beat, but be right only ~2% of the time
static void report(const std::vector<std::vector<size_t>>& table) {
    const char* names = "NSVFQ";
    size_t correct = 0, total = 0;

    std::cout << "               guessed:      N       S       V       F       Q    caught\n";
    for (size_t t = 0; t < 5; ++t) {
        size_t row_total = 0;
        std::cout << "  true " << names[t] << "               ";
        for (size_t g = 0; g < 5; ++g) {
            std::cout << std::setw(8) << table[t][g];
            row_total += table[t][g];
        }
        float caught = row_total > 0 ? static_cast<float>(table[t][t]) / static_cast<float>(row_total) : 0.0f;
        std::cout << "    " << std::fixed << std::setprecision(1) << caught * 100.0f << "%\n";
        correct += table[t][t];
        total += row_total;
    }

    //right when called: one per column
    std::cout << "  right when called      ";
    for (size_t g = 0; g < 5; ++g) {
        size_t column_total = 0;
        for (size_t t = 0; t < 5; ++t) {
            column_total += table[t][g];
        }
        float right = column_total > 0 ? static_cast<float>(table[g][g]) / static_cast<float>(column_total) : 0.0f;
        std::cout << std::setw(7) << right * 100.0f << "%";
    }
    std::cout << "\n";

    std::cout << "  overall accuracy " << std::setprecision(2)
              << 100.0f * static_cast<float>(correct) / static_cast<float>(total) << "%\n";
    std::cout << std::defaultfloat << std::setprecision(6);
}

//one line per run: the scores that matter most, to see how much runs differ
static void summary(const std::vector<std::vector<size_t>>& table) {
    const char* names = "NSV";
    std::cout << std::fixed << std::setprecision(1);
    for (size_t c = 0; c < 3; ++c) {
        size_t row_total = 0, column_total = 0;
        for (size_t i = 0; i < 5; ++i) {
            row_total += table[c][i];
            column_total += table[i][c];
        }
        float caught = row_total > 0 ? 100.0f * static_cast<float>(table[c][c]) / static_cast<float>(row_total) : 0.0f;
        float right = column_total > 0 ? 100.0f * static_cast<float>(table[c][c]) / static_cast<float>(column_total) : 0.0f;
        std::cout << "  " << names[c] << " caught " << caught << "% (right " << right << "%)";
    }
    std::cout << "\n" << std::defaultfloat << std::setprecision(6);
}

//add table b onto table a
static void add_table(std::vector<std::vector<size_t>>& a, const std::vector<std::vector<size_t>>& b) {
    for (size_t t = 0; t < 5; ++t) {
        for (size_t g = 0; g < 5; ++g) {
            a[t][g] += b[t][g];
        }
    }
}

//train one network from the random start `seed`
//10 epochs, batches of 64, Adam at 0.001 for the first 5, then halved after every epoch:
//big steps to learn, then smaller and smaller steps to settle down instead of hopping around
//(halving from the very first epoch stopped it learning too early: the loss was still falling
//and validation got worse. 10 epochs with late halving was a little better for V than 5 at a
//constant rate, averaged over 3 runs)
static EcgCNN train_network(const nnf::BeatData& train, const std::vector<float>& weights, unsigned seed) {
    EcgCNN net(seed);
    float learning_rate = 0.001f;
    nnf::Adam opt(net.parameters(), learning_rate);
    size_t batch_size = 64;

    for (int epoch = 1; epoch <= 10; ++epoch) {
        std::chrono::steady_clock::time_point epoch_start = std::chrono::steady_clock::now();
        nnf::BeatData shuffled = nnf::shuffle(train, seed * 100 + epoch);

        float loss_total = 0.0f;
        size_t batches = 0;
        for (size_t start = 0; start < train.labels.size(); start += batch_size) {
            nnf::BeatData b = nnf::batch(shuffled, start, batch_size);

            opt.zero_grad();
            nnf::Tensor loss = nnf::cross_entropy(net.forward(b.windows, b.rr), b.labels, weights);
            loss.backward();
            opt.step();

            loss_total += loss.sum();
            batches += 1;
        }

        std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - epoch_start;
        std::cout << "  epoch " << epoch << ": average loss " << loss_total / static_cast<float>(batches)
                  << " (" << seconds.count() << " seconds, learning rate " << learning_rate << ")\n";

        if (epoch >= 5) {
            learning_rate = learning_rate * 0.5f;
            opt.set_learning_rate(learning_rate);
        }
    }
    return net;
}

int main(int argc, char** argv) {
    //the test patients (DS2) are only scored when asked: ./build/train_ecg final
    //while choosing what to change, look at validation only, so DS2 stays an honest exam
    bool final_exam = argc > 1 && std::string(argv[1]) == "final";

    try {
        nnf::BeatData train = nnf::load_patients("data/mitdb", train_patients, before, after);
        nnf::BeatData validation = nnf::load_patients("data/mitdb", validation_patients, before, after);
        std::cout << "training beats: " << train.labels.size() << " (18 patients), validation beats: "
                  << validation.labels.size() << " (4 patients)\n";

        //a weighted loss: mistakes on rare beats cost more
        std::vector<float> weights = class_weights(train.labels, weight_power);
        std::cout << "class weights: N " << weights[0] << ", S " << weights[1] << ", V " << weights[2]
                  << ", F " << weights[3] << ", Q " << weights[4] << "\n";

        //one run can be lucky or unlucky (S caught went from 33% to 65% just by changing the
        //random start), so we train 3 networks from different random starts and add their
        //tables together: the scores are then an average over the 3 runs
        size_t runs = 3;
        std::vector<std::vector<size_t>> validation_total(5, std::vector<size_t>(5, 0));
        std::vector<std::vector<size_t>> validation_afib_total(5, std::vector<size_t>(5, 0));
        std::vector<std::vector<size_t>> test_total(5, std::vector<size_t>(5, 0));
        std::vector<std::vector<size_t>> test_afib_total(5, std::vector<size_t>(5, 0));

        //the AFib detector trained by train_afib, if it has been run
        AfibNet afib(1);
        bool have_afib = true;
        try {
            nnf::load_parameters(afib.parameters(), "data/afib_weights.txt");
        } catch (const std::runtime_error&) {
            have_afib = false;
            std::cout << "no AFib detector yet (run ./build/train_afib first), so no AFib rule\n";
        }
        //the test patients, loaded only for the exam (otherwise an empty table)
        nnf::BeatData test = final_exam ? nnf::load_patients("data/mitdb", ds2, before, after) : nnf::batch(validation, 0, 0);

        for (size_t run = 1; run <= runs; ++run) {
            std::cout << "\nrun " << run << ":\n";
            EcgCNN net = train_network(train, weights, static_cast<unsigned>(run));

            //validation: 4 people it never trained on. this is the score to compare choices with
            std::vector<std::vector<size_t>> table = confusion(net, validation, nullptr);
            std::cout << "  validation:              ";
            summary(table);
            add_table(validation_total, table);
            if (have_afib) {
                std::vector<std::vector<size_t>> afib_table = confusion(net, validation, &afib);
                std::cout << "  validation, AFib rule:   ";
                summary(afib_table);
                add_table(validation_afib_total, afib_table);
            }

            //the exam: 22 people it has never seen, only when asked, after the choices are made
            if (final_exam) {
                std::vector<std::vector<size_t>> test_table = confusion(net, test, nullptr);
                std::cout << "  test:                    ";
                summary(test_table);
                add_table(test_total, test_table);
                if (have_afib) {
                    std::vector<std::vector<size_t>> test_afib_table = confusion(net, test, &afib);
                    std::cout << "  test, AFib rule:         ";
                    summary(test_afib_table);
                    add_table(test_afib_total, test_afib_table);
                }
            }

            nnf::save_parameters(net.parameters(), "data/ecg_weights_" + std::to_string(run) + ".txt");
        }

        std::cout << "\non the validation patients, all " << runs << " runs added together:\n";
        report(validation_total);
        if (have_afib) {
            std::cout << "\nthe same, with the AFib rule:\n";
            report(validation_afib_total);
        }

        if (final_exam) {
            std::cout << "\non new patients (DS2, " << test.labels.size() << " beats), all " << runs << " runs added together:\n";
            report(test_total);
            if (have_afib) {
                std::cout << "\nthe same, with the AFib rule:\n";
                report(test_afib_total);
            }
        }
    } catch (const std::runtime_error& e) {
        std::cout << e.what() << " (run scripts/download_mitdb.sh first)\n";
    }
}
