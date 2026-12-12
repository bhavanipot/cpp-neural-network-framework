// Classify heartbeats from MIT-BIH into the 5 AAMI classes (N, S, V, F, Q) with a 1-D CNN.
// Trained on 22 patients (DS1) and tested on 22 different patients (DS2), so the test score
// shows how it does on people it has never seen.
// Download the data first: sh scripts/download_mitdb.sh
// Build in Release so it runs fast:
//   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build && ./build/train_ecg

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

// two kinds of evidence, added up into 5 scores:
//  the shape:  beat -> conv 1 (small shapes) -> relu -> pool -> conv 2 (combinations) -> relu -> pool -> linear
//  the timing: {gap before, gap after} -> linear
struct EcgCNN {
    nnf::Conv1d conv1{1, 16, 7, 1};       //16 shape detectors, each 7 measurements long (about 0.02 s):
                                          //{batch, 1, 270} -> {batch, 16, 264}
    nnf::Conv1d conv2{16, 32, 7, 2};      //32 detectors, each reading all 16 maps:
                                          //{batch, 16, 132} -> {batch, 32, 126}
    nnf::Linear output{32 * 63, 5, 3};    //after pooling to 63 long, combine every map into 5 scores
    nnf::Linear timing{2, 5, 4};          //the 2 timing numbers into 5 scores, e.g. "came early" -> more S

    //shape scores + timing scores is the same as one linear layer on the shape numbers and the
    //timing numbers joined together: w1·a + w2·b + w3·c = (w1·a + w2·b) + (w3·c)
    nnf::Tensor forward(const nnf::Tensor& x, const nnf::Tensor& rr) const {
        size_t batch = x.shape()[0];
        nnf::Tensor beats = x.reshape({batch, 1, 270});                              //1 lead: 1 channel
        nnf::Tensor small = nnf::max_pool1d(nnf::relu(conv1.forward(beats)));       //{batch, 16, 132}
        nnf::Tensor combined = nnf::max_pool1d(nnf::relu(conv2.forward(small)));    //{batch, 32, 63}
        nnf::Tensor shape_scores = output.forward(combined.reshape({batch, 32 * 63}));  //{batch, 5}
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

//confusion[true class][guessed class] = how many beats, checked 1,000 at a time
static std::vector<std::vector<size_t>> confusion(const EcgCNN& net, const nnf::BeatData& data) {
    std::vector<std::vector<size_t>> table(5, std::vector<size_t>(5, 0));
    for (size_t start = 0; start < data.labels.size(); start += 1000) {
        nnf::BeatData part = nnf::batch(data, start, 1000);
        std::vector<size_t> guesses = nnf::argmax(net.forward(part.windows, part.rr));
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

int main(int argc, char** argv) {
    //the test patients (DS2) are only scored when asked: ./build/train_ecg final
    //while choosing what to change, look at validation only, so DS2 stays an honest exam
    bool final_exam = argc > 1 && std::string(argv[1]) == "final";

    try {
        nnf::BeatData train = nnf::load_patients("data/mitdb", train_patients);
        nnf::BeatData validation = nnf::load_patients("data/mitdb", validation_patients);
        std::cout << "training beats: " << train.labels.size() << " (18 patients), validation beats: "
                  << validation.labels.size() << " (4 patients)\n";

        //5 epochs, Adam at 0.001, batches of 64, plain cross-entropy (every beat counts the same)
        EcgCNN net;
        nnf::Adam opt(net.parameters(), 0.001f);
        size_t batch_size = 64;

        for (int epoch = 1; epoch <= 5; ++epoch) {
            std::chrono::steady_clock::time_point epoch_start = std::chrono::steady_clock::now();
            nnf::BeatData shuffled = nnf::shuffle(train, epoch);

            float loss_total = 0.0f;
            size_t batches = 0;
            for (size_t start = 0; start < train.labels.size(); start += batch_size) {
                nnf::BeatData b = nnf::batch(shuffled, start, batch_size);

                opt.zero_grad();
                nnf::Tensor loss = nnf::cross_entropy(net.forward(b.windows, b.rr), b.labels);
                loss.backward();
                opt.step();

                loss_total += loss.sum();
                batches += 1;
            }

            std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - epoch_start;
            std::cout << "epoch " << epoch << ": average loss " << loss_total / static_cast<float>(batches)
                      << " (" << seconds.count() << " seconds)\n";
        }

        //the training patients: how well it learned the people it saw
        std::cout << "\non the training patients:\n";
        report(confusion(net, train));

        //validation: 4 people it never trained on. this is the score to compare choices with
        std::cout << "\non the validation patients:\n";
        report(confusion(net, validation));

        //the exam: 22 people it has never seen, only when asked, after the choices are made
        if (final_exam) {
            nnf::BeatData test = nnf::load_patients("data/mitdb", ds2);
            std::cout << "\non new patients (DS2, " << test.labels.size() << " beats):\n";
            report(confusion(net, test));
        }

        nnf::save_parameters(net.parameters(), "data/ecg_weights.txt");
        std::cout << "saved the weights to data/ecg_weights.txt\n";
    } catch (const std::runtime_error& e) {
        std::cout << e.what() << " (run scripts/download_mitdb.sh first)\n";
    }
}
