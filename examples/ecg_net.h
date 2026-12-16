// The beat network and its window size, shared by train_ecg (which trains it) and monitor_ecg
// (which uses it on a recording as it plays).
#pragma once
#include <cstddef>
#include <vector>
#include "nnf/tensor.h"
#include "nnf/layers.h"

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
