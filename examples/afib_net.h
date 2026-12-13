// The AFib detector's network, shared by train_afib (which trains it) and train_ecg (which uses
// it to stop calling beats S during AFib).
#pragma once
#include <vector>
#include "nnf/tensor.h"
#include "nnf/layers.h"

// 30 gaps -> 16 hidden numbers -> relu -> 2 scores (not AFib, AFib)
//the hidden layer matters here: irregularity is about how much neighbouring gaps differ in
//either direction, and relu can build that: |a - b| = relu(a - b) + relu(b - a)
struct AfibNet {
    nnf::Linear hidden;
    nnf::Linear output;

    AfibNet(unsigned seed) : hidden(30, 16, seed * 10 + 1), output(16, 2, seed * 10 + 2) {}

    nnf::Tensor forward(const nnf::Tensor& gaps) const {
        //feature scaling, like the beat timing: the gaps sit near 1, so (gap - 1) × 10 makes
        //the differences that matter big enough to use: an average gap is 0, a short one -4
        nnf::Tensor scaled = (gaps - 1.0f) * 10.0f;
        return output.forward(nnf::relu(hidden.forward(scaled)));
    }

    std::vector<nnf::Tensor> parameters() const {
        std::vector<nnf::Tensor> params = hidden.parameters();
        for (const nnf::Tensor& p : output.parameters()) {
            params.push_back(p);
        }
        return params;
    }
};
