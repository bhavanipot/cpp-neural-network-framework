#pragma once
#include <vector>
#include "nnf/tensor.h"

namespace nnf {

// A fully connected layer: out = x · W + b
//x has shape {batch, in}, out has shape {batch, out}
class Linear {
public:
    Linear(size_t in_features, size_t out_features, unsigned seed = 42);

    Tensor forward(const Tensor& x) const;    //matmul(x, W) + b
    std::vector<Tensor> parameters() const;   //{W, b}, to hand to the optimizer

    Tensor weight() const { return W_; }      //W, shape {in, out}
    Tensor bias() const { return b_; }        //b, shape {out}

private:
    size_t in_features_;  //how many numbers go in per example
    Tensor W_;            //the weights
    Tensor b_;            //the bias
};

// A 2-D convolution layer: `filters` small k × k pattern detectors that slide over pictures
//x has shape {batch, channels, height, width}, out has shape {batch, filters, height - k + 1, width - k + 1}
//channels: 1 for black and white pictures, or the number of filters in the conv layer before
class Conv2d {
public:
    Conv2d(size_t channels, size_t filters, size_t k, unsigned seed = 42);

    Tensor forward(const Tensor& x) const;    //conv2d(x, W, b)
    std::vector<Tensor> parameters() const;   //{W, b}, to hand to the optimizer

    Tensor weight() const { return W_; }      //W, shape {filters, channels, k, k}
    Tensor bias() const { return b_; }        //b, shape {filters}

private:
    Tensor W_;            //the filters
    Tensor b_;            //one bias per filter
};

// A 1-D convolution layer: `filters` small pattern detectors, k numbers long, that slide along signals
//x has shape {batch, channels, length}, out has shape {batch, filters, length - k + 1}
//channels: 1 for one ECG lead, or the number of filters in the conv layer before
class Conv1d {
public:
    Conv1d(size_t channels, size_t filters, size_t k, unsigned seed = 42);

    Tensor forward(const Tensor& x) const;    //conv1d(x, W, b)
    std::vector<Tensor> parameters() const;   //{W, b}, to hand to the optimizer

    Tensor weight() const { return W_; }      //W, shape {filters, channels, k}
    Tensor bias() const { return b_; }        //b, shape {filters}

private:
    Tensor W_;            //the filters
    Tensor b_;            //one bias per filter
};

}  // namespace nnf
