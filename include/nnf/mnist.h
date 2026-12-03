#pragma once
#include <string>
#include <vector>
#include "nnf/tensor.h"

namespace nnf {

// a set of digit pictures and their right answers
struct MnistData {
    Tensor images;               //{count, 784}: one row of 28 × 28 pixels per picture, from 0 to 1
    std::vector<size_t> labels;  //the digit (0 to 9) each picture shows
};

//read an MNIST pictures file and its answers file (download them with scripts/download_mnist.sh)
MnistData load_mnist(const std::string& images_path, const std::string& labels_path);

//pictures start, start + 1, ... as a smaller set, for training a few at a time
MnistData batch(const MnistData& data, size_t start, size_t count);

//the same pictures and answers in a random order (each picture keeps its own answer)
//the same seed always gives the same order, so results can be repeated
MnistData shuffle(const MnistData& data, unsigned seed);

//move every picture right by dx and down by dy (negative = left or up); the empty edge becomes 0
//pictures must be square, e.g. 784 pixels = 28 × 28
MnistData shift(const MnistData& data, int dx, int dy);

//data augmentation: move each picture by its own random amount, from -max_shift to +max_shift
//pixels across and down, so the network never sees exactly the same picture twice and can't
//memorise pixel positions. the answers stay the same (a shifted 7 is still a 7).
//only for training: the test pictures are never changed
MnistData augment(const MnistData& data, int max_shift, unsigned seed);

}  // namespace nnf
