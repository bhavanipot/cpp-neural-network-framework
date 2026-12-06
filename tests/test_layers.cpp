// Tests for layers.
// Run with: cmake --build build && ctest --test-dir build --output-on-failure

#include <cmath>
#include <stdexcept>
#include "test_helpers.h"  //fail, check_number, check_tensor, report
#include "nnf/layers.h"
#include "nnf/losses.h"
#include "nnf/optim.h"

static void test_linear_shapes() {
    nnf::Linear layer(3, 2);

    check_number("W shape rows", layer.weight().shape()[0], 3.0f);
    check_number("W shape cols", layer.weight().shape()[1], 2.0f);
    check_tensor("b starts at zero", layer.bias(), {2}, {0, 0});
    check_number("W is tracked", layer.weight().requires_grad(), 1.0f);
    check_number("b is tracked", layer.bias().requires_grad(), 1.0f);
    check_number("parameters are W and b", layer.parameters().size(), 2.0f);

    Tensor batch = Tensor::zeros({4, 3});  //4 examples, 3 features each
    Tensor out = layer.forward(batch);
    check_number("output rows", out.shape()[0], 4.0f);
    check_number("output cols", out.shape()[1], 2.0f);

    try {
        layer.forward(Tensor::zeros({4, 5}));
        fail("Linear with the wrong number of inputs should throw");
    } catch (const std::invalid_argument&) {}
}

static void test_linear_math() {
    //write known numbers into W and b, then check forward gives x · W + b
    nnf::Linear layer(2, 2);
    Tensor W = layer.weight();  //a handle to the layer's real W, not a copy
    Tensor b = layer.bias();
    float w_nums[] = {1, 2, 3, 4};  //W = [[1, 2], [3, 4]]
    for (size_t i = 0; i < 4; ++i) W.data()[i] = w_nums[i];
    b.data()[0] = 10;
    b.data()[1] = 20;

    Tensor x = Tensor::from_vector({1, 1, 2, 0}, {2, 2});  //two examples: [1,1] and [2,0]
    //[1,1]·W = [4,6] + b = [14,26];  [2,0]·W = [2,4] + b = [12,24]
    check_tensor("linear forward", layer.forward(x), {2, 2}, {14, 26, 12, 24});
}

static void test_linear_init() {
    //the typical weight size should be close to √(2 ÷ inputs)
    nnf::Linear big(1000, 100);
    Tensor W = big.weight();
    float typical = std::sqrt((W * W).mean());
    check_number("weights are scaled for 1000 inputs", typical, std::sqrt(2.0f / 1000.0f), 0.005f);

    //different seeds give different starting weights
    nnf::Linear first(3, 2, 1);
    nnf::Linear second(3, 2, 2);
    if (first.weight().data()[0] == second.weight().data()[0])
        fail("different seeds should give different weights");
}

static void test_linear_learns_a_line() {
    //the y = 2x + 1 example again, now through a Linear(1, 1) layer
    Tensor x = Tensor::from_vector({-2, -1, 0, 1, 2, 3}, {6, 1});
    Tensor y = x * 2.0f + 1.0f;

    nnf::Linear layer(1, 1);
    nnf::SGD opt(layer.parameters(), 0.1f);

    for (int step = 0; step < 200; ++step) {
        opt.zero_grad();
        Tensor diff = layer.forward(x) - y;
        nnf::mean(diff * diff).backward();
        opt.step();
    }

    check_number("layer learned w", layer.weight().data()[0], 2.0f, 0.01f);
    check_number("layer learned b", layer.bias().data()[0], 1.0f, 0.01f);
}

static void test_conv2d_layer() {
    nnf::Conv2d layer(2, 4, 3);  //2 channels in, 4 filters, each 3 × 3

    check_number("conv W filters", layer.weight().shape()[0], 4.0f);
    check_number("conv W channels", layer.weight().shape()[1], 2.0f);
    check_number("conv W size", layer.weight().shape()[2], 3.0f);
    check_tensor("conv b starts at zero", layer.bias(), {4}, {0, 0, 0, 0});
    check_number("conv parameters are W and b", layer.parameters().size(), 2.0f);

    //2 pictures with 2 channels of 6 × 6 -> 4 maps of 4 × 4 each
    Tensor out = layer.forward(Tensor::zeros({2, 2, 6, 6}));
    check_number("conv output batch", out.shape()[0], 2.0f);
    check_number("conv output filters", out.shape()[1], 4.0f);
    check_number("conv output height", out.shape()[2], 4.0f);
    check_number("conv output width", out.shape()[3], 4.0f);
}

static void test_conv2d_learns_lines() {
    //6 × 6 pictures with a short line anywhere: vertical lines are class 0, horizontal are class 1
    std::vector<float> pixels;
    std::vector<size_t> answers;
    for (size_t a = 0; a < 6; ++a) {
        for (size_t b = 0; b < 4; ++b) {
            for (size_t kind = 0; kind < 2; ++kind) {
                std::vector<float> picture(36, 0.0f);
                for (size_t step = 0; step < 3; ++step) {
                    if (kind == 0) picture[(b + step) * 6 + a] = 1.0f;  //vertical: down column a
                    else picture[a * 6 + b + step] = 1.0f;              //horizontal: along row a
                }
                pixels.insert(pixels.end(), picture.begin(), picture.end());
                answers.push_back(kind);
            }
        }
    }
    size_t count = answers.size();  //48 pictures
    Tensor x = Tensor::from_vector(pixels, {count, 1, 6, 6});  //black and white: 1 channel

    //conv -> relu -> pool -> flatten -> 2 scores
    nnf::Conv2d conv(1, 4, 3, 1);   //{48, 1, 6, 6} -> {48, 4, 4, 4}
    nnf::Linear output(16, 2, 2); //pooled {48, 4, 2, 2} flattened to {48, 16}
    std::vector<Tensor> params = conv.parameters();
    for (const Tensor& p : output.parameters()) {
        params.push_back(p);
    }
    nnf::SGD opt(params, 0.1f);

    for (int step = 0; step < 400; ++step) {
        opt.zero_grad();
        Tensor pooled = nnf::max_pool2d(nnf::relu(conv.forward(x)));
        nnf::cross_entropy(output.forward(pooled.reshape({count, 16})), answers).backward();
        opt.step();
    }

    //every line, wherever it is, should be told apart
    Tensor pooled = nnf::max_pool2d(nnf::relu(conv.forward(x)));
    std::vector<size_t> guesses = nnf::argmax(output.forward(pooled.reshape({count, 16})));
    size_t correct = 0;
    for (size_t i = 0; i < count; ++i) {
        if (guesses[i] == answers[i])
            ++correct;
    }
    check_number("conv learns vertical vs horizontal lines", correct, static_cast<float>(count));
}

static void test_conv1d_layer() {
    nnf::Conv1d layer(2, 4, 3);  //2 channels in, 4 filters, each 3 long

    check_number("conv1d W filters", layer.weight().shape()[0], 4.0f);
    check_number("conv1d W channels", layer.weight().shape()[1], 2.0f);
    check_number("conv1d W length", layer.weight().shape()[2], 3.0f);
    check_tensor("conv1d b starts at zero", layer.bias(), {4}, {0, 0, 0, 0});
    check_number("conv1d parameters are W and b", layer.parameters().size(), 2.0f);

    //2 signals with 2 channels, 10 long -> 4 maps, 8 long each
    Tensor out = layer.forward(Tensor::zeros({2, 2, 10}));
    check_number("conv1d output batch", out.shape()[0], 2.0f);
    check_number("conv1d output filters", out.shape()[1], 4.0f);
    check_number("conv1d output length", out.shape()[2], 8.0f);
}

static void test_conv1d_learns_beats() {
    //signals 12 long with a bump anywhere, like a tiny heartbeat:
    //a narrow spike (1 number of 1.0) is class 0, a wide bump (4 numbers of 0.5) is class 1
    std::vector<float> numbers;
    std::vector<size_t> answers;
    for (size_t start = 0; start < 9; ++start) {
        for (size_t kind = 0; kind < 2; ++kind) {
            std::vector<float> signal(12, 0.0f);
            if (kind == 0) {
                signal[start + 1] = 1.0f;                   //narrow
            } else {
                for (size_t i = 0; i < 4; ++i) {
                    signal[start + i] = 0.5f;               //wide
                }
            }
            numbers.insert(numbers.end(), signal.begin(), signal.end());
            answers.push_back(kind);
        }
    }
    size_t count = answers.size();  //18 signals
    Tensor x = Tensor::from_vector(numbers, {count, 1, 12});  //1 lead: 1 channel

    //conv -> relu -> pool -> flatten -> 2 scores
    nnf::Conv1d conv(1, 4, 3, 1);  //{18, 1, 12} -> {18, 4, 10}
    nnf::Linear output(20, 2, 2);  //pooled {18, 4, 5} flattened to {18, 20}
    std::vector<Tensor> params = conv.parameters();
    for (const Tensor& p : output.parameters()) {
        params.push_back(p);
    }
    nnf::SGD opt(params, 0.1f);

    for (int step = 0; step < 400; ++step) {
        opt.zero_grad();
        Tensor pooled = nnf::max_pool1d(nnf::relu(conv.forward(x)));
        nnf::cross_entropy(output.forward(pooled.reshape({count, 20})), answers).backward();
        opt.step();
    }

    //every bump, wherever it is, should be told apart
    Tensor pooled = nnf::max_pool1d(nnf::relu(conv.forward(x)));
    std::vector<size_t> guesses = nnf::argmax(output.forward(pooled.reshape({count, 20})));
    size_t correct = 0;
    for (size_t i = 0; i < count; ++i) {
        if (guesses[i] == answers[i])
            ++correct;
    }
    check_number("conv1d learns narrow vs wide bumps", correct, static_cast<float>(count));
}

int main() {
    test_linear_shapes();
    test_linear_math();
    test_linear_init();
    test_linear_learns_a_line();
    test_conv2d_layer();
    test_conv2d_learns_lines();
    test_conv1d_layer();
    test_conv1d_learns_beats();
    return report();
}
