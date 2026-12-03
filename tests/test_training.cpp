// Test: train y = 2x + 1 from examples
// Run with: cmake --build build && ctest --test-dir build --output-on-failure

#include <stdexcept>
#include <vector>
#include "test_helpers.h"  //fail, check_number, check_tensor, report
#include "nnf/layers.h"
#include "nnf/optim.h"

static void test_sgd() {
    Tensor w = Tensor::from_vector({3}, {1});
    w.set_requires_grad(true);
    nnf::SGD opt({w}, 0.1f);

    //one step on w × w: blame is 2w = 6, so w becomes 3 - 0.1 × 6 = 2.4
    opt.zero_grad();
    (w * w).backward();
    opt.step();
    check_tensor("one SGD step", w, {1}, {2.4f});

    //zero_grad clears the blame
    opt.zero_grad();
    check_tensor("SGD zero_grad", w.grad(), {1}, {0});

    //an untracked weight is refused
    try {
        nnf::SGD bad({Tensor::zeros({1})}, 0.1f);
        fail("SGD with an untracked weight should throw");
    } catch (const std::invalid_argument&) {}
}

static void test_adam() {
    //one step with blame 2 (from w × 2), learning rate 0.1:
    //m = 0.1 × 2 = 0.2, m̂ = 0.2 / 0.1 = 2;  v = 0.001 × 4 = 0.004, v̂ = 0.004 / 0.001 = 4
    //step = 0.1 × 2 / √4 = 0.1, so w goes 3 -> 2.9
    Tensor w = Tensor::from_vector({3}, {1});
    w.set_requires_grad(true);
    nnf::Adam opt({w}, 0.1f);
    opt.zero_grad();
    (w * 2.0f).backward();
    opt.step();
    check_number("one Adam step", w.data()[0], 2.9f, 1e-5f);

    //the same blame again: m̂ and v̂ stay 2 and 4, so the step stays 0.1 (2.9 -> 2.8)
    opt.zero_grad();
    (w * 2.0f).backward();
    opt.step();
    check_number("steady blame, steady step", w.data()[0], 2.8f, 1e-5f);

    //a tiny blame (0.001) still gets a full step of about 0.1;
    //SGD would only move it by 0.1 × 0.001 = 0.0001
    Tensor tiny = Tensor::from_vector({3}, {1});
    tiny.set_requires_grad(true);
    nnf::Adam tiny_opt({tiny}, 0.1f);
    tiny_opt.zero_grad();
    (tiny * 0.001f).backward();
    tiny_opt.step();
    check_number("tiny blame, full step", tiny.data()[0], 2.9f, 1e-4f);

    //zero_grad clears the blame
    opt.zero_grad();
    check_tensor("Adam zero_grad", w.grad(), {1}, {0});

    //an untracked weight is refused
    try {
        nnf::Adam bad({Tensor::zeros({1})}, 0.1f);
        fail("Adam with an untracked weight should throw");
    } catch (const std::invalid_argument&) {}
}

static void test_adam_learning_rate() {
    //set_learning_rate: step 1 with 0.1 (3 -> 2.9), then 0.01 with the same blame (2.9 -> 2.89)
    Tensor w = Tensor::from_vector({3}, {1});
    w.set_requires_grad(true);
    nnf::Adam opt({w}, 0.1f);
    opt.zero_grad();
    (w * 2.0f).backward();
    opt.step();
    opt.set_learning_rate(0.01f);
    opt.zero_grad();
    (w * 2.0f).backward();
    opt.step();
    check_number("set_learning_rate is used", w.data()[0], 2.89f, 1e-5f);
    check_number("learning_rate reads it back", opt.learning_rate(), 0.01f, 1e-9f);

    //hypergradient on (hyper rate 0.01): step 1's direction is +1 (no change yet, nothing to compare)
    //step 2, the same blame +2 agrees: agreement = 2 × 1 = 2, learning rate 0.1 + 0.01 × 2 = 0.12
    //and the weight moves by 0.12: 2.9 -> 2.78
    Tensor agree = Tensor::from_vector({3}, {1});
    agree.set_requires_grad(true);
    nnf::Adam agree_opt({agree}, 0.1f, 0.01f);
    agree_opt.zero_grad();
    (agree * 2.0f).backward();
    agree_opt.step();
    check_number("hypergradient: first step unchanged", agree_opt.learning_rate(), 0.1f, 1e-6f);
    agree_opt.zero_grad();
    (agree * 2.0f).backward();
    agree_opt.step();
    check_number("hypergradient: agreeing blame raises the rate", agree_opt.learning_rate(), 0.12f, 1e-6f);
    check_number("hypergradient: the raised rate is used", agree.data()[0], 2.78f, 1e-5f);

    //step 2 with the opposite blame -2 disagrees: agreement = -2, learning rate 0.1 - 0.02 = 0.08
    Tensor flip = Tensor::from_vector({3}, {1});
    flip.set_requires_grad(true);
    nnf::Adam flip_opt({flip}, 0.1f, 0.01f);
    flip_opt.zero_grad();
    (flip * 2.0f).backward();
    flip_opt.step();
    flip_opt.zero_grad();
    (flip * -2.0f).backward();
    flip_opt.step();
    check_number("hypergradient: disagreeing blame lowers the rate", flip_opt.learning_rate(), 0.08f, 1e-6f);

    //it never goes below 0: a huge hyper rate with disagreeing blame would make it negative
    Tensor stop = Tensor::from_vector({3}, {1});
    stop.set_requires_grad(true);
    nnf::Adam stop_opt({stop}, 0.1f, 10.0f);
    stop_opt.zero_grad();
    (stop * 2.0f).backward();
    stop_opt.step();
    stop_opt.zero_grad();
    (stop * -2.0f).backward();
    stop_opt.step();
    check_number("hypergradient: never below 0", stop_opt.learning_rate(), 0.0f, 0.0f);

    //turned on later with set_hyper_rate: off for step 1, on for step 2
    Tensor later = Tensor::from_vector({3}, {1});
    later.set_requires_grad(true);
    nnf::Adam later_opt({later}, 0.1f);
    later_opt.zero_grad();
    (later * 2.0f).backward();
    later_opt.step();
    later_opt.set_hyper_rate(0.01f);
    later_opt.zero_grad();
    (later * 2.0f).backward();
    later_opt.step();
    check_number("set_hyper_rate turns it on", later_opt.learning_rate(), 0.12f, 1e-6f);
}

static void test_adam_learns_a_line() {
    //the same line as test_learns_a_line, y = 2x + 1, trained with Adam instead
    Tensor x = Tensor::from_vector({-2, -1, 0, 1, 2, 3}, {6});
    Tensor y = x * 2.0f + 1.0f;

    Tensor w = Tensor::zeros({1});
    Tensor b = Tensor::zeros({1});
    w.set_requires_grad(true);
    b.set_requires_grad(true);
    nnf::Adam opt({w, b}, 0.1f);

    for (int step = 0; step < 300; ++step) {
        opt.zero_grad();
        Tensor diff = x * w + b - y;
        nnf::mean(diff * diff).backward();
        opt.step();
    }

    check_number("Adam learned w", w.data()[0], 2.0f, 0.01f);
    check_number("Adam learned b", b.data()[0], 1.0f, 0.01f);
}

static void test_learns_a_line() {
    //the examples: inputs x and the right answers y = 2x + 1
    Tensor x = Tensor::from_vector({-2, -1, 0, 1, 2, 3}, {6});
    Tensor y = x * 2.0f + 1.0f;

    //start from a far guess
    Tensor w = Tensor::zeros({1});
    Tensor b = Tensor::zeros({1});
    w.set_requires_grad(true);
    b.set_requires_grad(true);
    nnf::SGD opt({w, b}, 0.1f);

    for (int step = 0; step < 200; ++step) {
        opt.zero_grad();

        Tensor diff = x * w + b - y;
        nnf::mean(diff * diff).backward();

        opt.step();
    }

    //after training, w and b should be very close to the real line
    check_number("learned w", w.data()[0], 2.0f, 0.01f);
    check_number("learned b", b.data()[0], 1.0f, 0.01f);
}

//a size × size grid of points from -1.5 to 1.5, labelled 1 if inside the circle of radius 1
//different sizes give different points, e.g. a 23 × 23 grid falls in between a 20 × 20 one
static void make_circle_data(int size, Tensor& points, Tensor& labels) {
    std::vector<float> xy;
    std::vector<float> answers;

    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            float x = -1.5f + 3.0f * i / (size - 1);
            float y = -1.5f + 3.0f * j / (size - 1);
            xy.push_back(x);
            xy.push_back(y);
            answers.push_back(x * x + y * y < 1.0f ? 1.0f : 0.0f);  //inside if x² + y² < 1
        }
    }

    size_t count = static_cast<size_t>(size * size);
    points = Tensor::from_vector(xy, {count, 2});
    labels = Tensor::from_vector(answers, {count, 1});
}

//fraction of points where the guess (score above 0.5 = inside) matches the answer
static float accuracy(const Tensor& scores, const Tensor& labels) {
    size_t correct = 0;
    for (size_t i = 0; i < scores.numel(); ++i) {
        float guess = scores.data()[i] > 0.5f ? 1.0f : 0.0f;
        if (guess == labels.data()[i])
            ++correct;
    }
    return static_cast<float>(correct) / static_cast<float>(scores.numel());
}

static void test_learns_a_circle() {
    //learn from a 20 × 20 grid, test on a 23 × 23 grid of points it never saw
    Tensor points = Tensor::zeros({1});
    Tensor labels = Tensor::zeros({1});
    make_circle_data(20, points, labels);
    Tensor test_points = Tensor::zeros({1});
    Tensor test_labels = Tensor::zeros({1});
    make_circle_data(23, test_points, test_labels);

    //plain linear regression can't separate inside from outside
    nnf::Linear line(2, 1);
    nnf::SGD line_opt(line.parameters(), 0.1f);

    //two layers with relu between: 2 inputs -> 16 hidden -> 1 output
    nnf::Linear hidden(2, 16, 1);
    nnf::Linear output(16, 1, 2);
    std::vector<Tensor> params = hidden.parameters();
    for (const Tensor& p : output.parameters()) {
        params.push_back(p);
    }
    nnf::SGD net_opt(params, 0.1f);

    for (int step = 0; step < 300; ++step) {
        line_opt.zero_grad();
        Tensor line_diff = line.forward(points) - labels;
        nnf::mean(line_diff * line_diff).backward();
        line_opt.step();

        net_opt.zero_grad();
        Tensor net_diff = output.forward(nnf::relu(hidden.forward(points))) - labels;
        nnf::mean(net_diff * net_diff).backward();
        net_opt.step();
    }

    //judge both on the test points, which they never learned from
    float line_accuracy = accuracy(line.forward(test_points), test_labels);
    float net_accuracy = accuracy(output.forward(nnf::relu(hidden.forward(test_points))), test_labels);

    if (net_accuracy < 0.9f)
        fail("the network should get over 90% of new circle points right, got " + std::to_string(net_accuracy));
    if (line_accuracy > 0.8f)
        fail("linear regression shouldn't manage the circle, got " + std::to_string(line_accuracy));
}

int main() {
    test_sgd();
    test_adam();
    test_adam_learning_rate();
    test_adam_learns_a_line();
    test_learns_a_line();
    test_learns_a_circle();
    return report();
}
