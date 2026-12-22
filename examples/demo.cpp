#include <iomanip>
#include <iostream>
#include "nnf/tensor.h"
#include "nnf/optim.h"
#include "nnf/layers.h"
#include "nnf/losses.h"
#include "nnf/mnist.h"
#include "nnf/save.h"
#include "nnf/ecg.h"
#include <cstdio>   //std::remove

int main() {
    //Test program for tensor class
  
    nnf::Tensor t = nnf::Tensor::zeros({2, 3});  // 2x3 tensor full of zeros
    std::cout << "numel: " << t.numel() << "\n"; // Return the amount fo  numbers does it hold. 
    t.at({1, 2}) = 5.0f; // Change row 1, column 2 to 5

    // Read numbers
    std::cout << "t[1][2]: " << t.at({1, 2}) << "\n";     // 5
    std::cout << "t[0][0]: " << t.at({0, 0}) << "\n";     // 0

    // Make a tensor full of 7s
    nnf::Tensor sevens = nnf::Tensor::full({2, 2}, 7.0f);
    std::cout << "sevens[1][1]: " << sevens.at({1, 1}) << "\n";  // 7

    //Test Program for the to_string() method
    // Creating a sample tester
    nnf::Tensor m = nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    std::cout << "m[0][1]: " << m.at({0, 1}) << "\n";   // 2
    std::cout << "m[1][0]: " << m.at({1, 0}) << "\n";

    std::cout << "--- to_string tests ---\n";
    std::cout << m.to_string() << "\n";
    std::cout << sevens.to_string() << "\n";     // a tensor full of one value
    std::cout << nnf::Tensor::zeros({3}).to_string() << "\n";
    std::cout << nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2}).to_string() << "\n";  // a 3D tensor (2 tables of 2x2)
    std::cout << nnf::Tensor::full({}, 5.0f).to_string() << "\n";

    m.at({0, 0}) = 100.0f;
    std::cout << m.to_string() << "\n";

    // ---- randn ----
    std::cout << "--- randn tests ---\n";
    std::cout << nnf::Tensor::randn({2, 3}).to_string() << "\n";
    std::cout << nnf::Tensor::randn({2, 3}).to_string() << "\n";      
    std::cout << nnf::Tensor::randn({2, 3}, 7).to_string() << "\n";
    
    // ---- math ----
    std::cout << "--- math tests ---\n";
    nnf::Tensor a = nnf::Tensor::from_vector({1, 2, 3}, {3});
    nnf::Tensor b = nnf::Tensor::from_vector({4, 5, 6}, {3});
    std::cout << (a + b).to_string() << "\n";   // [5, 7, 9]
    std::cout << (a - b).to_string() << "\n";   // [-3, -3, -3]
    std::cout << (a * b).to_string() << "\n";   // [4, 10, 18]
    std::cout << (a / b).to_string() << "\n";   // [0.25, 0.4, 0.5]
    std::cout << (-a).to_string() << "\n";      // [-1, -2, -3]
    std::cout << (+a).to_string() << "\n";      // [1, 2, 3]

    // ---- scalar math ----
    std::cout << "--- scalar math tests ---\n";
    std::cout << (a + 10.0f).to_string() << "\n";  // [11, 12, 13]
    std::cout << (a - 10.0f).to_string() << "\n";  // [-9, -8, -7]
    std::cout << (a * 10.0f).to_string() << "\n";  // [10, 20, 30]
    std::cout << (a / 10.0f).to_string() << "\n";  // [0.1, 0.2, 0.3]
    std::cout << (10.0f + a).to_string() << "\n";  // [11, 12, 13]
    std::cout << (10.0f - a).to_string() << "\n";  // [9, 8, 7]
    std::cout << (10.0f * a).to_string() << "\n";  // [10, 20, 30]
    std::cout << (10.0f / a).to_string() << "\n";  // [10, 5, 3.33333]

    // ---- reductions ----
    std::cout << "--- reduction tests ---\n";
    std::cout << "a.sum(): " << a.sum() << "\n";    // 6  (1+2+3)
    std::cout << "a.mean(): " << a.mean() << "\n";  // 2  (6/3)

    nnf::Tensor grid = nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    std::cout << "grid.sum(): " << grid.sum() << "\n";    // 21
    std::cout << "grid.mean(): " << grid.mean() << "\n";  // 3.5

    try {
        nnf::Tensor::zeros({0}).mean();
    } catch (const std::invalid_argument& e) {
        std::cout << "caught error: " << e.what() << "\n";
    }

    // ---- matmul ----
    std::cout << "--- matmul tests ---\n";
    nnf::Tensor x = nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});   // 2x3
    nnf::Tensor y = nnf::Tensor::from_vector({7, 8, 9, 10, 11, 12}, {3, 2}); // 3x2
    std::cout << nnf::matmul(x, y).to_string() << "\n";  // {2,2}: [58, 64, 139, 154]

    try {
        nnf::matmul(x, x);  // {2,3} x {2,3}: inner dimensions don't match
    } catch (const std::invalid_argument& e) {
        std::cout << "caught error: " << e.what() << "\n";
    }

    // ---- reshape ----
    std::cout << "--- reshape tests ---\n";
    nnf::Tensor flat = nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6}, {6});
    nnf::Tensor grid2 = flat.reshape({2, 3});
    std::cout << grid2.to_string() << "\n";  // same 6 numbers, now shape {2,3}

    // reshape shares storage
    grid2.at({0, 0}) = 99.0f;
    std::cout << flat.to_string() << "\n";   // flat[0] is now 99 too

    try {
        flat.reshape({2, 2});  // 6 elements don't fit into 4
    } catch (const std::invalid_argument& e) {
        std::cout << "caught error: " << e.what() << "\n";
    }

    // ---- transpose ----
    std::cout << "--- transpose tests ---\n";
    nnf::Tensor mat = nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    nnf::Tensor mat_t = mat.transpose();
    std::cout << mat_t.to_string() << "\n";  // {3,2}: [1, 4, 2, 5, 3, 6]
    std::cout << "mat_t[0][1]: " << mat_t.at({0, 1}) << "\n";  // 4
    std::cout << "mat contiguous: " << mat.is_contiguous() << "\n";      // 1 (true)
    std::cout << "mat_t contiguous: " << mat_t.is_contiguous() << "\n";  // 0 (false)

    // transpose shares storage, so editing mat_t also changes mat
    mat_t.at({2, 0}) = 30.0f;               // mat_t[2][0] is mat[0][2]
    std::cout << mat.to_string() << "\n";   // [1, 2, 30, 4, 5, 6]

    // + - * / put a transposed tensor in order first, so this works
    std::cout << (mat_t + mat_t).to_string() << "\n";  // [2, 8, 4, 10, 60, 12]

    // ---- contiguous ----
    std::cout << "--- contiguous tests ---\n";
    nnf::Tensor mat_tc = mat_t.contiguous();
    std::cout << mat_tc.to_string() << "\n";  // [1, 4, 2, 5, 30, 6], same as mat_t
    std::cout << "mat_tc contiguous: " << mat_tc.is_contiguous() << "\n";  // 1 (true)
    std::cout << (mat_tc + mat_tc).to_string() << "\n";  // math works now: [2, 8, 4, 10, 60, 12]
    std::cout << nnf::matmul(mat, mat_t.contiguous()).to_string() << "\n";  // {2,3} x {3,2} -> {2,2}: [905, 194, 194, 77]

    // ---- elementwise functions ----
    std::cout << "--- elementwise function tests ---\n";
    nnf::Tensor v = nnf::Tensor::from_vector({-2, 0, 1, 2}, {4});
    std::cout << nnf::relu(v).to_string() << "\n";  // [0, 0, 1, 2]
    std::cout << nnf::exp(v).to_string() << "\n";   // [0.135, 1, 2.718, 7.389]
    std::cout << nnf::tanh(v).to_string() << "\n";  // [-0.964, 0, 0.762, 0.964]
    std::cout << nnf::log(nnf::exp(v)).to_string() << "\n";  // [-2, 0, 1, 2], log undoes exp

    // ---- sum and mean along an axis ----
    std::cout << "--- axis reduction tests ---\n";
    std::cout << grid.sum(0).to_string() << "\n";    // {3}: [5, 7, 9]
    std::cout << grid.sum(1).to_string() << "\n";    // {2}: [6, 15]
    std::cout << grid.mean(0).to_string() << "\n";   // {3}: [2.5, 3.5, 4.5]
    std::cout << grid.mean(1).to_string() << "\n";   // {2}: [2, 5]

    try {
        grid.sum(2);  // grid only has axes 0 and 1
    } catch (const std::invalid_argument& e) {
        std::cout << "caught error: " << e.what() << "\n";
    }

    // ---- broadcasting ----
    std::cout << "--- broadcasting tests ---\n";
    nnf::Tensor bias = nnf::Tensor::from_vector({10, 20, 30}, {3});
    std::cout << (grid + bias).to_string() << "\n";  // {2,3}: [11, 22, 33, 14, 25, 36]
    std::cout << (bias + grid).to_string() << "\n";  // same, order doesn't matter

    nnf::Tensor totals = grid.sum(1).reshape({2, 1});  // {2} -> {2,1}, a column
    nnf::Tensor probs = grid / totals;                 // each row divided by its own total
    std::cout << probs.to_string() << "\n";            // [0.167, 0.333, 0.5, 0.267, 0.333, 0.4]
    std::cout << probs.sum(1).to_string() << "\n";     // [1, 1], each row adds up to 1

    try {
        grid + nnf::Tensor::from_vector({1, 2}, {2});  // 3 and 2 don't fit
    } catch (const std::invalid_argument& e) {
        std::cout << "caught error: " << e.what() << "\n";
    }

    // ---- autograd: tracking ----
    std::cout << "--- autograd tracking tests ---\n";
    nnf::Tensor w = nnf::Tensor::from_vector({1, 2, 3}, {3});
    std::cout << "w tracked: " << w.requires_grad() << "\n";  // 0 (false)
    w.set_requires_grad(true);
    std::cout << "w tracked: " << w.requires_grad() << "\n";  // 1 (true)
    std::cout << w.grad().to_string() << "\n";                // [0, 0, 0]

    try {
        w.grad();  // w was untracked after set_requires_grad(false), so it has no grad
    } catch (const std::invalid_argument& e) {
        std::cout << "caught error: " << e.what() << "\n";
    }

    // ---- autograd: the receipt ----
    std::cout << "--- autograd receipt tests ---\n";
    nnf::Tensor p = nnf::Tensor::from_vector({3}, {1});
    nnf::Tensor q = nnf::Tensor::from_vector({4}, {1});
    p.set_requires_grad(true);
    q.set_requires_grad(true);

    nnf::Tensor prod = p * q;
    std::cout << prod.to_string() << "\n";                           // [12]
    std::cout << "prod made by: " << nnf::op_name(prod.op()) << "\n";  // Mul
    std::cout << "prod parents: " << prod.num_parents() << "\n";     // 2
    std::cout << prod.parent(0).to_string() << "\n";                 // [3], that's p
    std::cout << prod.parent(1).to_string() << "\n";                 // [4], that's q

    nnf::Tensor chain = prod + p;  // the receipt grows: chain <- prod <- p, q
    std::cout << "chain made by: " << nnf::op_name(chain.op()) << "\n";  // Add
    std::cout << chain.parent(0).to_string() << "\n";                  // [12], that's prod

    std::cout << "a + b made by: " << nnf::op_name((a + b).op()) << "\n";  // None, untracked

    // ---- autograd: backward ----
    std::cout << "--- autograd backward tests ---\n";
    chain.backward();  // chain = p * q + p = 15, read the receipt backwards
    std::cout << "p.grad: " << p.grad().to_string() << "\n";       // [5], q + 1, since p was used twice
    std::cout << "q.grad: " << q.grad().to_string() << "\n";       // [3], p
    std::cout << "prod.grad: " << prod.grad().to_string() << "\n"; // [1], prod was added straight into chain

    // ---- autograd: checking blame the slow way ----
    std::cout << "--- gradient check tests ---\n";
    nnf::Tensor p_up = nnf::Tensor::from_vector({3.01f}, {1});    // p nudged up
    nnf::Tensor p_down = nnf::Tensor::from_vector({2.99f}, {1});  // p nudged down
    nnf::Tensor q_plain = nnf::Tensor::from_vector({4}, {1});
    float up = (p_up * q_plain + p_up).sum();        // 15.0501
    float down = (p_down * q_plain + p_down).sum();  // 14.9501
    std::cout << "nudging p gives: " << (up - down) / 0.02f << "\n";  // 5, same as p.grad

    // ---- autograd: sum and mean ----
    std::cout << "--- autograd sum and mean tests ---\n";
    nnf::Tensor wv = nnf::Tensor::from_vector({1, 2, 3}, {3});  // weights
    nnf::Tensor xv = nnf::Tensor::from_vector({4, 5, 6}, {3});  // input data
    wv.set_requires_grad(true);

    nnf::Tensor out = nnf::sum(wv * xv);  // a single neuron: 1×4 + 2×5 + 3×6 = [32]
    std::cout << out.to_string() << "\n";
    out.backward();
    std::cout << "wv.grad: " << wv.grad().to_string() << "\n";  // [4, 5, 6], each weight's blame is its input

    nnf::Tensor mv = nnf::Tensor::from_vector({1, 2, 3}, {3});
    mv.set_requires_grad(true);
    nnf::mean(mv).backward();                                   // mean([1,2,3]) = [2]
    std::cout << "mv.grad: " << mv.grad().to_string() << "\n";  // [0.333, 0.333, 0.333], each counts 1/3

    // ---- autograd: subtraction, division and scalars ----
    std::cout << "--- autograd arithmetic tests ---\n";
    nnf::Tensor pred = nnf::Tensor::from_vector({2.5f, 0, 2}, {3});     // the network's guesses
    nnf::Tensor target = nnf::Tensor::from_vector({3, -0.5f, 2}, {3});  // the right answers
    pred.set_requires_grad(true);

    nnf::Tensor diff = pred - target;           // [-0.5, 0.5, 0]
    nnf::Tensor loss = nnf::mean(diff * diff);  // squared error: (0.25 + 0.25 + 0) / 3 = [0.1667]
    std::cout << "loss: " << loss.to_string() << "\n";
    loss.backward();
    std::cout << "pred.grad: " << pred.grad().to_string() << "\n";  // [-0.333, 0.333, 0]: up, down, leave alone

    nnf::Tensor s = nnf::Tensor::from_vector({2}, {1});
    s.set_requires_grad(true);
    (10.0f / s - s * 3.0f).backward();                        // 10/2 - 2*3 = -1
    std::cout << "s.grad: " << s.grad().to_string() << "\n";  // [-5.5], -10/2² - 3

    // ---- autograd: activation functions ----
    std::cout << "--- autograd activation tests ---\n";
    nnf::Tensor h = nnf::Tensor::from_vector({-1, 0.5f, 2}, {3});
    h.set_requires_grad(true);
    nnf::sum(nnf::relu(h)).backward();
    std::cout << "relu blame: " << h.grad().to_string() << "\n";  // [0, 1, 1], the negative is blocked

    nnf::Tensor e = nnf::Tensor::from_vector({0, 1}, {2});
    e.set_requires_grad(true);
    nnf::sum(nnf::exp(e)).backward();
    std::cout << "exp blame: " << e.grad().to_string() << "\n";   // [1, 2.718], same as exp(e)

    nnf::Tensor l = nnf::Tensor::from_vector({1, 4}, {2});
    l.set_requires_grad(true);
    nnf::sum(nnf::log(l)).backward();
    std::cout << "log blame: " << l.grad().to_string() << "\n";   // [1, 0.25], 1/x

    nnf::Tensor th = nnf::Tensor::from_vector({0, 2}, {2});
    th.set_requires_grad(true);
    nnf::sum(nnf::tanh(th)).backward();
    std::cout << "tanh blame: " << th.grad().to_string() << "\n"; // [1, 0.071], flat once it squashes

    // ---- autograd: matmul and transpose ----
    std::cout << "--- autograd matmul tests ---\n";
    nnf::Tensor xin = nnf::Tensor::from_vector({1, 2}, {1, 2});                    // one example, 2 features
    nnf::Tensor W = nnf::Tensor::from_vector({0.5f, -1, 2, 0.25f, 1, 3}, {2, 3});  // 2 inputs -> 3 outputs
    W.set_requires_grad(true);

    nnf::Tensor layer_out = nnf::matmul(xin, W);  // a tiny layer: [1, 1, 8]
    std::cout << layer_out.to_string() << "\n";
    nnf::sum(layer_out).backward();
    std::cout << "W.grad: " << W.grad().to_string() << "\n";  // [1, 1, 1, 2, 2, 2], each weight's blame is its input feature

    nnf::Tensor tm = nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    tm.set_requires_grad(true);
    nnf::Tensor wts = nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6}, {3, 2});
    nnf::sum(tm.transpose() * wts).backward();
    std::cout << "tm.grad: " << tm.grad().to_string() << "\n";  // [1, 3, 5, 2, 4, 6], wts flipped back to tm's shape

    // ---- autograd: broadcasting ----
    std::cout << "--- autograd broadcasting tests ---\n";
    nnf::Tensor xb = nnf::Tensor::from_vector({1, 2, 3, 4}, {2, 2});  // 2 examples, 2 features
    nnf::Tensor Wb = nnf::Tensor::from_vector({1, 0, 0, 1}, {2, 2});  // weights
    nnf::Tensor bb = nnf::Tensor::from_vector({0.5f, -0.5f}, {2});    // bias, repeated for both examples
    Wb.set_requires_grad(true);
    bb.set_requires_grad(true);

    nnf::sum(nnf::matmul(xb, Wb) + bb).backward();
    std::cout << "bb.grad: " << bb.grad().to_string() << "\n";  // [2, 2], used by both examples, so blame from both
    std::cout << "Wb.grad: " << Wb.grad().to_string() << "\n";  // [4, 4, 6, 6]

    nnf::Tensor gr = nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    gr.set_requires_grad(true);
    nnf::sum(gr.sum(1) * nnf::Tensor::from_vector({1, 10}, {2})).backward();  // row totals, weighted
    std::cout << "gr.grad: " << gr.grad().to_string() << "\n";  // [1, 1, 1, 10, 10, 10], each row gets its total's blame

    // ---- autograd: zero_grad ----
    std::cout << "--- autograd zero_grad tests ---\n";
    nnf::Tensor zg = nnf::Tensor::from_vector({3}, {1});
    zg.set_requires_grad(true);
    (zg * 2.0f).backward();
    (zg * 2.0f).backward();
    std::cout << "after 2 backwards: " << zg.grad().to_string() << "\n";  // [4], blame piled up
    zg.zero_grad();
    std::cout << "after zero_grad: " << zg.grad().to_string() << "\n";    // [0], ready for the next step

    // ---- optimizer ----
    std::cout << "--- optimizer tests ---\n";
    nnf::Tensor ow = nnf::Tensor::from_vector({3}, {1});
    ow.set_requires_grad(true);
    nnf::SGD opt({ow}, 0.1f);

    opt.zero_grad();
    (ow * ow).backward();                                         // blame on w is 2w = 6
    opt.step();                                                   // w = 3 - 0.1 × 6
    std::cout << "w after one step: " << ow.to_string() << "\n";  // [2.4]

    // SGD vs Adam with a tiny blame (0.001): SGD barely moves, Adam takes a full step of about 0.1
    nnf::Tensor sgd_w = nnf::Tensor::from_vector({3}, {1});
    nnf::Tensor adam_w = nnf::Tensor::from_vector({3}, {1});
    sgd_w.set_requires_grad(true);
    adam_w.set_requires_grad(true);
    nnf::SGD sgd_opt({sgd_w}, 0.1f);
    nnf::Adam adam_opt({adam_w}, 0.1f);
    (sgd_w * 0.001f).backward();                                  // blame 0.001
    (adam_w * 0.001f).backward();
    sgd_opt.step();
    adam_opt.step();
    std::cout << "SGD:  " << sgd_w.to_string() << "\n";           // [2.9999], moved 0.0001
    std::cout << "Adam: " << adam_w.to_string() << "\n";          // [2.9], moved 0.1

    // hypergradient: the learning rate learns too. blame that keeps agreeing raises it,
    // then a flipped blame (an overshoot) lowers it
    nnf::Tensor hw = nnf::Tensor::from_vector({3}, {1});
    hw.set_requires_grad(true);
    nnf::Adam hyper_opt({hw}, 0.1f, 0.01f);                       // learning rate 0.1, hyper rate 0.01
    float blames[] = {2, 2, 2, -2};
    for (float g : blames) {
        hyper_opt.zero_grad();
        (hw * g).backward();
        hyper_opt.step();
        std::cout << "blame " << g << " -> learning rate " << hyper_opt.learning_rate() << "\n";  // 0.1, 0.12, 0.14, then down
    }

    // ---- linear layer ----
    std::cout << "--- linear layer tests ---\n";
    nnf::Linear layer(3, 2);                                   // 3 inputs -> 2 outputs
    std::cout << "W: " << layer.weight().to_string() << "\n";  // {3,2}, random, scaled by √(2/3) ≈ 0.82 for 3 inputs
    std::cout << "b: " << layer.bias().to_string() << "\n";    // {2}, zeros
    nnf::Tensor batch = nnf::Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {4, 3});  // 4 examples
    std::cout << layer.forward(batch).to_string() << "\n";     // {4,2}, one row of outputs per example

    // ---- softmax and cross-entropy ----
    std::cout << "--- classification tests ---\n";
    nnf::Tensor logits = nnf::Tensor::from_vector({2, 1, 0.1f, 0.5f, 2.5f, 0.3f}, {2, 3});  // 2 examples, 3 classes
    logits.set_requires_grad(true);
    std::vector<size_t> answers = {0, 1};                                 // right answers: class 0, then class 1

    std::cout << nnf::softmax(logits).to_string() << "\n";                // [0.659, 0.242, 0.099, 0.109, 0.803, 0.089]
    std::vector<size_t> guesses = nnf::argmax(logits);
    std::cout << "guesses: " << guesses[0] << ", " << guesses[1] << "\n";  // 0, 1: both right
    nnf::Tensor ce = nnf::cross_entropy(logits, answers);
    std::cout << "loss: " << ce.to_string() << "\n";                      // about 0.319: fairly confident and right
    ce.backward();
    std::cout << "blame: " << logits.grad().to_string() << "\n";          // (probabilities − one_hot) ÷ 2

    // ---- mnist ----
    std::cout << "--- mnist tests ---\n";
    try {
        nnf::MnistData digits = nnf::load_mnist("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte");
        std::cout << "loaded " << digits.images.shape()[0] << " pictures of "
                  << digits.images.shape()[1] << " pixels\n";            // 10000 pictures of 784 pixels

        //draw the first picture: # where there's ink, . where it's blank
        std::cout << "answer: " << digits.labels[0] << "\n";             // 7
        for (size_t row = 0; row < 28; ++row) {
            for (size_t col = 0; col < 28; ++col) {
                std::cout << (digits.images.data()[row * 28 + col] > 0.5f ? "# " : ". ");
            }
            std::cout << "\n";
        }

        nnf::MnistData few = nnf::batch(digits, 0, 64);
        std::cout << "a batch: " << few.images.shape()[0] << " pictures\n";  // 64

        //data augmentation: the same 7 moved 2 right and 2 down, still clearly a 7
        nnf::MnistData moved = nnf::shift(nnf::batch(digits, 0, 1), 2, 2);
        std::cout << "shifted 2 right, 2 down (answer still " << moved.labels[0] << "):\n";
        for (size_t row = 0; row < 28; ++row) {
            for (size_t col = 0; col < 28; ++col) {
                std::cout << (moved.images.data()[row * 28 + col] > 0.5f ? "# " : ". ");
            }
            std::cout << "\n";
        }
    } catch (const std::runtime_error& e) {
        std::cout << "skipped: " << e.what() << " (run scripts/download_mnist.sh)\n";
    }

    // ---- ecg (MIT-BIH) ----
    std::cout << "--- ecg tests ---\n";
    try {
        nnf::EcgRecord heart = nnf::load_record("data/mitdb/100");
        std::cout << "recording 100: " << heart.leads.size() << " leads, " << heart.rate
                  << " per second, " << heart.leads[0].size() << " measurements each\n";  // 2 leads, 360 per second, 650000
        std::cout << "lead " << heart.lead_names[0] << " starts: " << heart.leads[0][0] << " "
                  << heart.leads[0][1] << " " << heart.leads[0][2] << " mV\n";             // -0.145 -0.145 -0.145
        std::vector<nnf::Label> labels = nnf::load_labels("data/mitdb/100");
        std::cout << labels.size() << " labels, the first ones:";
        for (size_t i = 0; i < 5; ++i) {
            std::cout << " " << labels[i].symbol << "@" << labels[i].sample;              // +@18 N@77 N@370 N@662 N@946
        }
        std::cout << "\n";

        // cut out every beat of recording 208: one row of 270 measurements per beat, and its class
        nnf::BeatData beats = nnf::load_beats("data/mitdb/208");
        size_t counts[5] = {0, 0, 0, 0, 0};
        for (size_t i = 0; i < beats.labels.size(); ++i) {
            counts[beats.labels[i]] += 1;
        }
        std::cout << "recording 208: " << beats.windows.shape()[0] << " beats of " << beats.windows.shape()[1]
                  << " measurements. N " << counts[0] << ", S " << counts[1] << ", V " << counts[2]
                  << ", F " << counts[3] << ", Q " << counts[4] << "\n";

        // draw the first N beat and the first V beat next to each other: 270 measurements -> 45 columns
        size_t first_n = 0, first_v = 0;
        while (beats.labels[first_n] != 0) first_n++;
        while (beats.labels[first_v] != 2) first_v++;
        const float* numbers = beats.windows.data();
        size_t width = beats.windows.shape()[1];
        for (int row = 0; row < 12; ++row) {
            float row_top = 2.0f - row * 0.3f;  // from +2 mV down to -1.6 mV
            float row_bottom = row_top - 0.3f;
            size_t which[2] = {first_n, first_v};
            for (size_t w = 0; w < 2; ++w) {
                for (size_t c = 0; c < 45; ++c) {
                    float low = numbers[which[w] * width + c * 6];
                    float high = low;
                    for (size_t i = 0; i < 6; ++i) {
                        float value = numbers[which[w] * width + c * 6 + i];
                        if (value < low) low = value;
                        if (value > high) high = value;
                    }
                    std::cout << (high >= row_bottom && low <= row_top ? '#' : ' ');
                }
                std::cout << "     ";
            }
            std::cout << "\n";
        }
        std::cout << "a normal beat (N, narrow)                         a V beat (wide, with a deep dip)\n";

        // timing: an S beat looks normal but comes early, then a long pause (patient 220)
        nnf::BeatData timed = nnf::load_beats("data/mitdb/220");
        size_t an_n = 0, an_s = 0;
        while (timed.labels[an_n] != 0) an_n++;
        while (timed.labels[an_s] != 1) an_s++;
        std::cout << "patient 220, gap before and after ÷ usual gap: N beat " << timed.rr.data()[an_n * 2] << ", "
                  << timed.rr.data()[an_n * 2 + 1] << "   S beat " << timed.rr.data()[an_s * 2] << ", "
                  << timed.rr.data()[an_s * 2 + 1] << "\n";   // N about 1, 1; S early, then a long pause

        // live timing, for the monitor: the usual gap is the average of the last 30 gaps, not of the
        // whole recording (which a live monitor can't know yet). nearly the same numbers
        std::vector<nnf::Label> labels_220 = nnf::load_labels("data/mitdb/220");
        std::vector<float> whole_220 = nnf::beat_timing(labels_220);
        std::vector<float> live_220 = nnf::live_timing(labels_220, 30);
        size_t first_a = 0;
        while (labels_220[first_a].symbol != 'A') first_a++;
        std::cout << "patient 220's first S beat, whole-recording timing: " << whole_220[first_a * 2] << ", "
                  << whole_220[first_a * 2 + 1] << "   live timing: " << live_220[first_a * 2] << ", "
                  << live_220[first_a * 2 + 1] << "\n";

        // finding the beats ourselves (find_beats): record 100's first 10 seconds, ours vs the doctors'
        std::vector<size_t> our_beats = nnf::find_beats(heart.leads[0], heart.rate);
        std::vector<nnf::Label> labels_100 = nnf::load_labels("data/mitdb/100");
        std::cout << "record 100, first 10 s, beats we found:     ";
        for (size_t i = 0; i < our_beats.size() && our_beats[i] < 3600; ++i) {
            std::cout << " " << our_beats[i];
        }
        std::cout << "\nrecord 100, first 10 s, the doctors' beats: ";
        for (size_t i = 0; i < labels_100.size() && labels_100[i].sample < 3600; ++i) {
            if (nnf::aami_class(labels_100[i].symbol) >= 0)
                std::cout << " " << labels_100[i].sample;
        }
        std::cout << "\n";

        // AFib: the last 30 gaps, ÷ their average. steady in 220, all over the place in 201's AFib
        nnf::BeatData afib_patient = nnf::load_beats("data/mitdb/201");
        std::cout << "last 8 gaps before a beat, patient 220 (steady):";
        for (size_t k = 22; k < 30; ++k) {
            std::cout << " " << std::setprecision(2) << timed.recent.data()[200 * 30 + k];
        }
        std::cout << "\nlast 8 gaps before a beat, patient 201 (AFib):  ";
        for (size_t k = 22; k < 30; ++k) {
            std::cout << " " << std::setprecision(2) << afib_patient.recent.data()[200 * 30 + k];
        }
        std::cout << std::setprecision(6) << "\n";

        // several patients joined into one table (train_ecg does this for all 22 training patients)
        nnf::BeatData two_patients = nnf::load_patients("data/mitdb", {"101", "106"});
        std::cout << "patients 101 and 106: " << two_patients.labels.size() << " beats\n";
        nnf::BeatData first_ten = nnf::batch(nnf::shuffle(two_patients, 1), 0, 10);   // mixed up, then the first 10
        std::cout << "10 shuffled classes:";
        for (size_t i = 0; i < 10; ++i) {
            std::cout << " " << "NSVFQ"[first_ten.labels[i]];
        }
        std::cout << "\n";
    } catch (const std::runtime_error& e) {
        std::cout << "skipped: " << e.what() << " (run scripts/download_mitdb.sh)\n";
    }

    // ---- convolution ----
    std::cout << "--- convolution tests ---\n";
    nnf::Tensor picture = nnf::Tensor::from_vector({1, 2, 0, 0,
                                                    3, 4, 0, 0,
                                                    0, 0, 5, 6,
                                                    0, 0, 7, 8}, {1, 1, 4, 4});  // one 4 × 4 picture, 1 channel
    nnf::Tensor filter = nnf::Tensor::from_vector({1, 0, 0, 1}, {1, 1, 2, 2});   // one 2 × 2 filter
    filter.set_requires_grad(true);
    nnf::Tensor no_bias = nnf::Tensor::zeros({1});                // one bias per filter, 0 here
    nnf::Tensor maps = nnf::conv2d(picture, filter, no_bias);
    std::cout << maps.to_string() << "\n";                        // {1,1,3,3}: [5, 2, 0, 3, 9, 6, 0, 7, 13]
    nnf::Tensor filter_bias = nnf::Tensor::from_vector({10}, {1});
    std::cout << nnf::conv2d(picture, filter, filter_bias).to_string() << "\n";  // the same + 10: [15, 12, 10, 13, 19, 16, 10, 17, 23]
    nnf::Tensor pooled = nnf::max_pool2d(nnf::Tensor::from_vector({1, 3, 2, 0, 5, 2, 1, 4, 0, 7, 9, 1, 6, 1, 3, 2}, {1, 1, 4, 4}));
    std::cout << pooled.to_string() << "\n";                      // {1,1,2,2}: [5, 4, 7, 9], biggest of each 2 × 2 block
    nnf::sum(maps).backward();
    std::cout << "filter blame: " << filter.grad().to_string() << "\n";  // each filter number's blame = sum of the pixels it touched

    // channels: a filter in a second conv layer reads every stroke map at once and adds them up
    // H = horizontal strokes, V = vertical strokes of a "7"; the filter wants H at its top-left AND V down its right
    nnf::Tensor strokes = nnf::Tensor::from_vector({1, 1, 0, 0, 0, 0, 0, 0, 0,      // H map
                                                    0, 0, 1, 0, 0, 1, 0, 0, 0},     // V map
                                                   {1, 2, 3, 3});
    nnf::Tensor corner = nnf::Tensor::from_vector({1, 0, 0, 0,     // grid for H
                                                   0, 1, 0, 1},    // grid for V
                                                  {1, 2, 2, 2});
    nnf::Tensor need_both = nnf::Tensor::from_vector({-2}, {1});   // one stroke alone isn't enough
    std::cout << nnf::relu(nnf::conv2d(strokes, corner, need_both)).to_string() << "\n";  // [0, 1, 0, 0]: the corner of the 7

    // 1-D convolution: the same, sliding along time only (for heartbeats)
    // the filter [-1 -1 4 -1 -1] is big where the middle sticks out above its neighbours
    nnf::Tensor tiny_beat = nnf::Tensor::from_vector({0, 0.1f, 0.2f, 1.5f, 0.3f, 0.1f, 0}, {1, 1, 7});  // 1 signal, 1 lead, 7 long
    nnf::Tensor spike_filter = nnf::Tensor::from_vector({-1, -1, 4, -1, -1}, {1, 1, 5});               // 1 filter, 5 long
    std::cout << nnf::conv1d(tiny_beat, spike_filter, nnf::Tensor::zeros({1})).to_string() << "\n";  // [-1.1, 5.3, -0.6]: the spike is at position 1
    std::cout << nnf::max_pool1d(nnf::Tensor::from_vector({1, 3, 2, 0, 5, 4}, {1, 1, 6})).to_string() << "\n";  // [3, 2, 5], bigger of each pair

    // ---- saving and loading weights ----
    std::cout << "--- save and load tests ---\n";
    nnf::Linear trained(3, 2, 1);
    nnf::Linear fresh(3, 2, 2);                                   // different random weights
    std::cout << trained.forward(batch).to_string() << "\n";
    std::cout << fresh.forward(batch).to_string() << "\n";        // different outputs

    nnf::save_parameters(trained.parameters(), "demo_weights.txt");
    nnf::load_parameters(fresh.parameters(), "demo_weights.txt");
    std::cout << fresh.forward(batch).to_string() << "\n";        // now the same as trained's
    std::remove("demo_weights.txt");                              // tidy up the file

    // Ask for a position that doesn't exist
    try {
        t.at({5, 0});
    } catch (const std::out_of_range& e) {
        std::cout << "caught error: " << e.what() << "\n";
    }

    try {
        nnf::Tensor::from_vector({1, 2, 3}, {2, 2});
    } catch (const std::invalid_argument& e) {
        std::cout << "caught error: " << e.what() << "\n";
    }

}

