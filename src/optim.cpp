// Optimizers: they hold the list of weights and nudge them all after each backward().

#include "nnf/optim.h"
#include <cmath> //for pow and sqrt in Adam
#include <stdexcept>

namespace nnf {

// remember the weights and the learning rate
SGD::SGD(const std::vector<Tensor>& params, float learning_rate)
    : params_(params), learning_rate_(learning_rate) {

    //every weight needs a blame box, or step() would have nothing to read
    for (const Tensor& p : params_) {
        if (!p.requires_grad())
            throw std::invalid_argument("SGD: every weight must be tracked (set_requires_grad(true))");
    }
}

// clear the blame on every weight, ready for the next step
void SGD::zero_grad() {
    for (Tensor& p : params_) {
        p.zero_grad();
    }
}

// nudge every weight against its blame: w -= learning_rate × blame
//changes the numbers in place, so no receipt is written
void SGD::step() {
    for (Tensor& p : params_) {
        Tensor blame = p.grad();

        //look up where the numbers live once, before the loop: asking p.data() inside the
        //loop repeats the lookup every time and stops the compiler using SIMD (about 12x slower)
        float* weights = p.data();
        const float* blame_nums = blame.data();
        size_t count = p.numel();

        for (size_t i = 0; i < count; ++i) {
            weights[i] -= learning_rate_ * blame_nums[i];
        }
    }
}

// remember the weights and the learning rates, and start every m, v and last direction at 0
Adam::Adam(const std::vector<Tensor>& params, float learning_rate, float hyper_rate)
    : params_(params), learning_rate_(learning_rate), hyper_rate_(hyper_rate) {

    for (const Tensor& p : params_) {
        //every weight needs a blame box, or step() would have nothing to read
        if (!p.requires_grad())
            throw std::invalid_argument("Adam: every weight must be tracked (set_requires_grad(true))");

        //one m and one v for every number in this weight
        m_.push_back(std::vector<float>(p.numel(), 0.0f));
        v_.push_back(std::vector<float>(p.numel(), 0.0f));
        last_dir_.push_back(std::vector<float>(p.numel(), 0.0f));
    }
}

// clear the blame on every weight, ready for the next step
//(m and v are kept: they are the memory of earlier steps)
void Adam::zero_grad() {
    for (Tensor& p : params_) {
        p.zero_grad();
    }
}

// for every number:
//   m = 0.9 × m + 0.1 × blame          the usual direction
//   v = 0.999 × v + 0.001 × blame²     the usual size, squared
//   weight -= learning_rate × m̂ / (√v̂ + ε)
//m̂ and v̂ are m and v with the warm-up correction: m and v start at 0, so for the first
//steps they are too small; dividing by (1 - 0.9ᵗ) and (1 - 0.999ᵗ) fixes that exactly,
//and fades to dividing by 1 as t grows
void Adam::step() {
    //hypergradient: does the blame now agree with the last step's direction?
    //agreement = blame × last direction, added up over every number of every weight
    //positive (agree): the last steps were too timid, so raise the learning rate
    //negative (disagree): they overshot, so lower it
    //(this is gradient descent on the learning rate: -agreement is the learning rate's blame)
    if (hyper_rate_ > 0.0f) {
        float agreement = 0.0f;
        for (size_t n = 0; n < params_.size(); ++n) {
            Tensor blame = params_[n].grad();
            const float* blame_nums = blame.data();
            const float* last = last_dir_[n].data();
            size_t count = params_[n].numel();
            for (size_t i = 0; i < count; ++i) {
                agreement += blame_nums[i] * last[i];
            }
        }
        learning_rate_ += hyper_rate_ * agreement;

        //a negative learning rate would walk uphill (not in the paper, a safety stop)
        if (learning_rate_ < 0.0f)
            learning_rate_ = 0.0f;
    }

    t_ += 1;
    float fix1 = 1.0f - std::pow(beta1_, static_cast<float>(t_));
    float fix2 = 1.0f - std::pow(beta2_, static_cast<float>(t_));

    for (size_t n = 0; n < params_.size(); ++n) {
        Tensor blame = params_[n].grad();

        //look up where the numbers live once, before the loop (as in SGD::step)
        float* weights = params_[n].data();
        const float* blame_nums = blame.data();
        float* m = m_[n].data();
        float* v = v_[n].data();
        float* last = last_dir_[n].data();
        size_t count = params_[n].numel();

        for (size_t i = 0; i < count; ++i) {
            m[i] = beta1_ * m[i] + (1.0f - beta1_) * blame_nums[i];
            v[i] = beta2_ * v[i] + (1.0f - beta2_) * blame_nums[i] * blame_nums[i];
            float m_hat = m[i] / fix1;
            float v_hat = v[i] / fix2;
            float direction = m_hat / (std::sqrt(v_hat) + epsilon_);  //about ±1
            weights[i] -= learning_rate_ * direction;
            last[i] = direction;  //kept for next step's hypergradient check
        }
    }
}

}  // namespace nnf
