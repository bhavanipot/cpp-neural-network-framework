#pragma once
#include <vector>
#include "nnf/tensor.h"

namespace nnf {

// Stochastic gradient descent: nudges every weight against its blame.
//usage each training step: zero_grad(), then loss.backward(), then step()
class SGD {
public:
    SGD(const std::vector<Tensor>& params, float learning_rate); //the weights to look after
    void zero_grad(); //clear the blame on every weight
    void step();      //nudge every weight: w -= learning_rate × blame

private:
    std::vector<Tensor> params_;  //the weights it looks after
    float learning_rate_;         //how big each nudge is
};

// Adam: like SGD, but every weight gets its own step size.
//keeps two running averages for every number: m (the blame's usual direction) and
//v (the blame's usual size, squared), then steps by learning_rate × m / √v.
//m / √v is about ±1 whatever size the blame is, so every weight moves about learning_rate:
//weights in flat directions (tiny blame) no longer crawl, and zigzags cancel out in m
//(Kingma and Ba, 2014)
class Adam {
public:
    Adam(const std::vector<Tensor>& params, float learning_rate = 0.001f); //the weights to look after
    void zero_grad(); //clear the blame on every weight
    void step();      //update m and v, then nudge every weight by learning_rate × m / √v

private:
    std::vector<Tensor> params_;         //the weights it looks after
    float learning_rate_;                //about how far each weight moves per step
    float beta1_ = 0.9f;                 //how much of the old m to keep (averages about the last 10 blames)
    float beta2_ = 0.999f;               //how much of the old v to keep (averages about the last 1,000)
    float epsilon_ = 1e-8f;              //stops dividing by 0 when v is 0
    int t_ = 0;                          //how many steps so far, for the warm-up correction
    std::vector<std::vector<float>> m_;  //m for every number of every weight, starts at 0
    std::vector<std::vector<float>> v_;  //v for every number of every weight, starts at 0
};

}  // namespace nnf
