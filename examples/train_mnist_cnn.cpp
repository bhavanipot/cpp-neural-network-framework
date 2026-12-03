// Read handwritten digits with a convolutional network (CNN).
// Small filters slide over each picture to find strokes and curves wherever they are,
// which gets past the ~98% limit of train_mnist's fully connected network.
// A second conv layer then combines those strokes into shapes (corners, loops, crossings).
// Download the data first: sh scripts/download_mnist.sh
// Build in Release so it runs fast:
//   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build && ./build/train_mnist_cnn

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "nnf/tensor.h"
#include "nnf/layers.h"
#include "nnf/losses.h"
#include "nnf/mnist.h"
#include "nnf/optim.h"
#include "nnf/save.h"

// picture -> conv 1 (strokes) -> relu -> pool -> conv 2 (shapes) -> relu -> pool -> 10 scores
struct MnistCNN {
    nnf::Conv2d conv1{1, 16, 5, 1};          //16 stroke detectors: {batch, 1, 28, 28} -> {batch, 16, 24, 24}
    nnf::Conv2d conv2{16, 32, 5, 2};         //32 shape detectors, each reading all 16 stroke maps:
                                             //{batch, 16, 12, 12} -> {batch, 32, 8, 8}
    nnf::Linear output{32 * 4 * 4, 10, 3};   //after pooling to 4 × 4, combine every shape map into 10 scores

    nnf::Tensor forward(const nnf::Tensor& x) const {
        size_t batch = x.shape()[0];
        nnf::Tensor pictures = x.reshape({batch, 1, 28, 28});                           //back into squares, 1 channel
        nnf::Tensor strokes = nnf::max_pool2d(nnf::relu(conv1.forward(pictures)));     //{batch, 16, 12, 12}
        nnf::Tensor shapes = nnf::max_pool2d(nnf::relu(conv2.forward(strokes)));       //{batch, 32, 4, 4}
        return output.forward(shapes.reshape({batch, 32 * 4 * 4}));                     //flatten, then 10 scores
    }

    //every weight from all three layers, for the optimizer
    std::vector<nnf::Tensor> parameters() const {
        std::vector<nnf::Tensor> params = conv1.parameters();
        for (const nnf::Tensor& p : conv2.parameters()) {
            params.push_back(p);
        }
        for (const nnf::Tensor& p : output.parameters()) {
            params.push_back(p);
        }
        return params;
    }
};

//fraction of pictures where the guess (the highest score) is the right digit
//checked 1,000 at a time: all 10,000 at once would need hundreds of MB for the conv maps
static float accuracy(const MnistCNN& net, const nnf::MnistData& data) {
    size_t correct = 0;
    for (size_t start = 0; start < data.labels.size(); start += 1000) {
        nnf::MnistData part = nnf::batch(data, start, 1000);
        std::vector<size_t> guesses = nnf::argmax(net.forward(part.images));
        for (size_t i = 0; i < guesses.size(); ++i) {
            if (guesses[i] == part.labels[i])
                ++correct;
        }
    }
    return static_cast<float>(correct) / static_cast<float>(data.labels.size());
}

int main() {
    try {
        //three separate sets of pictures:
        //  training:   55,000 to learn from
        //  validation:  5,000 taken out of the training file, never learned from; used to make
        //               decisions (how many epochs, which optimizer, ...) by looking at its score
        //  test:       10,000 from a separate file, written by different people; checked only
        //               once, at the very end, so that score stays an honest exam
        //(choosing whatever scores best on the test set would make the test score a bit too optimistic)
        nnf::MnistData all_train = nnf::load_mnist("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte");
        nnf::MnistData test = nnf::load_mnist("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte");

        //mix them up once (always the same way, seed 0) so both parts get a fair mix of every digit
        nnf::MnistData mixed = nnf::shuffle(all_train, 0);
        nnf::MnistData train = nnf::batch(mixed, 0, 55000);           //pictures 0 to 54,999
        nnf::MnistData validation = nnf::batch(mixed, 55000, 5000);   //pictures 55,000 to 59,999

        MnistCNN net;
        //Adam: every weight gets its own step size, so it learns more in fewer epochs than SGD
        //(0.001 is the usual learning rate for Adam: each weight moves about this much per step)
        //the learning rate is controlled in two phases:
        //  1. halve it after every epoch: big steps learn fast, smaller steps settle instead of hopping
        //  2. once it reaches switch_point, the hypergradient takes over and it learns its own rate
        float learning_rate = 0.001f;
        float switch_point = 0.00025f;
        bool learning_its_own_rate = false;
        nnf::Adam opt(net.parameters(), learning_rate);  //hypergradient off at first
        size_t batch_size = 64;

        //before training: guessing at random, so about 1 in 10 right
        std::cout << "before training: validation accuracy " << accuracy(net, validation) << "\n";

        for (int epoch = 1; epoch <= 5; ++epoch) {
            //time each epoch, to see how fast training is
            std::chrono::steady_clock::time_point epoch_start = std::chrono::steady_clock::now();

            //a new random order each epoch, so the batches are different every time,
            //and every picture moved by up to 2 pixels (data augmentation), so the network never
            //sees exactly the same picture twice and has to learn shapes, not pixel positions
            //(the test pictures are never moved)
            nnf::MnistData shuffled = nnf::augment(nnf::shuffle(train, epoch), 2, epoch);

            //one epoch = one pass through all 55,000 training pictures, 64 at a time
            for (size_t start = 0; start < train.labels.size(); start += batch_size) {
                nnf::MnistData b = nnf::batch(shuffled, start, batch_size);

                opt.zero_grad();
                nnf::Tensor loss = nnf::cross_entropy(net.forward(b.images), b.labels);
                loss.backward();
                opt.step();

                if (start == 0)
                    std::cout << "epoch " << epoch << ": loss " << loss.sum() << "\n";
            }

            std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - epoch_start;

            //after each pass, check on the 5,000 validation pictures it never learns from
            //(this is the score to look at when deciding what to change)
            std::cout << "after epoch " << epoch << ": validation accuracy " << accuracy(net, validation)
                      << " (" << seconds.count() << " seconds, learning rate " << opt.learning_rate() << ")\n";

            if (!learning_its_own_rate) {
                //phase 1: halve the learning rate for the next epoch
                learning_rate = learning_rate * 0.5f;
                opt.set_learning_rate(learning_rate);

                //phase 2: once it's small enough, let it learn its own rate from here
                if (learning_rate <= switch_point) {
                    opt.set_hyper_rate(1e-7f);
                    learning_its_own_rate = true;
                    std::cout << "the learning rate now learns by itself (hypergradient on)\n";
                }
            }
        }

        //the final exam: the 10,000 test pictures, checked only once, after all the decisions are made
        std::cout << "final test accuracy " << accuracy(net, test) << "\n";

        //keep what it learned (a separate file from train_mnist's weights)
        nnf::save_parameters(net.parameters(), "data/mnist_cnn_weights.txt");
        std::cout << "saved the weights to data/mnist_cnn_weights.txt\n";
    } catch (const std::runtime_error& e) {
        std::cout << e.what() << " (run scripts/download_mnist.sh first)\n";
    }
}
