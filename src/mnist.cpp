#include <algorithm>   //std::min, std::shuffle
#include <fstream>     //std::ifstream
#include <random>      //std::mt19937
#include <stdexcept>   //std::runtime_error
#include "nnf/mnist.h"

//mnist is a dataset of handwritten digits, used for training and testing neural networks

namespace nnf {

//read a 4-byte number stored biggest part first, as the MNIST headers are
//bytes 0, 0, 39, 16 -> 39 × 256 + 16 = 10000
static size_t read_number(std::ifstream& file) {
    unsigned char bytes[4] = {0, 0, 0, 0};
    file.read(reinterpret_cast<char*>(bytes), 4);
    return bytes[0] * 16777216u + bytes[1] * 65536u + bytes[2] * 256u + bytes[3];
}

// read an MNIST pictures file and its answers file
MnistData load_mnist(const std::string& images_path, const std::string& labels_path) {
    std::ifstream images_file(images_path, std::ios::binary);
    std::ifstream labels_file(labels_path, std::ios::binary);
    if (!images_file || !labels_file)
        throw std::runtime_error("load_mnist: can't open " + images_path + " or " + labels_path);

    //pictures header: 2051, how many, rows, columns
    if (read_number(images_file) != 2051)
        throw std::runtime_error("load_mnist: " + images_path + " is not an MNIST pictures file");
    size_t count = read_number(images_file);
    size_t rows = read_number(images_file);
    size_t cols = read_number(images_file);

    //answers header: 2049, how many (must match the pictures)
    if (read_number(labels_file) != 2049)
        throw std::runtime_error("load_mnist: " + labels_path + " is not an MNIST answers file");
    if (read_number(labels_file) != count)
        throw std::runtime_error("load_mnist: different number of pictures and answers");

    //the rest of each file: one byte per pixel, one byte per answer
    std::vector<unsigned char> pixels(count * rows * cols);
    std::vector<unsigned char> answers(count);
    images_file.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    labels_file.read(reinterpret_cast<char*>(answers.data()), static_cast<std::streamsize>(answers.size()));
    if (!images_file || !labels_file)
        throw std::runtime_error("load_mnist: file is shorter than its header says");

    //pixels from 0-255 down to 0-1, so the network starts with small numbers
    std::vector<float> scaled(pixels.size());
    for (size_t i = 0; i < pixels.size(); ++i) {
        scaled[i] = pixels[i] / 255.0f;
    }

    std::vector<size_t> labels(count);
    for (size_t i = 0; i < count; ++i) {
        labels[i] = answers[i];
    }

    return MnistData{Tensor::from_vector(scaled, {count, rows * cols}), labels};
}

// pictures start, start + 1, ... as a smaller set (the last batch may be shorter)
//batch(train, 128, 64) = pictures 128 to 191
MnistData batch(const MnistData& data, size_t start, size_t count) {
    size_t pixels = data.images.shape()[1];
    size_t end = std::min(start + count, data.labels.size());

    std::vector<float> images;
    std::vector<size_t> labels;
    for (size_t row = start; row < end; ++row) {
        for (size_t p = 0; p < pixels; ++p) {
            images.push_back(data.images.data()[row * pixels + p]);
        }
        labels.push_back(data.labels[row]);
    }

    return MnistData{Tensor::from_vector(images, {end - start, pixels}), labels};
}

// the same pictures and answers in a random order
//order {0, 1, 2, 3, 4} might become {3, 0, 4, 1, 2}: new picture 0 is old picture 3, and so on
MnistData shuffle(const MnistData& data, unsigned seed) {
    size_t count = data.labels.size();
    size_t pixels = data.images.shape()[1];

    //the new order: start with 0, 1, 2, ... then mix it up
    std::vector<size_t> order(count);
    for (size_t i = 0; i < count; ++i) {
        order[i] = i;
    }
    std::mt19937 generator(seed);
    std::shuffle(order.begin(), order.end(), generator);

    //copy each picture and its answer to their new place, together
    std::vector<float> images(count * pixels);
    std::vector<size_t> labels(count);
    const float* old_images = data.images.data();
    for (size_t i = 0; i < count; ++i) {
        size_t from = order[i];
        for (size_t p = 0; p < pixels; ++p) {
            images[i * pixels + p] = old_images[from * pixels + p];
        }
        labels[i] = data.labels[from];
    }

    return MnistData{Tensor::from_vector(images, {count, pixels}), labels};
}

//how many pixels across a square picture is: 784 -> 28 (throws if the pictures aren't square)
static int side_of(const MnistData& data) {
    size_t pixels = data.images.shape()[1];
    size_t side = 0;
    while ((side + 1) * (side + 1) <= pixels) {
        ++side;
    }
    if (side * side != pixels)
        throw std::invalid_argument("shift: pictures must be square (e.g. 784 = 28 × 28)");
    return static_cast<int>(side);
}

//copy one side × side picture moved right by dx and down by dy:
//new[row][col] = old[row - dy][col - dx], or 0 where that falls outside the picture
//[1 2 3 / 4 5 6 / 7 8 9] moved right by 1 -> [0 1 2 / 0 4 5 / 0 7 8]
static void shift_picture(const float* old_pixels, float* new_pixels, int side, int dx, int dy) {
    for (int row = 0; row < side; ++row) {
        for (int col = 0; col < side; ++col) {
            int from_row = row - dy;
            int from_col = col - dx;
            if (from_row >= 0 && from_row < side && from_col >= 0 && from_col < side)
                new_pixels[row * side + col] = old_pixels[from_row * side + from_col];
            else
                new_pixels[row * side + col] = 0.0f;  //the empty edge
        }
    }
}

// move every picture by the same amount
MnistData shift(const MnistData& data, int dx, int dy) {
    int side = side_of(data);
    size_t count = data.labels.size();
    size_t pixels = data.images.shape()[1];

    std::vector<float> images(count * pixels);
    const float* old_images = data.images.data();
    for (size_t i = 0; i < count; ++i) {
        shift_picture(old_images + i * pixels, images.data() + i * pixels, side, dx, dy);
    }

    return MnistData{Tensor::from_vector(images, {count, pixels}), data.labels};
}

// move each picture by its own random amount (MNIST digits have about 4 blank pixels
// around them, so a shift of up to 2 never cuts off any ink)
MnistData augment(const MnistData& data, int max_shift, unsigned seed) {
    int side = side_of(data);
    size_t count = data.labels.size();
    size_t pixels = data.images.shape()[1];

    //random whole numbers from -max_shift to +max_shift, e.g. -2, -1, 0, 1, 2
    std::mt19937 generator(seed);
    std::uniform_int_distribution<int> amount(-max_shift, max_shift);

    std::vector<float> images(count * pixels);
    const float* old_images = data.images.data();
    for (size_t i = 0; i < count; ++i) {
        int dx = amount(generator);
        int dy = amount(generator);
        shift_picture(old_images + i * pixels, images.data() + i * pixels, side, dx, dy);
    }

    return MnistData{Tensor::from_vector(images, {count, pixels}), data.labels};
}

}  // namespace nnf
