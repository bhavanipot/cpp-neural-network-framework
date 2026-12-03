// Tests for reading MNIST files.
// Run with: cmake --build build && ctest --test-dir build --output-on-failure

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "test_helpers.h"  //fail, check_number, check_tensor, report
#include "nnf/mnist.h"

//write a 4-byte number biggest part first, the way MNIST headers store it
static void write_number(std::ofstream& file, size_t n) {
    file.put(static_cast<char>(n / 16777216 % 256));
    file.put(static_cast<char>(n / 65536 % 256));
    file.put(static_cast<char>(n / 256 % 256));
    file.put(static_cast<char>(n % 256));
}

//write a tiny MNIST pair of files: 2 pictures of 2 × 2 pixels, answers 3 and 7
static void write_tiny_mnist(const std::string& images_path, const std::string& labels_path) {
    std::ofstream images(images_path, std::ios::binary);
    write_number(images, 2051);  //"I'm a pictures file"
    write_number(images, 2);     //2 pictures
    write_number(images, 2);     //2 rows
    write_number(images, 2);     //2 columns
    unsigned char pixels[] = {0, 255, 51, 102,   //first picture
                              255, 0, 0, 255};   //second picture
    for (unsigned char p : pixels) {
        images.put(static_cast<char>(p));
    }

    std::ofstream labels(labels_path, std::ios::binary);
    write_number(labels, 2049);  //"I'm an answers file"
    write_number(labels, 2);     //2 answers
    labels.put(3);
    labels.put(7);
}

static void test_load_mnist() {
    write_tiny_mnist("tiny-images", "tiny-labels");
    nnf::MnistData data = nnf::load_mnist("tiny-images", "tiny-labels");

    //pixels scaled from 0-255 to 0-1: 255 -> 1, 51 -> 0.2, 102 -> 0.4
    check_tensor("mnist pictures", data.images, {2, 4}, {0, 1, 0.2f, 0.4f, 1, 0, 0, 1});
    check_number("mnist answers count", data.labels.size(), 2.0f);
    check_number("mnist answer 0", data.labels[0], 3.0f);
    check_number("mnist answer 1", data.labels[1], 7.0f);
}

static void test_batch() {
    write_tiny_mnist("tiny-images", "tiny-labels");
    nnf::MnistData data = nnf::load_mnist("tiny-images", "tiny-labels");

    nnf::MnistData first = nnf::batch(data, 0, 1);
    check_tensor("first batch", first.images, {1, 4}, {0, 1, 0.2f, 0.4f});
    check_number("first batch answer", first.labels[0], 3.0f);

    //asking for 5 from picture 1 only gives the 1 picture that's left
    nnf::MnistData last = nnf::batch(data, 1, 5);
    check_tensor("last batch", last.images, {1, 4}, {1, 0, 0, 1});
    check_number("last batch answer", last.labels[0], 7.0f);
}

static void test_bad_files() {
    //a file that doesn't exist
    try {
        nnf::load_mnist("no-such-file", "no-such-file");
        fail("load_mnist with a missing file should throw");
    } catch (const std::runtime_error&) {}

    //answers passed as pictures: the magic number is 2049, not 2051
    write_tiny_mnist("tiny-images", "tiny-labels");
    try {
        nnf::load_mnist("tiny-labels", "tiny-labels");
        fail("load_mnist with the wrong kind of file should throw");
    } catch (const std::runtime_error&) {}
}

static void test_shuffle() {
    //5 one-pixel pictures; each pixel equals its answer, so we can see they stay paired
    nnf::MnistData data{Tensor::from_vector({0, 1, 2, 3, 4}, {5, 1}), {0, 1, 2, 3, 4}};
    nnf::MnistData mixed = nnf::shuffle(data, 1);

    //every picture still has its own answer
    float answer_total = 0.0f;
    bool moved = false;
    for (size_t i = 0; i < 5; ++i) {
        check_number("shuffled picture keeps its answer", mixed.images.data()[i], mixed.labels[i]);
        answer_total += mixed.labels[i];
        if (mixed.labels[i] != i)
            moved = true;
    }

    //nothing lost or doubled: the answers still add up to 0 + 1 + 2 + 3 + 4 = 10
    check_number("shuffle keeps every picture", answer_total, 10.0f);

    //the order actually changed
    if (!moved)
        fail("shuffle should change the order");

    //the same seed gives the same order again
    nnf::MnistData again = nnf::shuffle(data, 1);
    for (size_t i = 0; i < 5; ++i) {
        check_number("same seed, same order", again.labels[i], mixed.labels[i]);
    }
}

static void test_shift() {
    //one 3 × 3 picture: [1 2 3 / 4 5 6 / 7 8 9], answer 5
    nnf::MnistData data{Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 9}), {5}};

    //right by 1: every number moves one column right, the left column becomes 0
    check_tensor("shift right 1", nnf::shift(data, 1, 0).images, {1, 9}, {0, 1, 2, 0, 4, 5, 0, 7, 8});

    //up by 1: every number moves one row up, the bottom row becomes 0
    check_tensor("shift up 1", nnf::shift(data, 0, -1).images, {1, 9}, {4, 5, 6, 7, 8, 9, 0, 0, 0});

    //right 1 and down 1 together
    check_tensor("shift right 1, down 1", nnf::shift(data, 1, 1).images, {1, 9}, {0, 0, 0, 0, 1, 2, 0, 4, 5});

    //no shift: unchanged
    check_tensor("shift 0, 0", nnf::shift(data, 0, 0).images, {1, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 9});

    //the answer stays the same
    check_number("shift keeps the answer", nnf::shift(data, 1, 0).labels[0], 5.0f);

    //pictures that aren't square can't be shifted
    try {
        nnf::shift(nnf::MnistData{Tensor::zeros({1, 10}), {0}}, 1, 0);
        fail("shift with 10-pixel pictures should throw");
    } catch (const std::invalid_argument&) {}
}

static void test_augment() {
    //20 copies of [1 2 3 / 4 5 6 / 7 8 9], answers 0 to 19
    std::vector<float> pixels;
    std::vector<size_t> answers;
    for (size_t i = 0; i < 20; ++i) {
        for (int p = 1; p <= 9; ++p) {
            pixels.push_back(static_cast<float>(p));
        }
        answers.push_back(i);
    }
    nnf::MnistData data{Tensor::from_vector(pixels, {20, 9}), answers};
    nnf::MnistData moved = nnf::augment(data, 1, 7);

    //every answer stays with its picture, in the same order
    for (size_t i = 0; i < 20; ++i) {
        check_number("augment keeps the answers", moved.labels[i], static_cast<float>(i));
    }

    //the middle pixel (5) moves somewhere, so different pictures get different shifts:
    //count how many pictures were moved at all (with 9 possible shifts, almost all of 20 should be)
    size_t changed = 0;
    for (size_t i = 0; i < 20; ++i) {
        if (moved.images.data()[i * 9 + 4] != 5.0f)
            ++changed;
    }
    if (changed == 0)
        fail("augment should move the pictures");

    //each picture is one of the 9 possible shifts of the original (nothing else)
    for (size_t i = 0; i < 20; ++i) {
        bool found = false;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                nnf::MnistData one{Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 9}), {0}};
                nnf::MnistData expected = nnf::shift(one, dx, dy);
                bool same = true;
                for (size_t p = 0; p < 9; ++p) {
                    if (moved.images.data()[i * 9 + p] != expected.images.data()[p])
                        same = false;
                }
                if (same)
                    found = true;
            }
        }
        if (!found)
            fail("augment should only shift pictures, nothing else");
    }

    //the same seed gives the same shifts; a different seed gives different ones
    nnf::MnistData again = nnf::augment(data, 1, 7);
    nnf::MnistData other = nnf::augment(data, 1, 8);
    bool all_same = true;
    bool any_different = false;
    for (size_t i = 0; i < 20 * 9; ++i) {
        if (again.images.data()[i] != moved.images.data()[i])
            all_same = false;
        if (other.images.data()[i] != moved.images.data()[i])
            any_different = true;
    }
    if (!all_same)
        fail("augment with the same seed should give the same shifts");
    if (!any_different)
        fail("augment with a different seed should give different shifts");
}

int main() {
    test_load_mnist();
    test_batch();
    test_bad_files();
    test_shuffle();
    test_shift();
    test_augment();
    return report();
}
