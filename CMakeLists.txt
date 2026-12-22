cmake_minimum_required(VERSION 3.20)
project(cpp_neural_network_framework LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)

add_library(nnf src/tensor.cpp src/optim.cpp src/layers.cpp src/losses.cpp src/mnist.cpp src/save.cpp src/ecg.cpp)
target_include_directories(nnf PUBLIC include)

# matmul splits big multiplies across cores with std::thread
find_package(Threads REQUIRED)
target_link_libraries(nnf PUBLIC Threads::Threads)

add_executable(demo examples/demo.cpp)
target_link_libraries(demo PRIVATE nnf)

add_executable(train_line examples/train_line.cpp)
target_link_libraries(train_line PRIVATE nnf)

add_executable(train_circle examples/train_circle.cpp)
target_link_libraries(train_circle PRIVATE nnf)

add_executable(train_mnist examples/train_mnist.cpp)
target_link_libraries(train_mnist PRIVATE nnf)

add_executable(train_mnist_cnn examples/train_mnist_cnn.cpp)
target_link_libraries(train_mnist_cnn PRIVATE nnf)

add_executable(predict_mnist examples/predict_mnist.cpp)
target_link_libraries(predict_mnist PRIVATE nnf)

add_executable(bench_matmul examples/bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE nnf)

add_executable(show_ecg examples/show_ecg.cpp)
target_link_libraries(show_ecg PRIVATE nnf)

add_executable(train_ecg examples/train_ecg.cpp)
target_link_libraries(train_ecg PRIVATE nnf)

add_executable(train_afib examples/train_afib.cpp)
target_link_libraries(train_afib PRIVATE nnf)

add_executable(monitor_ecg examples/monitor_ecg.cpp)
target_link_libraries(monitor_ecg PRIVATE nnf)

add_executable(detect_beats examples/detect_beats.cpp)
target_link_libraries(detect_beats PRIVATE nnf)

# tests: run with ctest --test-dir build
enable_testing()
add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE nnf)
add_test(NAME tensor_tests COMMAND test_tensor)

add_executable(test_training tests/test_training.cpp)
target_link_libraries(test_training PRIVATE nnf)
add_test(NAME training_tests COMMAND test_training)

add_executable(test_layers tests/test_layers.cpp)
target_link_libraries(test_layers PRIVATE nnf)
add_test(NAME layers_tests COMMAND test_layers)

add_executable(test_losses tests/test_losses.cpp)
target_link_libraries(test_losses PRIVATE nnf)
add_test(NAME losses_tests COMMAND test_losses)

add_executable(test_mnist tests/test_mnist.cpp)
target_link_libraries(test_mnist PRIVATE nnf)
add_test(NAME mnist_tests COMMAND test_mnist)

add_executable(test_save tests/test_save.cpp)
target_link_libraries(test_save PRIVATE nnf)
add_test(NAME save_tests COMMAND test_save)

add_executable(test_ecg tests/test_ecg.cpp)
target_link_libraries(test_ecg PRIVATE nnf)
add_test(NAME ecg_tests COMMAND test_ecg)
