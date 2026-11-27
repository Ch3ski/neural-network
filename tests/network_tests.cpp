#include "neural_network/network.h"
#include "test_utils.h"

#include <cmath>
#include <cstddef>
#include <vector>

using actifunc::Type;

/// @brief The second layer gets the outputs y of the first layer, not its
///        potentials ξ
static void test_forward_passes_outputs() {
  // Layer 1: x = [1, 1] gives ξ = [−1, 6] and y = ReLU(ξ) = [0, 6]
  nn::Layer first(Type::ReLu, linalg::Matrix{{1.0, -2.0}, {3.0, 4.0}},
                  linalg::Vector{0.0, -1.0});
  // Layer 2: adds its two inputs
  nn::Layer second(Type::ReLu, linalg::Matrix{{1.0, 1.0}}, linalg::Vector{0.0});
  nn::Network network(std::vector<nn::Layer>{first, second});

  network.forward(linalg::Vector{1.0, 1.0});
  CHECK(network.output().size() == 1);
  CHECK_NEAR(network.output()[0], 6.0); // 0 + 6, it would be 5 with ξ
}

/// @brief Hand-set XOR network, sigmoid everywhere, 2 → 2 → 1:
///        hidden neuron 0 is OR, hidden neuron 1 is NAND, the output is AND
static void test_forward_xor() {
  nn::Layer hidden(Type::Sigmoid, linalg::Matrix{{20.0, 20.0}, {-20.0, -20.0}},
                   linalg::Vector{-10.0, 30.0});
  nn::Layer output(Type::Sigmoid, linalg::Matrix{{20.0, 20.0}},
                   linalg::Vector{-30.0});
  nn::Network network(std::vector<nn::Layer>{hidden, output});

  // σ(±10) is 1e-4 or less away from 0 or 1
  network.forward(linalg::Vector{0.0, 0.0});
  CHECK(std::abs(network.output()[0] - 0.0) < 1e-4);
  network.forward(linalg::Vector{0.0, 1.0});
  CHECK(std::abs(network.output()[0] - 1.0) < 1e-4);
  network.forward(linalg::Vector{1.0, 0.0});
  CHECK(std::abs(network.output()[0] - 1.0) < 1e-4);
  network.forward(linalg::Vector{1.0, 1.0});
  CHECK(std::abs(network.output()[0] - 0.0) < 1e-4);
}

/// @brief Real topology 784 → 128 → 10: hidden W = 1/784 everywhere, so with
///        x = all 1 every hidden output is 1; output W(row, ·) = row / 128, so
///        ξ = [0, 1, …, 9] and y[row] = e^row / Σ e^j
static void test_forward_large_network() {
  nn::Layer hidden(Type::ReLu, linalg::Matrix(128, 784, 1.0 / 784.0),
                   linalg::Vector(128, 0.0));
  linalg::Matrix outputWeights(10, 128, 0.0);
  for (std::size_t row = 0; row < outputWeights.rows(); ++row) {
    for (std::size_t column = 0; column < outputWeights.cols(); ++column) {
      outputWeights(row, column) = static_cast<double>(row) / 128.0;
    }
  }
  nn::Layer output(Type::Softmax, outputWeights, linalg::Vector(10, 0.0));
  nn::Network network(std::vector<nn::Layer>{hidden, output});
  const linalg::Vector x(784, 1.0);

  test::benchmark("Network forward 784 -> 128 -> 10", 200,
                  [&] { network.forward(x); });

  double sum = 0.0;
  for (std::size_t j = 0; j < 10; ++j) {
    sum += std::exp(static_cast<double>(j));
  }
  for (std::size_t row = 0; row < 10; ++row) {
    CHECK_NEAR(network.output()[row], std::exp(static_cast<double>(row)) / sum);
  }
}

/// @brief 2 → 2 (ReLU) → 2 (Softmax) network for the learning tests, the
///        hidden layer is the one from test_forward_passes_outputs
static nn::Network learning_network() {
  nn::Layer hidden(Type::ReLu, linalg::Matrix{{1.0, -2.0}, {3.0, 4.0}},
                   linalg::Vector{0.0, -1.0});
  nn::Layer output(Type::Softmax, linalg::Matrix{{2.0, 0.5}, {1.0, -1.0}},
                   linalg::Vector{-3.0, 6.0});
  return nn::Network(std::vector<nn::Layer>{hidden, output});
}

/// @brief Checks the outputs for x = [1, 1] after one learning step with
///        x = [1, 1], t = [1, 0], η = 0.1:
///        forward  ξ1 = [−1, 6], y1 = [0, 6], ξ2 = [0, 0], y2 = [0.5, 0.5]
///        backward δ2 = y2 − t = [−0.5, 0.5], W2ᵀ · δ2 = [−0.5, −0.75],
///                 δ1 = [−0.5, −0.75] ⊙ ReLU′(ξ1) = [0, −0.75]
///        step     W1 = [[1, −2], [3.075, 4.075]], b1 = [0, −0.925],
///                 W2 = [[2, 0.8], [1, −1.3]],     b2 = [−2.95, 5.95]
///        so now y1 = [0, 6.225] and ξ2 = [2.03, −2.1425]
static void check_after_one_step(nn::Network &network) {
  network.forward(linalg::Vector{1.0, 1.0});
  // Softmax of two values: y0 = 1 / (1 + e^(ξ2[1] − ξ2[0]))
  const double expected = 1.0 / (1.0 + std::exp(-2.1425 - 2.03));
  CHECK_NEAR(network.output()[0], expected); // 0.5 before, moved toward t
  CHECK_NEAR(network.output()[1], 1.0 - expected);
}

/// @brief One sample, one learning step
static void test_learning_step() {
  nn::Network network = learning_network();
  const linalg::Vector x{1.0, 1.0};
  const linalg::Vector t{1.0, 0.0};

  network.forward(x);
  CHECK_NEAR(network.output()[0], 0.5);
  CHECK_NEAR(network.output()[1], 0.5);

  network.backward(x, t);
  network.learningStep(0.1);
  check_after_one_step(network);
}

/// @brief learningStep clears the gradients, so a second learningStep without
///        a backward in between changes nothing
static void test_learning_step_clears_gradients() {
  nn::Network network = learning_network();
  const linalg::Vector x{1.0, 1.0};
  const linalg::Vector t{1.0, 0.0};

  network.forward(x);
  network.backward(x, t);
  network.learningStep(0.1);
  network.learningStep(0.1);
  check_after_one_step(network);
}

/// @brief Checks every element of a matrix against the expected one
static void check_matrix(const linalg::Matrix &actual,
                         const linalg::Matrix &expected) {
  CHECK(actual.rows() == expected.rows());
  CHECK(actual.cols() == expected.cols());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    CHECK_NEAR(actual(i), expected(i));
  }
}

/// @brief Checks every element of a vector against the expected one
static void check_vector(const linalg::Vector &actual,
                         const linalg::Vector &expected) {
  CHECK(actual.size() == expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    CHECK_NEAR(actual[i], expected[i]);
  }
}

/// @brief backward computes the deltas of every layer (values in the comment
///        of check_after_one_step) and leaves the weights unchanged
static void test_backward_deltas() {
  nn::Network network = learning_network();
  const linalg::Vector x{1.0, 1.0};
  const linalg::Vector t{1.0, 0.0};

  network.forward(x);
  network.backward(x, t);

  check_vector(network.layers()[1].deltas(), linalg::Vector{-0.5, 0.5});
  // ξ1[0] = −1 is cut off by ReLU′, so only neuron 1 gets an error
  check_vector(network.layers()[0].deltas(), linalg::Vector{0.0, -0.75});

  check_matrix(network.layers()[0].weights(),
               linalg::Matrix{{1.0, -2.0}, {3.0, 4.0}});
  check_matrix(network.layers()[1].weights(),
               linalg::Matrix{{2.0, 0.5}, {1.0, -1.0}});
}

/// @brief learningStep moves every weight by −η · δ · xᵀ of its layer
///        (values in the comment of check_after_one_step)
static void test_learning_step_weights() {
  nn::Network network = learning_network();
  const linalg::Vector x{1.0, 1.0};
  const linalg::Vector t{1.0, 0.0};

  network.forward(x);
  network.backward(x, t);
  network.learningStep(0.1);

  check_matrix(network.layers()[0].weights(),
               linalg::Matrix{{1.0, -2.0}, {3.075, 4.075}});
  check_matrix(network.layers()[1].weights(),
               linalg::Matrix{{2.0, 0.8}, {1.0, -1.3}});
}

/// @brief The gradients are averaged, not summed: the same sample twice in
///        one batch gives the same step as that sample once
static void test_learning_step_averages_batch() {
  nn::Network network = learning_network();
  const linalg::Vector x{1.0, 1.0};
  const linalg::Vector t{1.0, 0.0};

  for (int sample = 0; sample < 2; ++sample) {
    network.forward(x);
    network.backward(x, t);
  }
  network.learningStep(0.1);

  check_matrix(network.layers()[0].weights(),
               linalg::Matrix{{1.0, -2.0}, {3.075, 4.075}});
  check_matrix(network.layers()[1].weights(),
               linalg::Matrix{{2.0, 0.8}, {1.0, -1.3}});
  check_after_one_step(network);
}

/// @brief learningStep before any backward does nothing (n = 0)
static void test_learning_step_without_backward() {
  nn::Network network = learning_network();
  network.learningStep(0.1);

  check_matrix(network.layers()[0].weights(),
               linalg::Matrix{{1.0, -2.0}, {3.0, 4.0}});
  check_matrix(network.layers()[1].weights(),
               linalg::Matrix{{2.0, 0.5}, {1.0, -1.0}});
  network.forward(linalg::Vector{1.0, 1.0});
  CHECK_NEAR(network.output()[0], 0.5);
  CHECK_NEAR(network.output()[1], 0.5);
}

/// @brief 1 → 1 (ReLU) → 1 (ReLU) → 2 (Softmax), so the middle layer is
///        a hidden layer between two hidden-or-output layers, x = [1],
///        t = [1, 0], η = 0.1:
///        forward  y1 = [2], y2 = [3 · 2 − 1] = [5], ξ3 = [5 − 5, −5 + 5] = [0,
///        0] backward δ3 = [−0.5, 0.5], δ2 = W3ᵀ · δ3 = [−1], δ1 = W2ᵀ · δ2 =
///        [−3] step     W1 = 2 + 0.1 · 3 · x  = 2.3,  b1 = 0 + 0.3 = 0.3
///                 W2 = 3 + 0.1 · 1 · y1 = 3.2,  b2 = −1 + 0.1 = −0.9
///                 W3 = [1.25, −1.25],           b3 = [−4.95, 4.95]
///        so now y1 = 2.6, y2 = 3.2 · 2.6 − 0.9 = 7.42, ξ3 = [4.325, −4.325]
static void test_backward_three_layers() {
  nn::Layer first(Type::ReLu, linalg::Matrix{{2.0}}, linalg::Vector{0.0});
  nn::Layer middle(Type::ReLu, linalg::Matrix{{3.0}}, linalg::Vector{-1.0});
  nn::Layer output(Type::Softmax, linalg::Matrix{{1.0}, {-1.0}},
                   linalg::Vector{-5.0, 5.0});
  nn::Network network(std::vector<nn::Layer>{first, middle, output});
  const linalg::Vector x{1.0};
  const linalg::Vector t{1.0, 0.0};

  network.forward(x);
  CHECK_NEAR(network.output()[0], 0.5);
  network.backward(x, t);

  check_vector(network.layers()[2].deltas(), linalg::Vector{-0.5, 0.5});
  check_vector(network.layers()[1].deltas(), linalg::Vector{-1.0});
  check_vector(network.layers()[0].deltas(), linalg::Vector{-3.0});

  network.learningStep(0.1);
  // W2 = 3.1 would mean the middle layer used x instead of y1 as its input
  check_matrix(network.layers()[0].weights(), linalg::Matrix{{2.3}});
  check_matrix(network.layers()[1].weights(), linalg::Matrix{{3.2}});
  check_matrix(network.layers()[2].weights(), linalg::Matrix{{1.25}, {-1.25}});

  // The biases have no getter, the output shows them
  network.forward(x);
  const double expected = 1.0 / (1.0 + std::exp(-4.325 - 4.325));
  CHECK_NEAR(network.output()[0], expected);
  CHECK_NEAR(network.output()[1], 1.0 - expected);
}

/// @brief A single sigmoid layer is the output layer, gets the network input
///        and uses MSE: x = [1, 2], t = [1], η = 1:
///        forward  ξ = 0, y = 0.5
///        backward δ = (y − t) · σ′ = −0.5 · 0.25 = −0.125
///        step     W = [0.125, 0.25], b = 0.125
///        so now ξ = 0.125 + 0.5 + 0.125 = 0.75
static void test_backward_single_layer_mse() {
  nn::Layer only(Type::Sigmoid, linalg::Matrix{{0.0, 0.0}},
                 linalg::Vector{0.0});
  nn::Network network(std::vector<nn::Layer>{only});
  const linalg::Vector x{1.0, 2.0};
  const linalg::Vector t{1.0};

  network.forward(x);
  network.backward(x, t);
  check_vector(network.layers()[0].deltas(), linalg::Vector{-0.125});

  network.learningStep(1.0);
  check_matrix(network.layers()[0].weights(), linalg::Matrix{{0.125, 0.25}});

  network.forward(x);
  CHECK_NEAR(network.output()[0], 1.0 / (1.0 + std::exp(-0.75)));
}

int main() {
  RUN(test_forward_passes_outputs);
  RUN(test_forward_xor);
  RUN(test_forward_large_network);
  RUN(test_backward_deltas);
  RUN(test_backward_three_layers);
  RUN(test_backward_single_layer_mse);
  RUN(test_learning_step);
  RUN(test_learning_step_weights);
  RUN(test_learning_step_averages_batch);
  RUN(test_learning_step_without_backward);
  RUN(test_learning_step_clears_gradients);
  return test::summary();
}
