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

/// Adam settings of the hand-computed tests, η = 0.1 and the usual decays.
/// ε is tiny, so the first step moves every weight by exactly η · sign(g)
/// within the 1e-9 of CHECK_NEAR (with the usual ε = 1e-8 the step is
/// η · |g| / (|g| + 1e-8), up to 2e-9 less). A weight with g = 0 stays.
static const nn::LearningSettings c_settings{.batchSize = 1,
                                             .learningRate = 0.1,
                                             .firstMomentDecay = 0.9,
                                             .secondMomentDecay = 0.999,
                                             .epsilon = 1e-15};

/// The same settings with ε = 1: the first step is η · g / (|g| + 1), so its
/// size depends on how big the gradient is, which a tiny ε hides.
/// Used where a test must see the size of a gradient, not only its sign.
static const nn::LearningSettings c_magnitudeSettings{.batchSize = 1,
                                                      .learningRate = 0.1,
                                                      .firstMomentDecay = 0.9,
                                                      .secondMomentDecay =
                                                          0.999,
                                                      .epsilon = 1.0};

/// @brief Value of a weight after the first Adam step with gradient g:
///        at t = 1 the corrections give m̂ = g and v̂ = g², so the step is
///        η · g / (|g| + ε)
static double first_step(double weight, double gradient,
                         const nn::LearningSettings &settings) {
  return weight - settings.learningRate * gradient /
                      (std::abs(gradient) + settings.epsilon);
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
///        x = [1, 1], t = [1, 0] and c_settings:
///        forward  ξ1 = [−1, 6], y1 = [0, 6], ξ2 = [0, 0], y2 = [0.5, 0.5]
///        backward δ2 = y2 − t = [−0.5, 0.5], W2ᵀ · δ2 = [−0.5, −0.75],
///                 δ1 = [−0.5, −0.75] ⊙ ReLU′(ξ1) = [0, −0.75]
///        gradient dW1 = δ1 · xᵀ  = [[0, 0], [−0.75, −0.75]], db1 = [0, −0.75]
///                 dW2 = δ2 · y1ᵀ = [[0, −3], [0, 3]],        db2 = [−0.5, 0.5]
///        step     every weight with g ≠ 0 moves by η = 0.1 against sign(g):
///                 W1 = [[1, −2], [3.1, 4.1]], b1 = [0, −0.9],
///                 W2 = [[2, 0.6], [1, −1.1]], b2 = [−2.9, 5.9]
///        so now y1 = [0, 6.3] and ξ2 = [0.88, −1.03]
static void check_after_one_step(nn::Network &network) {
  network.forward(linalg::Vector{1.0, 1.0});
  // Softmax of two values: y0 = 1 / (1 + e^(ξ2[1] − ξ2[0]))
  const double expected = 1.0 / (1.0 + std::exp(-1.03 - 0.88));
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
  network.learningStep(c_settings);
  check_after_one_step(network);
}

/// @brief learningStep clears the gradients and the sample count, so a second
///        learningStep without a backward in between changes nothing
static void test_learning_step_clears_gradients() {
  nn::Network network = learning_network();
  const linalg::Vector x{1.0, 1.0};
  const linalg::Vector t{1.0, 0.0};

  network.forward(x);
  network.backward(x, t);
  network.learningStep(c_settings);
  network.learningStep(c_settings);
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

/// @brief The first Adam step moves every weight with g ≠ 0 by η against the
///        sign of its gradient (values in the comment of check_after_one_step)
static void test_learning_step_weights() {
  nn::Network network = learning_network();
  const linalg::Vector x{1.0, 1.0};
  const linalg::Vector t{1.0, 0.0};

  network.forward(x);
  network.backward(x, t);
  network.learningStep(c_settings);

  check_matrix(network.layers()[0].weights(),
               linalg::Matrix{{1.0, -2.0}, {3.1, 4.1}});
  check_matrix(network.layers()[1].weights(),
               linalg::Matrix{{2.0, 0.6}, {1.0, -1.1}});
}

/// @brief The gradients are averaged, not summed: the same sample twice in
///        one batch gives the same step as that sample once
///        Uses ε = 1, with a tiny ε the first step is η · sign(g) and would
///        not show a doubled gradient
static void test_learning_step_averages_batch() {
  nn::Network network = learning_network();
  const linalg::Vector x{1.0, 1.0};
  const linalg::Vector t{1.0, 0.0};

  for (int sample = 0; sample < 2; ++sample) {
    network.forward(x);
    network.backward(x, t);
  }
  network.learningStep(c_magnitudeSettings);

  // The gradients of one sample, from the comment of check_after_one_step
  const nn::LearningSettings &s = c_magnitudeSettings;
  check_matrix(
      network.layers()[0].weights(),
      linalg::Matrix{{first_step(1.0, 0.0, s), first_step(-2.0, 0.0, s)},
                     {first_step(3.0, -0.75, s), first_step(4.0, -0.75, s)}});
  check_matrix(
      network.layers()[1].weights(),
      linalg::Matrix{{first_step(2.0, 0.0, s), first_step(0.5, -3.0, s)},
                     {first_step(1.0, 0.0, s), first_step(-1.0, 3.0, s)}});
}

/// @brief The second step uses the moments m and v kept from the first one:
///        one sigmoid neuron with MSE, x = [1, 2], t = [1], c_settings
///        step 1   g1 = [−0.125, −0.25], W = [0.1, 0.1], b = 0.1 (see
///                 test_backward_single_layer_mse), so ξ = 0.4
///        step 2   δ = (σ(0.4) − 1) · σ′(0.4), g2 = [δ, 2δ]
///                 m = 0.9 · 0.1 · g1 + 0.1 · g2, v = 0.999 · 0.001 · g1² +
///                 0.001 · g2² m̂ = m / (1 − 0.9²), v̂ = v / (1 − 0.999²)
///        Without the kept moments the step would again be η · sign(g)
static void test_learning_step_keeps_moments() {
  nn::Layer only(Type::Sigmoid, linalg::Matrix{{0.0, 0.0}},
                 linalg::Vector{0.0});
  nn::Network network(std::vector<nn::Layer>{only});
  const linalg::Vector x{1.0, 2.0};
  const linalg::Vector t{1.0};

  for (int step = 0; step < 2; ++step) {
    network.forward(x);
    network.backward(x, t);
    network.learningStep(c_settings);
  }

  const double y = 1.0 / (1.0 + std::exp(-0.4));
  const double delta = (y - 1.0) * y * (1.0 - y);
  const double gradient1[2] = {-0.125, -0.25};
  const double gradient2[2] = {delta, 2.0 * delta};

  const double c1 = 1.0 - 0.9 * 0.9;
  const double c2 = 1.0 - 0.999 * 0.999;
  linalg::Matrix expected(1, 2, 0.0);
  for (std::size_t i = 0; i < 2; ++i) {
    const double m = 0.9 * 0.1 * gradient1[i] + 0.1 * gradient2[i];
    const double v = 0.999 * 0.001 * gradient1[i] * gradient1[i] +
                     0.001 * gradient2[i] * gradient2[i];
    expected(i) = 0.1 - c_settings.learningRate * (m / c1) /
                            (std::sqrt(v / c2) + c_settings.epsilon);
  }
  check_matrix(network.layers()[0].weights(), expected);
}

/// @brief learningStep before any backward does nothing (n = 0)
static void test_learning_step_without_backward() {
  nn::Network network = learning_network();
  network.learningStep(c_settings);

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
///        t = [1, 0], c_magnitudeSettings (ε = 1, so the step shows the size
///        of each gradient):
///        forward  y1 = [2], y2 = [3 · 2 − 1] = [5], ξ3 = [5 − 5, −5 + 5] = [0,
///        0] backward δ3 = [−0.5, 0.5], δ2 = W3ᵀ · δ3 = [−1], δ1 = W2ᵀ · δ2 =
///        [−3] gradient dW1 = δ1 · x = −3,           db1 = −3
///                 dW2 = δ2 · y1 = −2,          db2 = −1
///                 dW3 = δ3 · y2 = [−2.5, 2.5], db3 = [−0.5, 0.5]
///        step     each value v becomes first_step(v, its gradient)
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

  network.learningStep(c_magnitudeSettings);
  const nn::LearningSettings &s = c_magnitudeSettings;
  const double w1 = first_step(2.0, -3.0, s);
  // first_step(3, −1) would mean the middle layer used x instead of y1 as its
  // input
  const double w2 = first_step(3.0, -2.0, s);
  const double w3[2] = {first_step(1.0, -2.5, s), first_step(-1.0, 2.5, s)};
  check_matrix(network.layers()[0].weights(), linalg::Matrix{{w1}});
  check_matrix(network.layers()[1].weights(), linalg::Matrix{{w2}});
  check_matrix(network.layers()[2].weights(), linalg::Matrix{{w3[0]}, {w3[1]}});

  // The biases have no getter, the output shows them; every potential stays
  // positive, so ReLU passes it through
  const double b1 = first_step(0.0, -3.0, s);
  const double b2 = first_step(-1.0, -1.0, s);
  const double b3[2] = {first_step(-5.0, -0.5, s), first_step(5.0, 0.5, s)};
  const double y1 = w1 * 1.0 + b1;
  const double y2 = w2 * y1 + b2;
  const double xi3[2] = {w3[0] * y2 + b3[0], w3[1] * y2 + b3[1]};

  network.forward(x);
  const double expected = 1.0 / (1.0 + std::exp(xi3[1] - xi3[0]));
  CHECK_NEAR(network.output()[0], expected);
  CHECK_NEAR(network.output()[1], 1.0 - expected);
}

/// @brief A single sigmoid layer is the output layer, gets the network input
///        and uses MSE: x = [1, 2], t = [1], c_settings:
///        forward  ξ = 0, y = 0.5
///        backward δ = (y − t) · σ′ = −0.5 · 0.25 = −0.125
///        gradient dW = δ · xᵀ = [−0.125, −0.25], db = −0.125
///        step     every value moves by η = 0.1: W = [0.1, 0.1], b = 0.1
///        so now ξ = 0.1 + 0.2 + 0.1 = 0.4
static void test_backward_single_layer_mse() {
  nn::Layer only(Type::Sigmoid, linalg::Matrix{{0.0, 0.0}},
                 linalg::Vector{0.0});
  nn::Network network(std::vector<nn::Layer>{only});
  const linalg::Vector x{1.0, 2.0};
  const linalg::Vector t{1.0};

  network.forward(x);
  network.backward(x, t);
  check_vector(network.layers()[0].deltas(), linalg::Vector{-0.125});

  network.learningStep(c_settings);
  check_matrix(network.layers()[0].weights(), linalg::Matrix{{0.1, 0.1}});

  network.forward(x);
  CHECK_NEAR(network.output()[0], 1.0 / (1.0 + std::exp(-0.4)));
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
  RUN(test_learning_step_keeps_moments);
  RUN(test_learning_step_without_backward);
  RUN(test_learning_step_clears_gradients);
  return test::summary();
}
