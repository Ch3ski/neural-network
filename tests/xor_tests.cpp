#include "neural_network/network.h"
#include "test_utils.h"

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

using actifunc::Type;

/// XOR training data: the four inputs and their targets
static const std::vector<linalg::Vector> c_inputs{
    linalg::Vector{0.0, 0.0}, linalg::Vector{0.0, 1.0},
    linalg::Vector{1.0, 0.0}, linalg::Vector{1.0, 1.0}};
static const std::vector<double> c_targets{0.0, 1.0, 1.0, 0.0};

/// Seeds the assignment allows
static const std::vector<unsigned int> c_allowedSeeds{0, 1, 2, 3, 42};

/// Hidden neurons of the XOR network
static constexpr std::size_t c_hiddenNeurons = 4;

/// @brief Creates a random 2 → 4 (Sigmoid) → 1 (Sigmoid) network, so the output
///        layer uses MSE
/// @note With only 2 hidden neurons Adam gets stuck at output 0.5 for some
///       allowed seeds, with any η from 0.01 to 0.1 (tried); with 4 hidden
///       neurons every allowed seed learns XOR for all of them
static nn::Network xor_network(std::mt19937 &randomGenerator) {
  return nn::Network(
      randomGenerator,
      nn::NetworkDescription{
          2, {{Type::Sigmoid, c_hiddenNeurons}, {Type::Sigmoid, 1}}});
}

/// @brief MSE loss over the four samples, E = Σ ½ (y − t)²
static double xor_loss(nn::Network &network) {
  double loss = 0.0;
  for (std::size_t sample = 0; sample < c_inputs.size(); ++sample) {
    network.forward(c_inputs[sample]);
    const double difference = network.output()[0] - c_targets[sample];
    loss += 0.5 * difference * difference;
  }
  return loss;
}

/// Adam settings of the XOR training: η = 0.05, the middle of the range 0.01
/// to 0.1 where every allowed seed learns, and the usual decays and ε
static const nn::LearningSettings c_settings{.batchSize = 1,
                                             .learningRate = 0.05,
                                             .firstMomentDecay = 0.9,
                                             .secondMomentDecay = 0.999,
                                             .epsilon = 1e-8};

/// @brief Online learning: an Adam step after every sample, 5000 epochs over
///        the four samples
static void train_xor(nn::Network &network) {
  for (int epoch = 0; epoch < 5000; ++epoch) {
    for (std::size_t sample = 0; sample < c_inputs.size(); ++sample) {
      network.forward(c_inputs[sample]);
      network.backward(c_inputs[sample], linalg::Vector{c_targets[sample]});
      network.learningStep(c_settings);
    }
  }
}

/// @brief Checks that every output is less than 0.1 away from its target,
///        so above 0.9 for XOR = 1 and below 0.1 for XOR = 0
static void check_learned(nn::Network &network) {
  for (std::size_t sample = 0; sample < c_inputs.size(); ++sample) {
    network.forward(c_inputs[sample]);
    CHECK(std::abs(network.output()[0] - c_targets[sample]) < 0.1);
  }
}

/// @brief The constructor builds the layers from the description: each layer's
///        inputs are the neurons of the layer below
static void test_random_network_shape() {
  std::mt19937 randomGenerator(42);
  nn::Network network = xor_network(randomGenerator);

  CHECK(network.layers().size() == 2);
  CHECK(network.layers()[0].weights().rows() == c_hiddenNeurons);
  CHECK(network.layers()[0].weights().cols() == 2);
  CHECK(network.layers()[1].weights().rows() == 1);
  CHECK(network.layers()[1].weights().cols() == c_hiddenNeurons);
}

/// @brief With seed 42 the network learns XOR and the loss drops to a small
///        part of the loss of the random start
static void test_xor_learns() {
  std::mt19937 randomGenerator(42);
  nn::Network network = xor_network(randomGenerator);

  const double lossBefore = xor_loss(network);
  train_xor(network);
  const double lossAfter = xor_loss(network);

  CHECK(lossAfter < lossBefore / 10.0);
  check_learned(network);
}

/// @brief Every allowed seed learns XOR, so the result does not hang on one
///        lucky start
static void test_xor_learns_with_every_allowed_seed() {
  for (const unsigned int seed : c_allowedSeeds) {
    std::mt19937 randomGenerator(seed);
    nn::Network network = xor_network(randomGenerator);
    train_xor(network);
    check_learned(network);
  }
}

int main() {
  RUN(test_random_network_shape);
  RUN(test_xor_learns);
  RUN(test_xor_learns_with_every_allowed_seed);
  return test::summary();
}
