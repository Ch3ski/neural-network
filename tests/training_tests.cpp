#include "data/csv_parser.h"
#include "test_utils.h"
#include "training/training.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

using actifunc::Type;

/// @brief Checks that the split has the given sizes and that train and
///        validation together hold every index 0 … count − 1 exactly once
static void check_split(const training::Split &split, std::size_t count,
                        std::size_t validationSize) {
  CHECK(split.train.size() == count - validationSize);
  CHECK(split.validation.size() == validationSize);

  std::vector<std::size_t> all = split.train;
  all.insert(all.end(), split.validation.begin(), split.validation.end());
  std::sort(all.begin(), all.end());
  CHECK(all.size() == count);
  for (std::size_t i = 0; i < all.size(); ++i) {
    CHECK(all[i] == i);
  }
}

/// @brief The split has the right sizes and uses every index once, so the
///        two sets are disjoint
static void test_split_sizes_and_every_index_once() {
  std::mt19937 randomGenerator(42);
  check_split(training::SplitIndices(10, 3, randomGenerator), 10, 3);
  check_split(training::SplitIndices(1000, 100, randomGenerator), 1000, 100);
}

/// @brief Validation size 0 is allowed: every sample is trained on
static void test_split_without_validation() {
  std::mt19937 randomGenerator(42);
  check_split(training::SplitIndices(5, 0, randomGenerator), 5, 0);
}

/// @brief The indices are shuffled: with 1000 samples the training set is not
///        just 0 … 899 in order
static void test_split_is_shuffled() {
  std::mt19937 randomGenerator(42);
  const training::Split split =
      training::SplitIndices(1000, 100, randomGenerator);

  bool inOrder = true;
  for (std::size_t i = 0; i < split.train.size(); ++i) {
    inOrder = inOrder && split.train[i] == i;
  }
  CHECK(!inOrder);
}

/// @brief The same seed gives the same split, a different seed another one
static void test_split_is_reproducible() {
  std::mt19937 first(42);
  std::mt19937 second(42);
  std::mt19937 other(0);

  const training::Split a = training::SplitIndices(1000, 100, first);
  const training::Split b = training::SplitIndices(1000, 100, second);
  const training::Split c = training::SplitIndices(1000, 100, other);

  CHECK(a.train == b.train);
  CHECK(a.validation == b.validation);
  CHECK(a.validation != c.validation);
}

/// @brief A validation set that leaves no training samples is reported
static void test_split_too_large_validation() {
  std::mt19937 randomGenerator(42);
  for (const std::size_t validationSize : {std::size_t{5}, std::size_t{6}}) {
    bool thrown = false;
    try {
      training::SplitIndices(5, validationSize, randomGenerator);
    } catch (const std::runtime_error &) {
      thrown = true;
    }
    CHECK(thrown);
  }
}

/// @brief Every label becomes its one-hot target, in order
static void test_targets_from_labels() {
  const std::vector<std::size_t> labels{3, 0, 9};
  const std::vector<linalg::Vector> targets =
      training::TargetsFromLabels(labels);

  CHECK(targets.size() == labels.size());
  for (std::size_t sample = 0; sample < labels.size(); ++sample) {
    CHECK(targets[sample].size() == csv::c_classCount);
    for (std::size_t i = 0; i < csv::c_classCount; ++i) {
      CHECK_NEAR(targets[sample][i], i == labels[sample] ? 1.0 : 0.0);
    }
  }
}

/// @brief The index of the largest value, wherever it is
static void test_argmax_position() {
  CHECK(training::Argmax(linalg::Vector{7.0}) == 0);
  CHECK(training::Argmax(linalg::Vector{5.0, 1.0, 2.0}) == 0);
  CHECK(training::Argmax(linalg::Vector{1.0, 5.0, 2.0}) == 1);
  CHECK(training::Argmax(linalg::Vector{1.0, 2.0, 5.0}) == 2);
  CHECK(training::Argmax(linalg::Vector{-3.0, -1.0, -2.0}) == 1);
}

/// @brief On a tie the first largest value wins
static void test_argmax_tie() {
  CHECK(training::Argmax(linalg::Vector{1.0, 3.0, 3.0, 2.0}) == 1);
  CHECK(training::Argmax(linalg::Vector{0.0, 0.0, 0.0}) == 0);
}

/// @brief One softmax layer with W = identity and b = 0, so y = softmax(x):
///        the predicted class is the larger input, and the loss of a sample
///        with class k is −log softmax(x)[k]
static nn::Network softmax_of_input() {
  nn::Layer layer(Type::Softmax, linalg::Matrix{{1.0, 0.0}, {0.0, 1.0}},
                  linalg::Vector{0.0, 0.0});
  return nn::Network(std::vector<nn::Layer>{layer});
}

/// @brief Samples for the Evaluate tests:
///        0: x = [2, 0], class 0, predicted 0, right
///        1: x = [0, 2], class 1, predicted 1, right
///        2: x = [2, 0], class 1, predicted 0, wrong
static const std::vector<linalg::Vector> c_inputs{linalg::Vector{2.0, 0.0},
                                                  linalg::Vector{0.0, 2.0},
                                                  linalg::Vector{2.0, 0.0}};
static const std::vector<linalg::Vector> c_targets{linalg::Vector{1.0, 0.0},
                                                   linalg::Vector{0.0, 1.0},
                                                   linalg::Vector{0.0, 1.0}};

/// @brief Accuracy counts the right samples, the loss is the average
///        cross-entropy: right samples −log(1 / (1 + e^−2)), the wrong one
///        −log(1 / (1 + e^2))
static void test_evaluate_accuracy_and_loss() {
  nn::Network network = softmax_of_input();
  const training::Evaluation evaluation =
      training::Evaluate(network, c_inputs, c_targets, {0, 1, 2});

  const double rightLoss = std::log(1.0 + std::exp(-2.0));
  const double wrongLoss = std::log(1.0 + std::exp(2.0));
  CHECK_NEAR(evaluation.accuracy, 2.0 / 3.0);
  CHECK_NEAR(evaluation.loss, (2.0 * rightLoss + wrongLoss) / 3.0);
}

/// @brief Only the samples at indices count
static void test_evaluate_only_given_indices() {
  nn::Network network = softmax_of_input();

  const training::Evaluation right =
      training::Evaluate(network, c_inputs, c_targets, {0, 1});
  CHECK_NEAR(right.accuracy, 1.0);
  CHECK_NEAR(right.loss, std::log(1.0 + std::exp(-2.0)));

  const training::Evaluation wrong =
      training::Evaluate(network, c_inputs, c_targets, {2});
  CHECK_NEAR(wrong.accuracy, 0.0);
  CHECK_NEAR(wrong.loss, std::log(1.0 + std::exp(2.0)));
}

/// @brief No indices: accuracy and loss are 0
static void test_evaluate_no_indices() {
  nn::Network network = softmax_of_input();
  const training::Evaluation evaluation =
      training::Evaluate(network, c_inputs, c_targets, {});
  CHECK_NEAR(evaluation.accuracy, 0.0);
  CHECK_NEAR(evaluation.loss, 0.0);
}

/// @brief Evaluate does not learn: the weights stay the same
static void test_evaluate_does_not_change_weights() {
  nn::Network network = softmax_of_input();
  training::Evaluate(network, c_inputs, c_targets, {0, 1, 2});

  const linalg::Matrix &weights = network.layers()[0].weights();
  CHECK_NEAR(weights(0, 0), 1.0);
  CHECK_NEAR(weights(0, 1), 0.0);
  CHECK_NEAR(weights(1, 0), 0.0);
  CHECK_NEAR(weights(1, 1), 1.0);
}

/// @brief Predict gives the predicted class of every input, in order
static void test_predict() {
  nn::Network network = softmax_of_input();
  const std::vector<std::size_t> predictions =
      training::Predict(network, c_inputs);

  CHECK(predictions.size() == 3);
  CHECK(predictions[0] == 0);
  CHECK(predictions[1] == 1);
  CHECK(predictions[2] == 0);
}

int main() {
  RUN(test_split_sizes_and_every_index_once);
  RUN(test_split_without_validation);
  RUN(test_split_is_shuffled);
  RUN(test_split_is_reproducible);
  RUN(test_split_too_large_validation);
  RUN(test_targets_from_labels);
  RUN(test_argmax_position);
  RUN(test_argmax_tie);
  RUN(test_evaluate_accuracy_and_loss);
  RUN(test_evaluate_only_given_indices);
  RUN(test_evaluate_no_indices);
  RUN(test_evaluate_does_not_change_weights);
  RUN(test_predict);
  return test::summary();
}
