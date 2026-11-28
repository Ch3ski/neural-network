#pragma once

#include "linear_algebra/vector.h"
#include "neural_network/network.h"

#include <cstddef>
#include <random>
#include <vector>

/// Glue between the loaded data and the network: targets from labels, the
/// training / validation split, and evaluation of a trained network.
/// The network only sees vectors; classes (digits) exist only here and in csv.
namespace training
{

/// Indices of the training and validation samples: disjoint, and together
/// every sample exactly once
struct Split {
    /// Samples the network is trained on
    std::vector<std::size_t> train;
    /// Samples held back to measure the network during training, never trained on
    std::vector<std::size_t> validation;
};

/// Accuracy and loss of the network on a set of samples
struct Evaluation {
    /// Share of samples whose largest output is at the position of the 1 in
    /// their one-hot target, in [0, 1]
    double accuracy;
    /// Average Network::loss() of the samples
    double loss;
};

/// @brief Shuffles the indices 0 … sampleCount − 1 and splits them: the last
///        validationSize indices are the validation set, the rest the training set
///        Shuffled first, so the validation set is a random sample and not the
///        last images of the file
/// @param sampleCount     Number of samples, e.g. dataset.images.size()
/// @param validationSize  Number of samples held back for validation
/// @param randomGenerator Generator for the shuffle, the caller keeps it
/// @return The two index lists
/// @throw std::runtime_error if validationSize >= sampleCount, no training samples would be left
Split SplitIndices(std::size_t sampleCount, std::size_t validationSize, std::mt19937 &randomGenerator);

/// @brief Creates the one-hot target of every label, in order, so targets[i]
///        belongs to the same sample as labels[i], the targets for Network::train
/// @param labels Digits 0 to csv::c_classCount − 1, e.g. dataset.labels
/// @return One vector of size csv::c_classCount per label
std::vector<linalg::Vector> TargetsFromLabels(const std::vector<std::size_t> &labels);

/// @brief Index of the largest value: the predicted class of an output vector,
///        or the class of a one-hot target
///        On a tie the first largest value wins
/// @param values Vector to search
/// @return Index of the largest value
/// @pre values is not empty
std::size_t Argmax(const linalg::Vector &values);

/// @brief Runs forward() on every sample at indices and compares its predicted
///        class with the class of its target; nothing is learned
/// @param network Network to evaluate, not const because forward() stores its results
/// @param inputs  Input vectors of all samples
/// @param targets One-hot targets, targets[i] belongs to inputs[i]
/// @param indices Which samples to evaluate, e.g. the validation indices
/// @return Accuracy and average loss, both 0 if indices is empty
/// @pre inputs.size() == targets.size(), every index < inputs.size()
Evaluation Evaluate(nn::Network &network, const std::vector<linalg::Vector> &inputs,
                    const std::vector<linalg::Vector> &targets, const std::vector<std::size_t> &indices);

/// @brief Predicted class of every input, in order, for the prediction files
/// @param network Trained network, not const because forward() stores its results
/// @param inputs  Input vectors, e.g. dataset.images of the training or test set
/// @return One class per input, predictions[i] belongs to inputs[i]
std::vector<std::size_t> Predict(nn::Network &network, const std::vector<linalg::Vector> &inputs);

} // namespace training
