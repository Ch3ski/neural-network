#include "training/training.h"

#include "data/csv_parser.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace training
{

Split SplitIndices(std::size_t sampleCount, std::size_t validationSize, std::mt19937 &randomGenerator)
{
    if (validationSize >= sampleCount) {
        throw std::runtime_error("validation size " + std::to_string(validationSize) + " leaves no training samples of " +
                                 std::to_string(sampleCount));
    }

    std::vector<std::size_t> indices(sampleCount);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    std::shuffle(indices.begin(), indices.end(), randomGenerator);

    const auto split = indices.end() - static_cast<std::ptrdiff_t>(validationSize);
    return Split{.train = std::vector<std::size_t>(indices.begin(), split),
                 .validation = std::vector<std::size_t>(split, indices.end())};
}

std::vector<linalg::Vector> TargetsFromLabels(const std::vector<std::size_t> &labels)
{
    std::vector<linalg::Vector> targets;
    targets.reserve(labels.size());
    for (const std::size_t label : labels) {
        targets.push_back(csv::ResultVector(label));
    }
    return targets;
}

std::size_t Argmax(const linalg::Vector &values)
{
    assert(values.size() > 0 && "Argmax: vector is empty");

    std::size_t best = 0;
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (values[i] > values[best]) {
            best = i;
        }
    }
    return best;
}

Evaluation Evaluate(nn::Network &network, const std::vector<linalg::Vector> &inputs,
                    const std::vector<linalg::Vector> &targets, const std::vector<std::size_t> &indices)
{
    assert(inputs.size() == targets.size() && "Evaluate: inputs and targets differ in size");

    if (indices.empty()) {
        return Evaluation{.accuracy = 0.0, .loss = 0.0};
    }

    std::size_t correct = 0;
    double totalLoss = 0.0;
    for (const std::size_t index : indices) {
        assert(index < inputs.size() && "Evaluate: index out of range");

        network.forward(inputs[index]);
        totalLoss += network.loss(targets[index]);
        if (Argmax(network.output()) == Argmax(targets[index])) {
            ++correct;
        }
    }

    const auto count = static_cast<double>(indices.size());
    return Evaluation{.accuracy = static_cast<double>(correct) / count, .loss = totalLoss / count};
}

std::vector<std::size_t> Predict(nn::Network &network, const std::vector<linalg::Vector> &inputs)
{
    std::vector<std::size_t> predictions;
    predictions.reserve(inputs.size());
    for (const linalg::Vector &input : inputs) {
        network.forward(input);
        predictions.push_back(Argmax(network.output()));
    }
    return predictions;
}

} // namespace training
