#include "network.h"
#include "neural_network/activation_functions.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

namespace nn
{

Network::Network(std::vector<Layer> layers)
    : m_layers(std::move(layers))
{
    assert(!m_layers.empty() && "Network: needs at least one layer");
}

Network::Network(std::mt19937 &randomGenerator, const NetworkDescription &description)
{
    assert(description.inputSize > 0 && "Network: input size must be at least 1");
    assert(!description.layers.empty() && "Network: needs at least one layer");

    m_layers.reserve(description.layers.size());

    std::size_t inputs = description.inputSize;
    for (std::size_t i = 0; i < description.layers.size(); ++i) {
        const LayerSpec &spec = description.layers[i];
        assert((spec.activation != actifunc::Type::Softmax || i + 1 == description.layers.size()) && "Network: softmax is only allowed in the last layer");

        m_layers.emplace_back(randomGenerator, spec.activation, inputs, spec.neurons);
        inputs = spec.neurons;
    }
}

const linalg::Vector &Network::output() const
{
    return m_layers.back().outputs();
}

void Network::forward(const linalg::Vector &input)
{
    const linalg::Vector *currentInput = &input;

    for (Layer &layer : m_layers) {
        layer.forward(*currentInput);
        currentInput = &layer.outputs();
    }
}

void Network::backward(const linalg::Vector &input, const linalg::Vector &target)
{
    assert(target.size() == output().size() &&
           "Network backward: target size differs from the number of output neurons");

    if (m_layers.size() == 1) {
        m_layers[0].backward(target, input);
        ++m_learningSamples;
        return;
    }

    const std::size_t last = m_layers.size() - 1;
    m_layers[last].backward(target, m_layers[last - 1].outputs());

    const Layer *upperLayer = &m_layers[last];
    for (std::size_t i = last - 1; i >= 1; --i) {
        m_layers[i].backward(*upperLayer, m_layers[i - 1].outputs());
        upperLayer = &m_layers[i];
    }

    m_layers[0].backward(*upperLayer, input);
    ++m_learningSamples;
}

void Network::learningStep(const double learningRate)
{
    if (m_learningSamples == 0) {
        return;
    }

    const double batchLearningRate = learningRate / m_learningSamples;
    for (Layer &layer : m_layers) {
        layer.learningStep(batchLearningRate);
    }
    m_learningSamples = 0;
}

double Network::loss(const linalg::Vector &target) const
{
    const linalg::Vector &y = output();
    assert(target.size() == y.size() && "Network loss: target size differs from the number of output neurons");

    double loss = 0.0;
    if (m_layers.back().activationType() == actifunc::Type::Softmax) {
        constexpr double minOutput = 1e-12;
        for (std::size_t i = 0; i < y.size(); ++i) {
            loss -= target[i] * std::log(std::max(y[i], minOutput));
        }
    } else {
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double difference = y[i] - target[i];
            loss += 0.5 * difference * difference;
        }
    }
    return loss;
}

double Network::train(const std::vector<linalg::Vector> &inputs, const std::vector<linalg::Vector> &targets,
                      const std::vector<std::size_t> &indices, const TrainingSettings &settings,
                      std::mt19937 &randomGenerator)
{
    assert(inputs.size() == targets.size() && "Network train: inputs and targets differ in size");
    assert(settings.batchSize > 0 && "Network train: batch size must be at least 1");
    assert(m_learningSamples == 0 && "Network train: gradients of an earlier backward() are still pending");

    if (indices.empty()) {
        return 0.0;
    }

    std::vector<std::size_t> order = indices;
    std::shuffle(order.begin(), order.end(), randomGenerator);

    double totalLoss = 0.0;
    for (const std::size_t index : order) {
        assert(index < inputs.size() && "Network train: index out of range");

        forward(inputs[index]);
        totalLoss += loss(targets[index]);
        backward(inputs[index], targets[index]);

        if (m_learningSamples == settings.batchSize) {
            learningStep(settings.learningRate);
        }
    }
    learningStep(settings.learningRate);

    return totalLoss / static_cast<double>(order.size());
}

} // namespace nn
