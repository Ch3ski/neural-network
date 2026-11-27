#include "network.h"

#include <cassert>
#include <utility>

namespace nn
{

Network::Network(std::vector<Layer> layers)
    : m_layers(std::move(layers))
{
    assert(!m_layers.empty() && "Network: needs at least one layer");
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
    assert(target.size() == output().size() && "Network backward: target size differs from the number of output neurons");

    // A single layer is the output layer and gets the network input directly
    if (m_layers.size() == 1) {
        m_layers[0].backward(target, input);
        ++m_learningBatch;
        return;
    }

    std::size_t last = m_layers.size() - 1;
    m_layers[last].backward(target, m_layers[last - 1].outputs());

    const Layer *upperLayer = &m_layers[last];
    for (std::size_t i = last - 1; i >= 1; --i) {
        m_layers[i].backward(*upperLayer, m_layers[i - 1].outputs());
        upperLayer = &m_layers[i];
    }

    m_layers[0].backward(*upperLayer, input);
    ++m_learningBatch;
}

void Network::learningStep(const double learningRate)
{
    if (m_learningBatch == 0) {
        return;
    }

    const double batchLearningRate = learningRate / m_learningBatch;
    for (Layer &layer : m_layers) {
        layer.learningStep(batchLearningRate);
    }
    m_learningBatch = 0;
}

} // namespace nn
