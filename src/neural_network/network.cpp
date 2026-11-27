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
    assert(m_layers.size() >= 2 && "Network backward: network need to have at least 2 layers");

    std::size_t last = m_layers.size() - 1;
    m_layers[last].backward(target, m_layers[last - 1].outputs());

    const Layer *upperLayer = &m_layers.back();
    auto begin = std::next(std::rbegin(m_layers));
    auto end = std::prev(std::rend(m_layers));
    for (auto it = begin; it < end; ++it) {

        it->backward(*upperLayer, (it + 1)->outputs());
        upperLayer = &(*it);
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
