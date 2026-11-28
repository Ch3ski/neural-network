#include "neural_network/layer.h"

#include "linear_algebra/matrix.h"
#include "linear_algebra/matrix_vector.h"
#include "linear_algebra/vector.h"
#include "neural_network/activation_functions.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <random>
#include <utility>

namespace nn
{

Layer::Layer(actifunc::Type activationType, linalg::Matrix weights, linalg::Vector bias)
    : m_activationType{activationType}
    , m_weights(std::move(weights))
    , m_gradientWeight(m_weights.rows(), m_weights.cols(), 0.0)
    , m_meanGradientWeight(m_weights.rows(), m_weights.cols(), 0.0)
    , m_meanSquaredGradientWeight(m_weights.rows(), m_weights.cols(), 0.0)
    , m_bias(std::move(bias))
    , m_gradientBias(m_bias.size(), 0.0)
    , m_meanGradientBias(m_bias.size(), 0.0)
    , m_meanSquaredGradientBias(m_bias.size(), 0.0)
    , m_potentials(m_weights.rows(), 0.0)
    , m_outputs(m_weights.rows(), 0.0)
    , m_outputDerivative(m_weights.rows(), 0.0)
    , m_deltas(m_weights.rows(), 0.0)
    , m_learningStep(0)
{
    assert(m_bias.size() == m_weights.rows() && "Layer: bias size differs from the number of neurons");
}

Layer::Layer(std::mt19937 &randomGenerator, actifunc::Type activationType, std::size_t inputs, std::size_t neurons)
    : Layer(activationType, linalg::Matrix(neurons, inputs, 0.0), linalg::Vector(neurons, 0.0))
{
    assert(inputs > 0 && neurons > 0 && "Layer: needs at least one input and one neuron");

    const bool reluLike = activationType == actifunc::Type::ReLu || activationType == actifunc::Type::LeakyReLu;
    const auto fanIn = static_cast<double>(inputs);
    const auto fanOut = static_cast<double>(neurons);
    const double variance = reluLike ? 2.0 / fanIn : 2.0 / (fanIn + fanOut);

    std::normal_distribution<double> distribution(0.0, std::sqrt(variance));
    for (std::size_t i = 0; i < m_weights.size(); ++i) {
        m_weights(i) = distribution(randomGenerator);
    }
}

void Layer::forward(const linalg::Vector &input)
{
    assert(input.size() == m_weights.cols() && "Layer: input size differs from the number of weight columns");

    linalg::Multiply(m_weights, input, m_potentials);
    m_potentials += m_bias;
    actifunc::Apply(m_activationType, m_potentials, m_outputs);
}

void Layer::backward(const linalg::Vector &target, const linalg::Vector &input)
{
    assert(target.size() == m_outputs.size() && "Layer backward: target dont have same size as output vector");

    m_deltas = m_outputs;
    m_deltas -= target;
    updateGradients(input);
}

void Layer::backward(const Layer &upperLayer, const linalg::Vector &input)
{
    assert(m_activationType != actifunc::Type::Softmax &&
           "Layer backward: activation function of hidden layer can't be softmax");

    linalg::MultiplyTranspose(upperLayer.weights(), upperLayer.deltas(), m_deltas);
    updateGradients(input);
}

void Layer::learningStep(const LearningSettings &settings, const std::size_t currentLearningBatch)
{
    assert(currentLearningBatch > 0 && "Layer learningStep: needs at least one sample since the last step");

    ++m_learningStep;
    const double c1 = 1 - std::pow(settings.firstMomentDecay, m_learningStep);
    const double c2 = 1 - std::pow(settings.secondMomentDecay, m_learningStep);

    const auto sampleCount = static_cast<double>(currentLearningBatch);
    m_gradientBias /= sampleCount;
    m_gradientWeight /= sampleCount;

    linalg::UpdateMoment(m_meanGradientBias, m_gradientBias, 1 - settings.firstMomentDecay, 1);
    linalg::UpdateMoment(m_meanSquaredGradientBias, m_gradientBias, 1 - settings.secondMomentDecay, 2);
    linalg::UpdateMoment(m_meanGradientWeight, m_gradientWeight, 1 - settings.firstMomentDecay, 1);
    linalg::UpdateMoment(m_meanSquaredGradientWeight, m_gradientWeight, 1 - settings.secondMomentDecay, 2);

    linalg::ApplyMove(m_bias, m_meanGradientBias, m_meanSquaredGradientBias, settings.learningRate, c1, c2, settings.epsilon);
    linalg::ApplyMove(m_weights, m_meanGradientWeight, m_meanSquaredGradientWeight, settings.learningRate, c1, c2, settings.epsilon);

    m_gradientBias.reset();
    m_gradientWeight.reset();
}

void Layer::updateGradients(const linalg::Vector &input)
{
    if (m_activationType != actifunc::Type::Softmax) {
        actifunc::Derivative(m_activationType, m_outputs, m_outputDerivative);
        m_deltas.hadamardProduct(m_outputDerivative);
    }

    linalg::AddOuterProduct(m_deltas, input, m_gradientWeight);
    m_gradientBias += m_deltas;
}

} // namespace nn
