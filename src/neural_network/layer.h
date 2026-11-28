#pragma once

#include "activation_functions.h"
#include "linear_algebra/matrix.h"
#include "linear_algebra/vector.h"

#include <cstddef>
#include <random>

namespace nn
{

/// One fully connected layer: every neuron is connected to every input.
/// Neuron j's weights are row j of m_weights and its bias is m_bias[j].
class Layer
{
public:
    /// @brief Creates a layer from given weights, e.g. hand-set ones for tests
    /// @param activationType Activation function σ of every neuron
    /// @param weights        Weight matrix W, size neurons × inputs
    /// @param bias           Bias vector b, size neurons
    /// @pre bias.size() == weights.rows()
    explicit Layer(actifunc::Type activationType, linalg::Matrix weights, linalg::Vector bias);

    /// @brief Creates a layer with random weights and zero biases, for training
    ///        Weights are drawn from a normal distribution with mean 0 whose variance
    ///        depends on the activation: He, 2 / inputs, for ReLU and leaky ReLU,
    ///        Xavier (Glorot), 2 / (inputs + neurons), for all others
    /// @param randomGenerator Generator shared by all layers, taken by reference so
    ///                        every layer continues its sequence instead of repeating it
    /// @param activationType  Activation function σ of every neuron
    /// @param inputs          Number of inputs, the columns of W (fan-in)
    /// @param neurons         Number of neurons, the rows of W (fan-out)
    /// @pre inputs > 0 and neurons > 0
    Layer(std::mt19937 &randomGenerator, actifunc::Type activationType, std::size_t inputs, std::size_t neurons);

    /// @brief Returns the weight matrix W, read-only
    ///        The layer below uses it to compute its own error
    /// @return Const reference to the weights, no copy
    const linalg::Matrix &weights() const;

    /// @brief Returns the inner potentials ξ = W · x + b of the last forward pass, read-only
    /// @return Const reference to the potentials, no copy
    const linalg::Vector &potentials() const;

    /// @brief Returns the outputs y = σ(ξ) of the last forward pass, read-only
    /// @return Const reference to the outputs, no copy
    const linalg::Vector &outputs() const;

    /// @brief Returns the deltas δ = ∂E/∂ξ of the last backward pass, read-only
    ///        The layer below uses them to compute its own error
    /// @return Const reference to the deltas, no copy
    const linalg::Vector &deltas() const;

    /// @brief Returns the activation function type of the layer
    ///        The network reads it from the output layer to pick the loss:
    ///        cross-entropy for softmax, MSE for any other activation
    /// @return The activation type given to the constructor
    actifunc::Type activationType() const;

    /// @brief Computes ξ = W · x + b and y = σ(ξ) for one input
    ///        Read the results with potentials() and outputs()
    /// @param input Input vector x, the previous layer's outputs or input to the network
    /// @pre input.size() == number of columns of W
    void forward(const linalg::Vector &input);

    /// @brief Backward pass of the output layer for one sample: computes the
    ///        deltas δ from the target and adds this sample's gradients to dW and db
    ///        Weights and biases are not changed, that is done by the learning step
    ///        The loss is implied by the activation: softmax means cross-entropy,
    ///        where δ = y − t, any other activation means MSE, where δ = (y − t) ⊙ σ′
    /// @param target Target vector t
    /// @param input  Input vector x of this layer in the last forward pass:
    ///               the outputs of the layer below, or the network input
    /// @pre forward() was called right before for the same sample
    /// @pre target.size() == number of neurons
    void backward(const linalg::Vector &target, const linalg::Vector &input);

    /// @brief Backward pass of a hidden layer for one sample: computes the
    ///        deltas δ from the layer above and adds this sample's gradients to dW and db
    ///        Weights and biases are not changed, that is done by the learning step
    /// @param upperLayer The next layer towards the output, its backward() already done
    /// @param input      Input vector x of this layer in the last forward pass:
    ///                   the outputs of the layer below, or the network input
    /// @pre forward() was called right before for the same sample
    /// @pre The activation is not softmax, softmax is only allowed in the output layer
    void backward(const Layer &upperLayer, const linalg::Vector &input);

    /// @brief Gradient descent step with the gradients averaged over the batch:
    ///        W −= (η / n) · dW and b −= (η / n) · db, then resets dW and db to 0
    ///        for the next batch
    ///        The layer does not know n, the caller passes the already divided rate
    /// @param batchLearningRate Batch learning rate η / n: the learning rate η divided by
    ///                          the number n of samples accumulated since the last step
    void learningStep(const double batchLearningRate);

private:
    /// @brief Shared end of both backward() overloads: multiplies m_deltas,
    ///        which holds the error ∂E/∂y of each output, element-wise by σ′
    ///        to get δ, then adds this sample's δ · xᵀ to dW and δ to db
    ///        For softmax σ′ is skipped: softmax is only used in the output layer
    ///        with cross-entropy, where m_deltas = y − t already is δ
    ///        (softmax has no σ′ per neuron, so it could not be applied anyway)
    /// @param input Input vector x of this layer in the last forward pass
    /// @pre input.size() == number of columns of W
    void updateGradients(const linalg::Vector &input);

    /// Activation function type for σ and derivative σ′
    actifunc::Type m_activationType;

    /// Weight matrix W, size (neurons in this layer) × (inputs to this layer)
    linalg::Matrix m_weights;
    /// Weight gradient ∂E/∂W, the same size as W (neurons × inputs)
    linalg::Matrix m_gradientWeight;

    /// Bias vector b, one value per neuron in this layer
    linalg::Vector m_bias;
    /// Bias gradient ∂E/∂b, one value per neuron in this layer
    linalg::Vector m_gradientBias;

    /// Inner potentials ξ = W · x + b from the last forward pass, one per neuron
    linalg::Vector m_potentials;
    /// Outputs y = σ(ξ) from the last forward pass, one per neuron
    linalg::Vector m_outputs;
    /// Derivatives σ′(ξ) of the last backward pass, one per neuron, computed from m_outputs
    /// Kept as a member so backward() does not allocate a new vector for every sample
    linalg::Vector m_outputDerivative;

    /// Deltas δ = ∂E/∂ξ from the last backward pass, one per neuron
    linalg::Vector m_deltas;
};

inline const linalg::Matrix &Layer::weights() const
{
    return m_weights;
}

inline const linalg::Vector &Layer::potentials() const
{
    return m_potentials;
}

inline const linalg::Vector &Layer::outputs() const
{
    return m_outputs;
}

inline const linalg::Vector &Layer::deltas() const
{
    return m_deltas;
}

inline actifunc::Type Layer::activationType() const
{
    return m_activationType;
}

} // namespace nn
