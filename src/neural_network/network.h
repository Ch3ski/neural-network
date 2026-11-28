#pragma once

#include "layer.h"

#include <cstddef>
#include <random>
#include <vector>

namespace nn
{

/// What can be chosen freely for one layer of a network built from a description.
/// The number of inputs is not part of it: it is always the neuron count of the
/// layer below, or the network input size for the first layer.
struct LayerSpec {
    /// Activation function σ of every neuron in the layer
    actifunc::Type activation;
    /// Number of neurons in the layer
    std::size_t neurons;
};

/// Shape of a network: the input size and the layers from input to output,
/// e.g. input 784, then {ReLu, 128}, then {Softmax, 10}.
struct NetworkDescription {
    /// Size of the input vector x, the number of inputs of the first layer
    std::size_t inputSize;
    /// Layers in order from input to output
    std::vector<LayerSpec> layers;
};

/// Settings of one training epoch, see Network::train.
struct TrainingSettings {
    /// Number of samples n per mini-batch: a learning step after every n samples
    std::size_t batchSize;
    /// Learning rate η of every learning step
    double learningRate;
};

/// Feed-forward neural network: an ordered list of layers, where the output
/// of each layer is the input of the next one.
class Network
{
public:
    /// @brief Creates a network from ready-made layers, e.g. hand-set ones for tests
    /// @param layers Layers in order from input to output, taken by value and moved in
    /// @pre layers is not empty
    explicit Network(std::vector<Layer> layers);

    /// @brief Creates a network with random weights and zero biases, for training
    ///        Each layer gets the neuron count of the layer below as its number of inputs,
    ///        the first one gets description.inputSize
    /// @param randomGenerator Generator for the initial weights, taken by reference and
    ///                        passed on to every layer, so the caller keeps it and
    ///                        can use it later, e.g. for shuffling
    /// @param description     Input size and the activation and neuron count of each layer
    /// @pre description.inputSize > 0, description.layers is not empty
    /// @pre Every layer has at least one neuron, only the last one may be softmax
    Network(std::mt19937 &randomGenerator, const NetworkDescription &description);

    /// @brief Returns the outputs y of the last layer from the last forward(), read-only
    /// @return Const reference to the outputs, no copy
    const linalg::Vector &output() const;

    /// @brief Returns the layers in order from input to output, read-only,
    ///        e.g. for tests that check the deltas and weights of each layer
    /// @return Const reference to the layers, no copy
    const std::vector<Layer> &layers() const;

    /// @brief Evaluates all layers in order: the first gets input, every next
    ///        one gets the outputs of the previous one
    ///        Read the result with output()
    /// @param input Input vector x
    void forward(const linalg::Vector &input);

    /// @brief Backpropagation for one sample: goes through the layers from the
    ///        output to the input, computes each layer's deltas δ and adds this
    ///        sample's gradients to its dW and db
    ///        Weights and biases are not changed, that is done by learningStep()
    /// @param input  Input vector x of the last forward(), the input of the first layer
    /// @param target Target vector t
    /// @pre forward(input) was called right before, with the same input
    /// @pre target.size() == number of neurons in the last layer
    /// @note With a single layer, that layer is the output layer and its input is input
    void backward(const linalg::Vector &input, const linalg::Vector &target);

    /// @brief Gradient descent step in every layer with the gradients averaged
    ///        over the n samples since the last step: W −= (η / n) · dW,
    ///        b −= (η / n) · db, then clears dW, db and the sample count
    ///        for the next batch
    ///        Does nothing if backward() was not called since the last step (n = 0),
    ///        so calling it twice in a row does not change the network
    /// @param learningRate Learning rate η, the size of the step
    void learningStep(const double learningRate);

    /// @brief Loss of the last forward() against a target, the loss that
    ///        backward() minimises for the output layer:
    ///        cross-entropy E = −Σ tᵢ · log yᵢ for a softmax output,
    ///        MSE E = Σ ½ (yᵢ − tᵢ)² for any other output activation
    ///        yᵢ is clamped to at least 1e-12 for the log, so E stays finite
    /// @param target Target vector t
    /// @return The loss E of this one sample
    /// @pre forward() was called for the sample, target.size() == output().size()
    double loss(const linalg::Vector &target) const;

    /// @brief One training epoch over the samples at the given indices:
    ///        shuffles the indices, then for each sample forward(), loss(),
    ///        backward() and a learningStep() after every settings.batchSize
    ///        samples; the last batch may be smaller
    ///        Nothing is copied: inputs and targets are only read at the indices,
    ///        so a split into training and validation is just two index lists
    /// @param inputs          Input vectors x of all samples
    /// @param targets         Target vectors t, targets[i] belongs to inputs[i]
    /// @param indices         Which samples to train on, each one once per epoch
    /// @param settings        Batch size and learning rate
    /// @param randomGenerator Generator for the shuffle, the caller keeps it
    /// @return Average loss of the samples, each measured in its forward pass
    ///         before that sample's learning step, 0 if indices is empty
    /// @pre inputs.size() == targets.size(), every index < inputs.size(),
    ///      settings.batchSize > 0
    /// @pre No backward() since the last learningStep(), its gradients would be
    ///      added to the first batch
    double train(const std::vector<linalg::Vector> &inputs, const std::vector<linalg::Vector> &targets,
                 const std::vector<std::size_t> &indices, const TrainingSettings &settings,
                 std::mt19937 &randomGenerator);

private:
    /// Layers in order from input to output, never empty
    std::vector<Layer> m_layers;

    /// Number n of samples passed to backward() since the last learningStep(),
    /// the accumulated gradients are averaged over it
    std::size_t m_learningSamples = 0;
};

inline const std::vector<Layer> &Network::layers() const
{
    return m_layers;
}

} // namespace nn
