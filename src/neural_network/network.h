#pragma once

#include "layer.h"

#include <cstddef>
#include <vector>

namespace nn
{

/// Feed-forward neural network: an ordered list of layers, where the output
/// of each layer is the input of the next one.
class Network
{
public:
    /// @brief Creates a network from ready-made layers, e.g. hand-set ones for tests
    /// @param layers Layers in order from input to output, taken by value and moved in
    /// @pre layers is not empty
    explicit Network(std::vector<Layer> layers);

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
