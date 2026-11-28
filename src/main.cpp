#include "data/csv_parser.h"
#include "linear_algebra/vector.h"
#include "neural_network/activation_functions.h"
#include "neural_network/network.h"
#include <algorithm>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

/// Number of training images held back for validation, the rest is trained on
constexpr std::size_t c_validationSize = 6000;

int main([[maybe_unused]] int argc, [[maybe_unused]] char *argv[])
{
    std::mt19937 gen(42);

    nn::NetworkDescription desc{
        .inputSize = csv::c_imageSize,
        .layers = std::vector<nn::LayerSpec>{
            nn::LayerSpec{.activation = actifunc::Type::ReLu, .neurons = 128},
            nn::LayerSpec{.activation = actifunc::Type::Softmax, .neurons = csv::c_classCount}}};

    nn::Network network(gen, desc);

    csv::Dataset trainDataset;
    try {
        trainDataset = csv::LoadDataset("data/fashion_mnist_train_vectors.csv", "data/fashion_mnist_train_labels.csv");
    } catch (const std::runtime_error &err) {
        std::cerr << "Error: " << err.what() << '\n';
        return 1;
    }

    std::vector<linalg::Vector> targets;
    targets.reserve(csv::c_classCount);
    for (std::size_t i = 0; i < csv::c_classCount; ++i) {
        targets.push_back(csv::ResultVector(i));
    }

    std::vector<std::size_t> indices(trainDataset.images.size());
    std::iota(indices.begin(), indices.end(), std::size_t{0});

    if (indices.size() <= c_validationSize) {
        std::cerr << "Error: " << indices.size() << " training images, need more than " << c_validationSize
                  << " for the validation split\n";
        return 1;
    }

    std::shuffle(indices.begin(), indices.end(), gen);

    const auto split = indices.end() - static_cast<std::ptrdiff_t>(c_validationSize);
    const std::vector<std::size_t> trainIndices(indices.begin(), split);
    const std::vector<std::size_t> validationIndices(split, indices.end());

    std::cout << "train " << trainIndices.size() << ", validation " << validationIndices.size()
              << ", first train indices";
    for (std::size_t i = 0; i < 5; ++i) {
        std::cout << ' ' << trainIndices[i];
    }
    std::cout << '\n';

    return 0;
}
