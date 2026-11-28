#include "data/csv_parser.h"
#include "linear_algebra/vector.h"
#include "neural_network/activation_functions.h"
#include "neural_network/layer.h"
#include "neural_network/network.h"
#include "training/training.h"

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

/// Seed of the generator for the initial weights, the split and the shuffles,
/// one of the values the assignment allows (0, 1, 2, 3, 42)
constexpr unsigned int c_seed = 42;
/// Number of training images held back for validation, the rest is trained on
constexpr std::size_t c_validationSize = 6000;
/// Number of passes over the training samples
constexpr int c_epochs = 100;
/// Number of samples per mini-batch, a learning step after each batch
constexpr std::size_t c_batchSize = 32;
/// Learning rate η of every Adam step, about how far each weight moves per step
constexpr double c_learningRate = 0.001;
/// Adam β₁: share of the old first moment m kept in each step (the paper's default)
constexpr double c_firstMomentDecay = 0.9;
/// Adam β₂: share of the old second moment v kept in each step (the paper's default)
constexpr double c_secondMomentDecay = 0.999;
/// Adam ε: keeps the division by √v̂ finite when v̂ is 0 (the paper's default)
constexpr double c_epsilon = 1e-8;

/// @brief Seconds since start, for the timing output
static double SecondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

int main()
{
    // Start of the whole run, for the total time printed at the end
    const auto programStart = std::chrono::steady_clock::now();

    // Fixed-point output for every number printed below, set once here
    std::cout << std::fixed;
    std::mt19937 gen(c_seed);

    const nn::NetworkDescription desc{
        .inputSize = csv::c_imageSize,
        .layers = std::vector<nn::LayerSpec>{
            nn::LayerSpec{.activation = actifunc::Type::ReLu, .neurons = 128},
            nn::LayerSpec{.activation = actifunc::Type::Softmax, .neurons = csv::c_classCount}}};
    nn::Network network(gen, desc);

    /** TRAINING **/
    csv::Dataset trainDataset;
    std::vector<linalg::Vector> targets;
    training::Split split;

    try {
        const auto loadStart = std::chrono::steady_clock::now();
        trainDataset = csv::LoadDataset("data/fashion_mnist_train_vectors.csv", "data/fashion_mnist_train_labels.csv");
        targets = training::TargetsFromLabels(trainDataset.labels);
        split = training::SplitIndices(trainDataset.images.size(), c_validationSize, gen);

        std::cout << "Loaded " << trainDataset.images.size() << " training images in " << std::setprecision(2)
                  << SecondsSince(loadStart) << " s, training on " << split.train.size() << ", validating on "
                  << split.validation.size() << '\n';

    } catch (const std::runtime_error &err) {
        std::cerr << "Error while preparing the data: " << err.what() << '\n';
        return EXIT_FAILURE;
    }

    const nn::LearningSettings settings{
        .batchSize = c_batchSize,
        .learningRate = c_learningRate,
        .firstMomentDecay = c_firstMomentDecay,
        .secondMomentDecay = c_secondMomentDecay,
        .epsilon = c_epsilon};
    const auto trainingStart = std::chrono::steady_clock::now();

    for (int epoch = 1; epoch <= c_epochs; ++epoch) {
        const auto epochStart = std::chrono::steady_clock::now();
        const double trainLoss = network.train(trainDataset.images, targets, split.train, settings, gen);
        const double epochSeconds = SecondsSince(epochStart);

        const training::Evaluation validation =
            training::Evaluate(network, trainDataset.images, targets, split.validation);

        std::cout << "Epoch " << std::setw(2) << epoch << ": " << std::setprecision(1) << epochSeconds
                  << " s, train loss " << std::setprecision(4) << trainLoss << ", validation loss "
                  << validation.loss << ", validation accuracy " << std::setprecision(2)
                  << 100.0 * validation.accuracy << " %" << '\n';
    }

    std::cout << "Training took " << std::setprecision(1) << SecondsSince(trainingStart) << " s" << '\n';

    /** TESTING **/
    std::vector<linalg::Vector> testImages;
    try {
        testImages = csv::ReadImages("data/fashion_mnist_test_vectors.csv");

    } catch (const std::runtime_error &err) {
        std::cerr << "Error while loading the test images: " << err.what() << '\n';
        return EXIT_FAILURE;
    }

    // One prediction for every line of each vector file, validation images included
    const auto predictionStart = std::chrono::steady_clock::now();
    const std::vector<std::size_t> trainPredictions = training::Predict(network, trainDataset.images);
    const std::vector<std::size_t> testPredictions = training::Predict(network, testImages);

    try {
        csv::WritePredictions("train_predictions.csv", trainPredictions);
        csv::WritePredictions("test_predictions.csv", testPredictions);

    } catch (const std::runtime_error &err) {
        std::cerr << "Error while writing the predictions: " << err.what() << '\n';
        return EXIT_FAILURE;
    }

    std::cout << "Predicted and wrote " << trainPredictions.size() << " training and " << testPredictions.size()
              << " test predictions in " << std::setprecision(1) << SecondsSince(predictionStart) << " s" << '\n';

    std::cout << "Total time " << std::setprecision(1) << SecondsSince(programStart) << " s" << '\n';
    return EXIT_SUCCESS;
}
