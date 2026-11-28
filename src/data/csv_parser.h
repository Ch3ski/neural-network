#pragma once

#include "linear_algebra/vector.h"

#include <cstddef>
#include <string>
#include <vector>

/// Loading of the Fashion-MNIST CSV files.
///
/// Vector files have one image per line: 784 integers 0–255 separated by commas,
/// no header. Label files have one integer 0–9 per line. Line i of a label file
/// belongs to line i of the vector file.
/// Bad input (missing file, wrong number of values, value out of range) throws
/// std::runtime_error naming the file and line.
namespace csv
{

/// Number of pixels in one image, 28 × 28, the size of the network input
inline constexpr std::size_t c_imageSize = 28l * 28l;
/// Number of classes, the labels are 0 to c_classCount − 1
inline constexpr std::size_t c_classCount = 10;
/// Largest pixel value in the files, pixels are divided by it
inline constexpr int c_maxPixel = 255;

/// Images and their labels, in the order of the files.
/// Invariant (ensured by LoadDataset): images.size() == labels.size() and every
/// image has c_imageSize values in [0, 1].
/// The training set is about 376 MB, pass it by const reference, not by value.
struct Dataset {
    /// One vector per image, pixels scaled from 0–255 to 0–1
    std::vector<linalg::Vector> images;
    /// The digit 0–9 of each image
    std::vector<std::size_t> labels;
};

/// @brief Reads a vector file: every line becomes one image of c_imageSize values,
///        each pixel divided by c_maxPixel so it lies in [0, 1]
///        Empty lines are skipped
/// @param path Path to the CSV file, e.g. "data/fashion_mnist_train_vectors.csv"
/// @return The images in the order of the lines
/// @throw std::runtime_error if the file cannot be opened, a line does not have
///        exactly c_imageSize values, or a value is not an integer 0–255
std::vector<linalg::Vector> ReadImages(const std::string &path);

/// @brief Reads a label file: one digit per line
///        Empty lines are skipped
/// @param path Path to the CSV file, e.g. "data/fashion_mnist_train_labels.csv"
/// @return The labels in the order of the lines
/// @throw std::runtime_error if the file cannot be opened or a line is not a
///        single integer 0 to c_classCount − 1
std::vector<std::size_t> ReadLabels(const std::string &path);

/// @brief Reads a vector file and its label file into one dataset
/// @param vectorsPath Path to the vector file
/// @param labelsPath  Path to the label file
/// @return The images and labels, the same number of each
/// @throw std::runtime_error on any error of ReadImages or ReadLabels, or if the
///        two files have a different number of lines
Dataset LoadDataset(const std::string &vectorsPath, const std::string &labelsPath);

/// @brief Writes predictions in the format of the label files: one digit per
///        line, nothing else, so line i is the prediction for image i
///        The file is created, or replaced if it exists
/// @param path        Path of the file, e.g. "test_predictions.csv"
/// @param predictions Predicted class of every image, in the order of the images
/// @throw std::runtime_error if the file cannot be opened or writing fails
void WritePredictions(const std::string &path, const std::vector<std::size_t> &predictions);

/// @brief Creates the one-hot target vector of a label: c_classCount zeros and
///        a 1 at index label, the target t for a softmax output layer
/// @param label Digit 0 to c_classCount − 1
/// @return Vector of size c_classCount
/// @pre label < c_classCount (labels from ReadLabels are already checked)
linalg::Vector ResultVector(std::size_t label);

} // namespace csv
