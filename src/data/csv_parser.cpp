#include "csv_parser.h"

#include <cassert>
#include <charconv>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace csv
{

/// @brief Creates the exception for bad input, with the place of the error
/// @param path       File that contains the error
/// @param lineNumber Line of the error, counted from 1
/// @param message    What is wrong
/// @return Exception with the message "path:line: message"
std::runtime_error InputError(const std::string &path, std::size_t lineNumber, const std::string &message)
{
    return std::runtime_error(path + ":" + std::to_string(lineNumber) + ": " + message);
}

/// @brief Opens a file for reading
/// @param path File to open
/// @return The open stream
/// @throw std::runtime_error if the file cannot be opened
std::ifstream OpenFile(const std::string &path)
{
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("cannot open " + path);
    }
    return file;
}

/// @brief Parses one line of a vector file into an image
///        Goes through the line with std::from_chars: every number must be
///        followed by a comma, or by the end of the line for the last one
/// @param line       The line without the newline
/// @param path       File of the line, for error messages
/// @param lineNumber Number of the line, for error messages
/// @return Image of c_imageSize values, each pixel divided by c_maxPixel
/// @throw std::runtime_error if the line is not exactly c_imageSize integers 0–255
linalg::Vector ParseImageLine(const std::string &line, const std::string &path, std::size_t lineNumber)
{
    linalg::Vector image(c_imageSize, 0.0);

    const char *position = line.data();
    const char *const end = line.data() + line.size();
    std::size_t count = 0;

    while (true) {
        int value = 0;
        const auto [next, error] = std::from_chars(position, end, value);
        if (error != std::errc{}) {
            throw InputError(path, lineNumber, "value " + std::to_string(count + 1) + " is not an integer");
        }
        if (value < 0 || value > c_maxPixel) {
            throw InputError(path, lineNumber,
                             "value " + std::to_string(count + 1) + " is " + std::to_string(value) + ", not 0-255");
        }
        if (count == c_imageSize) {
            throw InputError(path, lineNumber, "more than " + std::to_string(c_imageSize) + " values");
        }

        image[count] = value / static_cast<double>(c_maxPixel);
        ++count;
        position = next;

        if (position == end) {
            break;
        }
        if (*position != ',') {
            throw InputError(path, lineNumber, "expected ',' after value " + std::to_string(count));
        }
        ++position; // skip the comma, a comma at the end makes the next parse fail
    }

    if (count != c_imageSize) {
        throw InputError(path, lineNumber,
                         std::to_string(count) + " values, expected " + std::to_string(c_imageSize));
    }
    return image;
}

/// @brief Parses one line of a label file
/// @param line       The line without the newline
/// @param path       File of the line, for error messages
/// @param lineNumber Number of the line, for error messages
/// @return The label
/// @throw std::runtime_error if the line is not a single integer 0 to c_classCount − 1
std::size_t ParseLabelLine(const std::string &line, const std::string &path, std::size_t lineNumber)
{
    const char *const end = line.data() + line.size();

    int value = 0;
    const auto [next, error] = std::from_chars(line.data(), end, value);
    if (error != std::errc{} || next != end) {
        throw InputError(path, lineNumber, "'" + line + "' is not a single integer");
    }
    if (value < 0 || std::cmp_greater_equal(value, c_classCount)) {
        throw InputError(path, lineNumber, "label " + line + " is not 0-" + std::to_string(c_classCount - 1));
    }
    return static_cast<std::size_t>(value);
}

std::vector<linalg::Vector> ReadImages(const std::string &path)
{
    std::ifstream file = OpenFile(path);

    std::vector<linalg::Vector> images;
    std::string line;
    std::size_t lineNumber = 0;

    while (std::getline(file, line)) {
        ++lineNumber;
        if (line.empty()) {
            continue;
        }
        images.push_back(ParseImageLine(line, path, lineNumber));
    }
    return images;
}

std::vector<std::size_t> ReadLabels(const std::string &path)
{
    std::ifstream file = OpenFile(path);

    std::vector<std::size_t> labels;
    std::string line;
    std::size_t lineNumber = 0;

    while (std::getline(file, line)) {
        ++lineNumber;
        if (line.empty()) {
            continue;
        }
        labels.push_back(ParseLabelLine(line, path, lineNumber));
    }
    return labels;
}

Dataset LoadDataset(const std::string &vectorsPath, const std::string &labelsPath)
{
    Dataset dataset{.images = ReadImages(vectorsPath), .labels = ReadLabels(labelsPath)};

    if (dataset.images.size() != dataset.labels.size()) {
        throw std::runtime_error(vectorsPath + " has " + std::to_string(dataset.images.size()) + " images but " +
                                 labelsPath + " has " + std::to_string(dataset.labels.size()) + " labels");
    }
    return dataset;
}

void WritePredictions(const std::string &path, const std::vector<std::size_t> &predictions)
{
    std::ofstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot write: " + path);
    }

    for (const std::size_t prediction : predictions) {
        file << prediction << '\n';
    }

    // A failed write (e.g. a full disk) does not throw by itself, it only sets
    // the stream state, so check it once after everything is written out
    file.flush();
    if (!file) {
        throw std::runtime_error("Writing to " + path + " failed.");
    }
}

linalg::Vector ResultVector(std::size_t label)
{
    assert(label < c_classCount && "ResultVector: label is not a valid class");

    linalg::Vector target(c_classCount, 0.0);
    target[label] = 1.0;
    return target;
}

} // namespace csv
