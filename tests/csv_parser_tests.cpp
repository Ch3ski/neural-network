#include "data/csv_parser.h"
#include "test_utils.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

/// Folder for the fixture files, created by main() and removed at the end
static const std::filesystem::path c_fixtureDir =
    std::filesystem::temp_directory_path() / "pv021_csv_parser_tests";

/// @brief Writes a fixture file into c_fixtureDir
/// @param name    File name inside the folder
/// @param content Whole content of the file, newlines included
/// @return Path of the file, ready to pass to the csv functions
static std::string write_fixture(const std::string &name,
                                 const std::string &content) {
  const std::filesystem::path path = c_fixtureDir / name;
  std::ofstream file(path);
  file << content;
  return path.string();
}

/// @brief Builds one line of a vector file without the newline: the given
///        first values, then zeros up to count values, separated by commas
/// @param first Values at the start of the line
/// @param count Number of values on the line, c_imageSize for a valid line
static std::string image_line(const std::vector<std::string> &first,
                              std::size_t count = csv::c_imageSize) {
  std::string line;
  for (std::size_t i = 0; i < count; ++i) {
    if (i > 0) {
      line += ',';
    }
    line += i < first.size() ? first[i] : "0";
  }
  return line;
}

/// @brief Checks that function throws std::runtime_error whose message
///        contains expected, prints the message if not
static void check_error(const std::function<void()> &function,
                        const std::string &expected) {
  try {
    function();
    CHECK(!"no exception thrown");
    std::printf("  expected an error containing \"%s\"\n", expected.c_str());
  } catch (const std::runtime_error &error) {
    const std::string message = error.what();
    const bool contains = message.find(expected) != std::string::npos;
    CHECK(contains);
    if (!contains) {
      std::printf("  message \"%s\" does not contain \"%s\"\n", message.c_str(),
                  expected.c_str());
    }
  }
}

/// @brief Checks that reading a vector file with this single line fails with
///        a message containing expected
static void check_image_error(const std::string &line,
                              const std::string &expected) {
  const std::string path = write_fixture("bad_image.csv", line + "\n");
  check_error([&] { csv::ReadImages(path); }, expected);
}

/// @brief Checks that reading a label file with this single line fails with
///        a message containing expected
static void check_label_error(const std::string &line,
                              const std::string &expected) {
  const std::string path = write_fixture("bad_label.csv", line + "\n");
  check_error([&] { csv::ReadLabels(path); }, expected);
}

/// @brief Every line becomes one image of c_imageSize values divided by 255
static void test_read_images_scales_pixels() {
  const std::string path = write_fixture(
      "images.csv",
      image_line({"0", "255", "51"}) + "\n" +
          image_line(std::vector<std::string>(csv::c_imageSize, "255")) + "\n");

  const std::vector<linalg::Vector> images = csv::ReadImages(path);
  CHECK(images.size() == 2);
  CHECK(images[0].size() == csv::c_imageSize);
  CHECK(images[1].size() == csv::c_imageSize);

  CHECK_NEAR(images[0][0], 0.0);
  CHECK_NEAR(images[0][1], 1.0);
  CHECK_NEAR(images[0][2], 0.2); // 51 / 255
  CHECK_NEAR(images[0][3], 0.0); // the zeros filled in by image_line
  CHECK_NEAR(images[1][0], 1.0);
  CHECK_NEAR(images[1][csv::c_imageSize - 1], 1.0);
}

/// @brief The last line without a newline is read too, empty lines are skipped
static void test_read_images_last_line_and_empty_lines() {
  const std::string path =
      write_fixture("images_gaps.csv", "\n" + image_line({"1"}) + "\n\n" +
                                           image_line({"2"})); // no final \n

  const std::vector<linalg::Vector> images = csv::ReadImages(path);
  CHECK(images.size() == 2);
  CHECK_NEAR(images[0][0], 1.0 / 255.0);
  CHECK_NEAR(images[1][0], 2.0 / 255.0);
}

/// @brief Every kind of bad image line is reported, with what is wrong
static void test_read_images_errors() {
  check_image_error(image_line({}, csv::c_imageSize + 1),
                    "more than 784 values");
  check_image_error(image_line({}, 3), "3 values, expected 784");
  check_image_error(image_line({"0", "256"}), "value 2 is 256, not 0-255");
  check_image_error(image_line({"-1"}), "value 1 is -1, not 0-255");
  check_image_error(image_line({"x"}), "value 1 is not an integer");
  check_image_error(image_line({" 1"}), "value 1 is not an integer");
  check_image_error(image_line({"1.5"}), "expected ',' after value 1");
  check_image_error(image_line({}) + ",", "value 785 is not an integer");
}

/// @brief A file of only empty lines is not an error, it has no images
static void test_read_images_only_empty_lines() {
  const std::string path = write_fixture("images_empty.csv", "\n\n");
  CHECK(csv::ReadImages(path).empty());
}

/// @brief The message names the file and the line of the error
static void test_read_images_error_names_file_and_line() {
  const std::string path =
      write_fixture("images_line3.csv", image_line({}) + "\n" + image_line({}) +
                                            "\n" + image_line({}, 5) + "\n");
  check_error([&] { csv::ReadImages(path); }, path + ":3: ");
}

/// @brief Every line becomes one label, empty lines are skipped
static void test_read_labels() {
  const std::string path = write_fixture("labels.csv", "0\n9\n\n3");

  const std::vector<std::size_t> labels = csv::ReadLabels(path);
  CHECK(labels.size() == 3);
  CHECK(labels[0] == 0);
  CHECK(labels[1] == 9);
  CHECK(labels[2] == 3);
}

/// @brief Every kind of bad label line is reported, with what is wrong
static void test_read_labels_errors() {
  check_label_error("10", "label 10 is not 0-9");
  check_label_error("-1", "label -1 is not 0-9");
  check_label_error("a", "'a' is not a single integer");
  check_label_error("3,4", "'3,4' is not a single integer");
  check_label_error("3 ", "'3 ' is not a single integer");
}

/// @brief A file that does not exist is reported for images and labels
static void test_missing_file() {
  const std::string path = (c_fixtureDir / "missing.csv").string();
  check_error([&] { csv::ReadImages(path); }, "cannot open " + path);
  check_error([&] { csv::ReadLabels(path); }, "cannot open " + path);
}

/// @brief LoadDataset pairs the images with their labels in file order
static void test_load_dataset() {
  const std::string images = write_fixture(
      "set_images.csv", image_line({"255"}) + "\n" + image_line({"0"}) + "\n");
  const std::string labels = write_fixture("set_labels.csv", "7\n2\n");

  const csv::Dataset dataset = csv::LoadDataset(images, labels);
  CHECK(dataset.images.size() == 2);
  CHECK(dataset.labels.size() == 2);
  CHECK_NEAR(dataset.images[0][0], 1.0);
  CHECK(dataset.labels[0] == 7);
  CHECK_NEAR(dataset.images[1][0], 0.0);
  CHECK(dataset.labels[1] == 2);
}

/// @brief A different number of images and labels is reported with both counts
static void test_load_dataset_count_mismatch() {
  const std::string images =
      write_fixture("mismatch_images.csv", image_line({}) + "\n");
  const std::string labels = write_fixture("mismatch_labels.csv", "1\n2\n");

  check_error([&] { csv::LoadDataset(images, labels); },
              "has 1 images but " + labels + " has 2 labels");
}

/// @brief ResultVector is the one-hot target: zeros and a 1 at the label
static void test_result_vector() {
  for (std::size_t label = 0; label < csv::c_classCount; ++label) {
    const linalg::Vector target = csv::ResultVector(label);
    CHECK(target.size() == csv::c_classCount);
    for (std::size_t i = 0; i < target.size(); ++i) {
      CHECK_NEAR(target[i], i == label ? 1.0 : 0.0);
    }
  }
}

/// @brief Written predictions read back with ReadLabels give the same digits,
///        so the file has the format of the label files
static void test_write_predictions_round_trip() {
  const std::string path = (c_fixtureDir / "predictions.csv").string();
  const std::vector<std::size_t> predictions{0, 9, 3, 3, 7};

  csv::WritePredictions(path, predictions);
  CHECK(csv::ReadLabels(path) == predictions);
}

/// @brief Writing replaces an existing file, it does not append to it
static void test_write_predictions_replaces_file() {
  const std::string path = write_fixture("replaced.csv", "1\n2\n3\n4\n");

  const std::vector<std::size_t> predictions{5, 6};
  csv::WritePredictions(path, predictions);
  CHECK(csv::ReadLabels(path) == predictions);
}

/// @brief No predictions give an empty file
static void test_write_predictions_empty() {
  const std::string path = (c_fixtureDir / "empty_predictions.csv").string();

  csv::WritePredictions(path, {});
  CHECK(std::filesystem::file_size(path) == 0);
}

/// @brief A path in a folder that does not exist is reported
static void test_write_predictions_missing_folder() {
  const std::string path =
      (c_fixtureDir / "no_such_folder" / "predictions.csv").string();
  check_error([&] { csv::WritePredictions(path, {1}); },
              "Cannot write: " + path);
}

int main() {
  std::filesystem::create_directories(c_fixtureDir);

  RUN(test_read_images_scales_pixels);
  RUN(test_read_images_last_line_and_empty_lines);
  RUN(test_read_images_errors);
  RUN(test_read_images_only_empty_lines);
  RUN(test_read_images_error_names_file_and_line);
  RUN(test_read_labels);
  RUN(test_read_labels_errors);
  RUN(test_missing_file);
  RUN(test_load_dataset);
  RUN(test_load_dataset_count_mismatch);
  RUN(test_result_vector);
  RUN(test_write_predictions_round_trip);
  RUN(test_write_predictions_replaces_file);
  RUN(test_write_predictions_empty);
  RUN(test_write_predictions_missing_folder);

  std::filesystem::remove_all(c_fixtureDir);
  return test::summary();
}
