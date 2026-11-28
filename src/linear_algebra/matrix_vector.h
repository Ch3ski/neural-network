#pragma once

#include "linear_algebra/matrix.h"
#include "linear_algebra/vector.h"

#include <cassert>
#include <cmath>
#include <cstddef>

/// Operations that combine a Matrix with a Vector.
/// Results are written into a preallocated output (vector or matrix) instead of being returned.
namespace linalg
{

/// @brief Multiplies matrix by vector, out = matrix · vector
/// @param matrix Matrix W, size rows × cols
/// @param vector Vector x, size cols
/// @param out    Vector the result is written into, size rows
/// @pre matrix.cols() == vector.size() and matrix.rows() == out.size()
inline void Multiply(const Matrix &matrix, const Vector &vector, Vector &out)
{
    assert(matrix.cols() == vector.size() && "Multiply: matrix columns differ from vector size");
    assert(matrix.rows() == out.size() && "Multiply: matrix rows differ from out size");
    assert(&vector != &out && "Multiply: out must not be the input vector");

    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        out[row] = 0.0;
        for (std::size_t column = 0; column < matrix.cols(); ++column) {
            out[row] += matrix(row, column) * vector[column];
        }
    }
}

/// @brief Multiplies the transposed matrix by vector, out = matrixᵀ · vector,
///        without building the transposed matrix
///        Used in backpropagation to pass the deltas of the layer above back through its weights
/// @param matrix Matrix W, size rows × cols
/// @param vector Vector δ, size rows
/// @param out    Vector the result is written into, size cols
/// @pre matrix.rows() == vector.size() and matrix.cols() == out.size()
inline void MultiplyTranspose(const Matrix &matrix, const Vector &vector, Vector &out)
{
    assert(matrix.rows() == vector.size() && "MultiplyTranspose: matrix rows differ from vector size");
    assert(matrix.cols() == out.size() && "MultiplyTranspose: matrix cols differ from out size");
    assert(&vector != &out && "MultiplyTranspose: out must not be the input vector");

    out.reset();

    // Row-major: walking along a row reads memory in order, so the rows are the
    // outer loop and each row adds its share vector[row] · W(row, ·) to out
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        const double factor = vector[row];
        for (std::size_t column = 0; column < matrix.cols(); ++column) {
            out[column] += matrix(row, column) * factor;
        }
    }
}

/// @brief Adds the outer product of two vectors to a matrix, in place:
///        out(i, j) += v1[i] · v2[j], no temporary matrix is created
/// @param v1  Vector picking the row, size out.rows()
/// @param v2  Vector picking the column, size out.cols()
/// @param out Matrix the outer product is added to
/// @pre out.rows() == v1.size() and out.cols() == v2.size()
inline void AddOuterProduct(const Vector &v1, const Vector &v2, Matrix &out)
{
    assert(out.rows() == v1.size() && "AddOuterProduct: matrix rows differ from v1 size");
    assert(out.cols() == v2.size() && "AddOuterProduct: matrix cols differ from v2 size");

    for (std::size_t i = 0; i < out.rows(); ++i) {
        for (std::size_t j = 0; j < out.cols(); ++j) {
            out(i, j) += v1[i] * v2[j];
        }
    }
}

/// @brief Moves a vector in place by one Adam step, element by element:
///        point −= η · m̂ / (√v̂ + ε), with the corrected moments m̂ = m / c₁ and
///        v̂ = v / c₂ computed per element, no temporary vector is created
///        The stored moments are only read, they stay uncorrected
/// @param point            Vector that is changed, e.g. the biases b
/// @param firstMoment      Running average m of the gradient
/// @param secondMoment     Running average v of the squared gradient
/// @param learningRate     Learning rate η, the size of the step
/// @param firstCorrection  c₁ = 1 − β₁ᵗ, the divisor that corrects m for starting at 0
/// @param secondCorrection c₂ = 1 − β₂ᵗ, the divisor that corrects v for starting at 0
/// @param epsilon          ε added to √v̂, keeps the division finite when v̂ is 0
/// @pre point, firstMoment and secondMoment have the same size
inline void ApplyMove(Vector &point, const Vector &firstMoment, const Vector &secondMoment, const double learningRate,
                      const double firstCorrection, const double secondCorrection, const double epsilon)
{
    assert(point.size() == firstMoment.size() && "ApplyMove: vector point and first moment need to have same size");
    assert(point.size() == secondMoment.size() && "ApplyMove: vector point and second moment need to have same size");

    for (std::size_t i = 0; i < point.size(); ++i) {
        const double correctedFirstMoment = firstMoment[i] / firstCorrection;
        const double correctedSecondMoment = secondMoment[i] / secondCorrection;
        point[i] -= learningRate * correctedFirstMoment / (std::sqrt(correctedSecondMoment) + epsilon);
    }
}

/// @brief Moves a matrix in place by one Adam step, element by element:
///        point −= η · m̂ / (√v̂ + ε), with the corrected moments m̂ = m / c₁ and
///        v̂ = v / c₂ computed per element, no temporary matrix is created
///        The stored moments are only read, they stay uncorrected
/// @param point            Matrix that is changed, e.g. the weights W
/// @param firstMoment      Running average m of the gradient
/// @param secondMoment     Running average v of the squared gradient
/// @param learningRate     Learning rate η, the size of the step
/// @param firstCorrection  c₁ = 1 − β₁ᵗ, the divisor that corrects m for starting at 0
/// @param secondCorrection c₂ = 1 − β₂ᵗ, the divisor that corrects v for starting at 0
/// @param epsilon          ε added to √v̂, keeps the division finite when v̂ is 0
/// @pre point, firstMoment and secondMoment have the same rows and columns
inline void ApplyMove(Matrix &point, const Matrix &firstMoment, const Matrix &secondMoment, const double learningRate,
                      const double firstCorrection, const double secondCorrection, const double epsilon)
{
    assert(point.rows() == firstMoment.rows() && "ApplyMove: matrix point and first moment need to have same rows");
    assert(point.cols() == firstMoment.cols() && "ApplyMove: matrix point and first moment need to have same columns");
    assert(point.rows() == secondMoment.rows() && "ApplyMove: matrix point and second moment need to have same rows");
    assert(point.cols() == secondMoment.cols() && "ApplyMove: matrix point and second moment need to have same columns");

    for (std::size_t i = 0; i < point.size(); ++i) {
        const double correctedFirstMoment = firstMoment(i) / firstCorrection;
        const double correctedSecondMoment = secondMoment(i) / secondCorrection;
        point(i) -= learningRate * correctedFirstMoment / (std::sqrt(correctedSecondMoment) + epsilon);
    }
}

/// @brief Updates a running average in place, element by element:
///        moment = (1 − factor) · moment + factor · sampleᵖ, the exponential
///        moving average of the power p of the samples
///        With p = 1 it is the Adam first moment m, with p = 2 the second moment v
///        p = 1 and p = 2 are computed with plain multiplication, any other
///        power falls back to the much slower std::pow
/// @param moment Running average that is changed, e.g. m or v of the biases
/// @param sample New value it moves towards, e.g. the averaged bias gradient g
/// @param factor Share of the new sample, 1 − β for an Adam decay β
/// @param power  Power p the sample is raised to, the order of the moment
/// @pre moment.size() == sample.size()
inline void UpdateMoment(Vector &moment, const Vector &sample, const double factor, const std::size_t power)
{
    assert(moment.size() == sample.size() && "UpdateMoment: vector moment and sample need to have same size");

    for (std::size_t i = 0; i < moment.size(); ++i) {
        if (power == 1) {
            moment[i] = (1 - factor) * moment[i] + factor * sample[i];
        } else if (power == 2) {
            moment[i] = (1 - factor) * moment[i] + factor * sample[i] * sample[i];
        } else {
            moment[i] = (1 - factor) * moment[i] + factor * std::pow(sample[i], power);
        }
    }
}

/// @brief Updates a running average in place, element by element:
///        moment = (1 − factor) · moment + factor · sampleᵖ, the exponential
///        moving average of the power p of the samples
///        With p = 1 it is the Adam first moment m, with p = 2 the second moment v
///        p = 1 and p = 2 are computed with plain multiplication, any other
///        power falls back to the much slower std::pow
/// @param moment Running average that is changed, e.g. m or v of the weights
/// @param sample New value it moves towards, e.g. the averaged weight gradient g
/// @param factor Share of the new sample, 1 − β for an Adam decay β
/// @param power  Power p the sample is raised to, the order of the moment
/// @pre moment and sample have the same rows and columns
inline void UpdateMoment(Matrix &moment, const Matrix &sample, const double factor, const std::size_t power)
{
    assert(moment.rows() == sample.rows() && "UpdateMoment: matrix moment and sample need to have same rows");
    assert(moment.cols() == sample.cols() && "UpdateMoment: matrix moment and sample need to have same columns");

    for (std::size_t i = 0; i < moment.size(); ++i) {
        if (power == 1) {
            moment(i) = (1 - factor) * moment(i) + factor * sample(i);
        } else if (power == 2) {
            moment(i) = (1 - factor) * moment(i) + factor * sample(i) * sample(i);
        } else {
            moment(i) = (1 - factor) * moment(i) + factor * std::pow(sample(i), power);
        }
    }
}

} // namespace linalg
