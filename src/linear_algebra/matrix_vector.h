#pragma once

#include "linear_algebra/matrix.h"
#include "linear_algebra/vector.h"

#include <cassert>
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

/// @brief Moves a vector in place by a scaled step: point += scale · move,
///        no temporary vector is created
///        For gradient descent pass the gradient as move and a negative scale (−η / n),
///        the point then moves against the gradient, towards a lower error
/// @param point Vector that is changed, e.g. the biases b
/// @param move  Direction of the step, e.g. the bias gradient db
/// @param scale Factor the step is multiplied by
/// @pre point.size() == move.size()
inline void ApplyMove(Vector &point, const Vector &move, const double scale)
{
    assert(point.size() == move.size() && "ApplyMove: vector point and move need to have same size");

    for (std::size_t i = 0; i < point.size(); ++i) {
        point[i] += move[i] * scale;
    }
}

/// @brief Moves a matrix in place by a scaled step: point += scale · move,
///        element by element, no temporary matrix is created
///        For gradient descent pass the gradient as move and a negative scale (−η / n),
///        the point then moves against the gradient, towards a lower error
/// @param point Matrix that is changed, e.g. the weights W
/// @param move  Direction of the step, e.g. the weight gradient dW
/// @param scale Factor the step is multiplied by
/// @pre point.rows() == move.rows() and point.cols() == move.cols()
inline void ApplyMove(Matrix &point, const Matrix &move, const double scale)
{
    assert(point.rows() == move.rows() && "ApplyMove: matrix point and move need to have same rows");
    assert(point.cols() == move.cols() && "ApplyMove: matrix point and move need to have same columns");

    for (std::size_t i = 0; i < point.size(); ++i) {
        point(i) += move(i) * scale;
    }
}

} // namespace linalg
