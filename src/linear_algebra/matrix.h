#pragma once

#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <vector>

namespace linalg
{

/// @brief Dense matrix of doubles stored row-major in one contiguous block:
///        row 0 first, then row 1, and so on
///        Used for weight matrices W and their gradients dW
class Matrix
{
public:
    /// Values of one row, used by the list constructor
    using RowList = std::initializer_list<double>;

    /// @brief Creates a rows × cols matrix with every element set to value
    /// @param rows  Number of rows
    /// @param cols  Number of columns
    /// @param value Initial value of every element
    explicit Matrix(std::size_t rows, std::size_t cols, double value);

    /// @brief Creates a matrix from a list of rows, e.g. {{1, 2}, {3, 4}}
    /// @param data Rows in order, each row's values in order
    /// @pre All rows have the same length
    explicit Matrix(std::initializer_list<RowList> data);

    /// @brief Returns the total number of elements
    /// @return rows() · cols()
    std::size_t size() const;

    /// @brief Returns the number of rows
    /// @return Number of rows
    std::size_t rows() const;

    /// @brief Returns the number of columns
    /// @return Number of columns
    std::size_t cols() const;

    /// @brief Accesses element i of the row-major storage for reading or writing,
    ///        i = row · cols() + column, for loops that do not care about rows and columns
    /// @param i Flat index of the element
    /// @return Reference to the element
    /// @warning No bounds check: i must be smaller than size()
    double &operator()(std::size_t i);

    /// @brief Accesses element i of the row-major storage of a const matrix, read-only,
    ///        i = row · cols() + column
    /// @param i Flat index of the element
    /// @return Const reference to the element
    /// @warning No bounds check: i must be smaller than size()
    const double &operator()(std::size_t i) const;

    /// @brief Accesses the element at (row, column) for reading or writing
    /// @param row    Row index
    /// @param column Column index
    /// @return Reference to the element
    /// @warning No bounds check: row < rows() and column < cols() must hold
    double &operator()(std::size_t row, std::size_t column);

    /// @brief Accesses the element at (row, column) of a const matrix, read-only
    /// @param row    Row index
    /// @param column Column index
    /// @return Const reference to the element
    /// @warning No bounds check: row < rows() and column < cols() must hold
    const double &operator()(std::size_t row, std::size_t column) const;

    /// @brief Sets every element to 0, the size stays the same and nothing is reallocated
    ///        Used to clear the accumulated weight gradient after a learning step
    void reset();

    /* OPERATIONS */
    /// @brief Divides every element by scalar, in place
    /// @param scalar Divisor
    /// @return Reference to this matrix
    Matrix &operator/=(double scalar);

private:
    /// Number of rows
    std::size_t m_rows;
    /// Number of columns
    std::size_t m_cols;
    /// All elements, row-major, size m_rows · m_cols
    std::vector<double> m_data;
};

inline Matrix::Matrix(std::size_t rows, std::size_t cols, double value)
    : m_rows{rows}
    , m_cols{cols}
    , m_data(rows * cols, value)
{
}

inline Matrix::Matrix(std::initializer_list<RowList> data)
    : m_rows{data.size()}
    , m_cols{data.size() == 0 ? 0 : data.begin()->size()}
{
    // Row-major: append each row's values after the previous row
    m_data.reserve(m_rows * m_cols);
    for (const RowList &row : data) {
        assert(row.size() == m_cols && "Matrix: all rows must have the same length");

        m_data.insert(m_data.end(), row.begin(), row.end());
    }
}

inline std::size_t Matrix::size() const
{
    return m_data.size();
}

inline std::size_t Matrix::rows() const
{
    return m_rows;
}

inline std::size_t Matrix::cols() const
{
    return m_cols;
}

inline double &Matrix::operator()(std::size_t i)
{
    return m_data[i];
}

inline const double &Matrix::operator()(std::size_t i) const
{
    return m_data[i];
}

inline double &Matrix::operator()(std::size_t row, std::size_t column)
{
    // Row-major: skip row full rows, then move column elements into the row
    return m_data[row * m_cols + column];
}

inline const double &Matrix::operator()(std::size_t row, std::size_t column) const
{
    return m_data[row * m_cols + column];
}

inline void Matrix::reset()
{
    for (double &value : m_data) {
        value = 0.0;
    }
}

inline Matrix &Matrix::operator/=(double scalar)
{
    for (double &value : m_data) {
        value /= scalar;
    }
    return *this;
}

} // namespace linalg
