#pragma once

#include "dqmc/gpu_real.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace dqmc::gpu {

class CudaError : public std::runtime_error {
 public:
  CudaError(std::string operation, cudaError_t status);

  const std::string& operation() const noexcept { return operation_; }
  cudaError_t code() const noexcept { return code_; }

 private:
  std::string operation_;
  cudaError_t code_;
};

class MatrixShapeError : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

class PermutationError : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

class NonFinitePivotError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

template <typename Real>
class DeviceMatrix {
  static_assert(std::is_same_v<Real, double> ||
                std::is_same_v<Real, DoubleDouble>);

 public:
  explicit DeviceMatrix(std::size_t n);
  DeviceMatrix(std::size_t rows, std::size_t columns);
  ~DeviceMatrix() noexcept;

  DeviceMatrix(const DeviceMatrix&) = delete;
  DeviceMatrix& operator=(const DeviceMatrix&) = delete;
  DeviceMatrix(DeviceMatrix&& other) noexcept;
  DeviceMatrix& operator=(DeviceMatrix&& other);

  static DeviceMatrix from_host(std::size_t n,
                                const std::vector<double>& host);
  static DeviceMatrix from_host(std::size_t rows, std::size_t columns,
                                const std::vector<double>& host);
  static DeviceMatrix from_host_native(std::size_t n,
                                       const std::vector<Real>& host);
  static DeviceMatrix from_host_native(std::size_t rows, std::size_t columns,
                                       const std::vector<Real>& host);
  static DeviceMatrix identity(std::size_t n);

  void copy_from_host(const std::vector<double>& host);
  void copy_from_host_native(const std::vector<Real>& host);
  std::vector<Real> to_host() const;

  void reset();
  std::size_t rows() const noexcept { return rows_; }
  std::size_t columns() const noexcept { return columns_; }
  std::size_t size() const noexcept { return rows_ * columns_; }
  Real* data() noexcept { return data_; }
  const Real* data() const noexcept { return data_; }

 private:
  std::size_t rows_ = 0;
  std::size_t columns_ = 0;
  Real* data_ = nullptr;
};

template <typename Real>
class DeviceVector {
  static_assert(std::is_same_v<Real, double> ||
                std::is_same_v<Real, DoubleDouble>);

 public:
  explicit DeviceVector(std::size_t size);
  ~DeviceVector() noexcept;

  DeviceVector(const DeviceVector&) = delete;
  DeviceVector& operator=(const DeviceVector&) = delete;
  DeviceVector(DeviceVector&& other) noexcept;
  DeviceVector& operator=(DeviceVector&& other);

  static DeviceVector from_host(const std::vector<double>& host);
  static DeviceVector from_host_native(const std::vector<Real>& host);

  void copy_from_host(const std::vector<double>& host);
  void copy_from_host_native(const std::vector<Real>& host);
  std::vector<Real> to_host() const;

  void reset();
  std::size_t size() const noexcept { return size_; }
  Real* data() noexcept { return data_; }
  const Real* data() const noexcept { return data_; }

 private:
  std::size_t size_ = 0;
  Real* data_ = nullptr;
};

template <typename Real>
struct Pivot {
  std::size_t row = 0;
  std::size_t column = 0;
  std::size_t flat_index = 0;
  Real magnitude{};
};

template <typename Real>
void set_identity(DeviceMatrix<Real>& matrix);

template <typename Real>
void add(const DeviceMatrix<Real>& a, const DeviceMatrix<Real>& b,
         DeviceMatrix<Real>& output);

template <typename Real>
void matmul(const DeviceMatrix<Real>& a, const DeviceMatrix<Real>& b,
            DeviceMatrix<Real>& output, bool transpose_left = false);

template <typename Real>
void scale_rows(const DeviceMatrix<Real>& input,
                const DeviceVector<Real>& factors,
                DeviceMatrix<Real>& output);

template <typename Real>
void scale_cols(const DeviceMatrix<Real>& input,
                const DeviceVector<Real>& factors,
                DeviceMatrix<Real>& output);

template <typename Real>
void swap_rows(DeviceMatrix<Real>& matrix, std::size_t first,
               std::size_t second);

template <typename Real>
void swap_columns(DeviceMatrix<Real>& matrix, std::size_t first,
                  std::size_t second);

// output(i,j) = input(permutation[i],j).
template <typename Real>
void apply_row_permutation(const DeviceMatrix<Real>& input,
                           const std::vector<int>& permutation,
                           DeviceMatrix<Real>& output);

// output(i,j) = input(i,permutation[j]).
template <typename Real>
void apply_column_permutation(const DeviceMatrix<Real>& input,
                              const std::vector<int>& permutation,
                              DeviceMatrix<Real>& output);

template <typename Real>
bool all_finite(const DeviceMatrix<Real>& matrix);

template <typename Real>
Real sum_of_squares(const DeviceMatrix<Real>& matrix);

template <typename Real>
Real frobenius_norm(const DeviceMatrix<Real>& matrix);

// NaN and infinity throw before result is modified. Exact magnitude ties keep
// the lowest flat column-major index.
template <typename Real>
void maximum_absolute_pivot(const DeviceMatrix<Real>& matrix,
                            Pivot<Real>& result);

template <typename Real>
Pivot<Real> maximum_absolute_pivot(const DeviceMatrix<Real>& matrix);

}  // namespace dqmc::gpu
