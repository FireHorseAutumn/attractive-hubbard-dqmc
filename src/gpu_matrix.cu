#include "dqmc/gpu_matrix.cuh"

#include <limits>
#include <sstream>
#include <utility>

namespace dqmc::gpu {
namespace {

std::string cuda_message(const std::string& operation, cudaError_t status) {
  std::ostringstream message;
  message << operation << ": " << cudaGetErrorName(status) << ": "
          << cudaGetErrorString(status);
  return message.str();
}

void check_cuda(cudaError_t status, const std::string& operation) {
  if (status != cudaSuccess) throw CudaError(operation, status);
}

std::size_t checked_element_count(std::size_t rows, std::size_t columns) {
  if (rows == 0 || columns == 0 || rows != columns) {
    throw MatrixShapeError("DeviceMatrix requires a nonempty square shape");
  }
  if (rows > std::numeric_limits<std::size_t>::max() / columns) {
    throw MatrixShapeError("DeviceMatrix element count overflows size_t");
  }
  return rows * columns;
}

std::size_t checked_bytes(std::size_t count, std::size_t element_size) {
  if (element_size != 0 &&
      count > std::numeric_limits<std::size_t>::max() / element_size) {
    throw MatrixShapeError("device allocation size overflows size_t");
  }
  return count * element_size;
}

unsigned int linear_blocks(std::size_t count) {
  constexpr std::size_t threads = 128;
  const std::size_t blocks = (count + threads - 1) / threads;
  if (blocks == 0 ||
      blocks > std::numeric_limits<unsigned int>::max()) {
    throw MatrixShapeError("device shape exceeds the linear launch geometry");
  }
  return static_cast<unsigned int>(blocks);
}

void finish_kernel(const char* operation) {
  check_cuda(cudaGetLastError(), std::string(operation) + " launch");
  check_cuda(cudaDeviceSynchronize(),
             std::string(operation) + " synchronization");
}

template <typename Real>
void validate_matrix(const DeviceMatrix<Real>& matrix, const char* operation) {
  if (matrix.rows() == 0 || matrix.rows() != matrix.columns() ||
      matrix.data() == nullptr) {
    throw MatrixShapeError(std::string(operation) +
                           ": matrix is empty, moved-from, or not square");
  }
}

template <typename Real>
void validate_vector(const DeviceVector<Real>& vector, const char* operation) {
  if (vector.size() == 0 || vector.data() == nullptr) {
    throw MatrixShapeError(std::string(operation) +
                           ": vector is empty or moved-from");
  }
}

template <typename Real>
void validate_same_shape(const DeviceMatrix<Real>& a,
                         const DeviceMatrix<Real>& b, const char* operation) {
  validate_matrix(a, operation);
  validate_matrix(b, operation);
  if (a.rows() != b.rows()) {
    throw MatrixShapeError(std::string(operation) + ": matrix shapes differ");
  }
}

template <typename Real>
void validate_distinct_output(const DeviceMatrix<Real>& input,
                              const DeviceMatrix<Real>& output,
                              const char* operation) {
  if (input.data() == output.data()) {
    throw MatrixShapeError(std::string(operation) +
                           ": output scratch must be distinct from inputs");
  }
}

template <typename T>
class TemporaryAllocation {
 public:
  TemporaryAllocation(std::size_t count, const char* operation)
      : operation_(operation) {
    const std::size_t bytes = checked_bytes(count, sizeof(T));
    check_cuda(cudaMalloc(&data_, bytes), operation_ + " allocation");
  }

  ~TemporaryAllocation() noexcept {
    if (data_ != nullptr) (void)cudaFree(data_);
  }

  TemporaryAllocation(const TemporaryAllocation&) = delete;
  TemporaryAllocation& operator=(const TemporaryAllocation&) = delete;

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }

  void reset() {
    if (data_ == nullptr) return;
    T* const pointer = data_;
    check_cuda(cudaFree(pointer), operation_ + " deallocation");
    data_ = nullptr;
  }

 private:
  T* data_ = nullptr;
  std::string operation_;
};

template <typename Real>
__global__ void identity_kernel(Real* values, std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n * n) return;
  const std::size_t row = index % n;
  const std::size_t column = index / n;
  values[index] = real_from_fp64<Real>(row == column ? 1.0 : 0.0);
}

template <typename Real>
__global__ void add_kernel(const Real* a, const Real* b, Real* output,
                           std::size_t count) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) output[index] = real_add(a[index], b[index]);
}

template <typename Real>
__global__ void matmul_kernel(const Real* a, const Real* b, Real* output,
                              std::size_t n, bool transpose_left) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n * n) return;
  const std::size_t row = index % n;
  const std::size_t column = index / n;
  Real sum = real_from_fp64<Real>(0.0);
  for (std::size_t k = 0; k < n; ++k) {
    const Real left = transpose_left ? a[k + n * row] : a[row + n * k];
    sum = real_add(sum, real_mul(left, b[k + n * column]));
  }
  output[index] = sum;
}

template <typename Real>
__global__ void scale_rows_kernel(const Real* input, const Real* factors,
                                  Real* output, std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n * n) return;
  const std::size_t row = index % n;
  output[index] = real_mul(factors[row], input[index]);
}

template <typename Real>
__global__ void scale_cols_kernel(const Real* input, const Real* factors,
                                  Real* output, std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n * n) return;
  const std::size_t column = index / n;
  output[index] = real_mul(input[index], factors[column]);
}

template <typename Real>
__global__ void swap_rows_kernel(Real* values, std::size_t n,
                                 std::size_t first, std::size_t second) {
  const std::size_t column =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column >= n) return;
  const std::size_t a = first + n * column;
  const std::size_t b = second + n * column;
  const Real temporary = values[a];
  values[a] = values[b];
  values[b] = temporary;
}

template <typename Real>
__global__ void swap_columns_kernel(Real* values, std::size_t n,
                                    std::size_t first, std::size_t second) {
  const std::size_t row =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n) return;
  const std::size_t a = row + n * first;
  const std::size_t b = row + n * second;
  const Real temporary = values[a];
  values[a] = values[b];
  values[b] = temporary;
}

template <typename Real>
__global__ void row_permutation_kernel(const Real* input,
                                       const int* permutation, Real* output,
                                       std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n * n) return;
  const std::size_t row = index % n;
  const std::size_t column = index / n;
  output[index] = input[static_cast<std::size_t>(permutation[row]) +
                        n * column];
}

template <typename Real>
__global__ void column_permutation_kernel(const Real* input,
                                          const int* permutation, Real* output,
                                          std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n * n) return;
  const std::size_t row = index % n;
  const std::size_t column = index / n;
  output[index] = input[row +
                        n * static_cast<std::size_t>(permutation[column])];
}

template <typename Real>
__global__ void finite_kernel(const Real* values, std::size_t count,
                              int* result) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int finite = 1;
  for (std::size_t index = 0; index < count; ++index) {
    if (!isfinite(values[index])) {
      finite = 0;
      break;
    }
  }
  *result = finite;
}

template <typename Real>
__global__ void sum_of_squares_kernel(const Real* values, std::size_t count,
                                      Real* result, bool take_square_root) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  Real sum = real_from_fp64<Real>(0.0);
  for (std::size_t index = 0; index < count; ++index) {
    sum = real_add(sum, real_mul(values[index], values[index]));
  }
  *result = take_square_root ? real_sqrt(sum) : sum;
}

template <typename Real>
struct PivotWork {
  Real magnitude;
  std::size_t flat_index;
  int status;
};

template <typename Real>
__global__ void pivot_kernel(const Real* values, std::size_t count,
                             PivotWork<Real>* result) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  result->status = 0;
  result->flat_index = 0;
  result->magnitude = real_from_fp64<Real>(0.0);

  for (std::size_t index = 0; index < count; ++index) {
    if (isnan(values[index])) {
      result->status = 1;
      result->flat_index = index;
      return;
    }
    if (isinf(values[index])) {
      result->status = 2;
      result->flat_index = index;
      return;
    }
  }

  Real maximum = real_abs(values[0]);
  for (std::size_t index = 1; index < count; ++index) {
    const Real candidate = real_abs(values[index]);
    if (real_gt(candidate, maximum)) {
      maximum = candidate;
      result->flat_index = index;
    }
  }
  result->magnitude = maximum;
}

void validate_permutation(const std::vector<int>& permutation, std::size_t n,
                          const char* operation) {
  if (permutation.size() != n ||
      n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw PermutationError(std::string(operation) +
                           ": permutation size does not match the matrix");
  }
  std::vector<bool> seen(n, false);
  for (const int index : permutation) {
    if (index < 0 || static_cast<std::size_t>(index) >= n ||
        seen[static_cast<std::size_t>(index)]) {
      throw PermutationError(std::string(operation) +
                             ": permutation is not a bijection");
    }
    seen[static_cast<std::size_t>(index)] = true;
  }
}

template <typename Real>
Real reduce_sum_of_squares(const DeviceMatrix<Real>& matrix,
                           bool take_square_root, const char* operation) {
  validate_matrix(matrix, operation);
  DeviceVector<Real> result(1);
  sum_of_squares_kernel<<<1, 1>>>(matrix.data(), matrix.size(), result.data(),
                                  take_square_root);
  finish_kernel(operation);
  const Real host_result = result.to_host().front();
  result.reset();
  return host_result;
}

}  // namespace

CudaError::CudaError(std::string operation, cudaError_t status)
    : std::runtime_error(cuda_message(operation, status)),
      operation_(std::move(operation)),
      code_(status) {}

template <typename Real>
DeviceMatrix<Real>::DeviceMatrix(std::size_t n) : DeviceMatrix(n, n) {}

template <typename Real>
DeviceMatrix<Real>::DeviceMatrix(std::size_t rows, std::size_t columns)
    : rows_(rows), columns_(columns) {
  const std::size_t count = checked_element_count(rows, columns);
  check_cuda(cudaMalloc(&data_, checked_bytes(count, sizeof(Real))),
             "DeviceMatrix allocation");
}

template <typename Real>
DeviceMatrix<Real>::~DeviceMatrix() noexcept {
  if (data_ != nullptr) (void)cudaFree(data_);
}

template <typename Real>
DeviceMatrix<Real>::DeviceMatrix(DeviceMatrix&& other) noexcept
    : rows_(std::exchange(other.rows_, 0)),
      columns_(std::exchange(other.columns_, 0)),
      data_(std::exchange(other.data_, nullptr)) {}

template <typename Real>
DeviceMatrix<Real>& DeviceMatrix<Real>::operator=(DeviceMatrix&& other) {
  if (this == &other) return *this;
  reset();
  rows_ = std::exchange(other.rows_, 0);
  columns_ = std::exchange(other.columns_, 0);
  data_ = std::exchange(other.data_, nullptr);
  return *this;
}

template <typename Real>
DeviceMatrix<Real> DeviceMatrix<Real>::from_host(
    std::size_t n, const std::vector<double>& host) {
  return from_host(n, n, host);
}

template <typename Real>
DeviceMatrix<Real> DeviceMatrix<Real>::from_host(
    std::size_t rows, std::size_t columns, const std::vector<double>& host) {
  DeviceMatrix result(rows, columns);
  result.copy_from_host(host);
  return result;
}

template <typename Real>
DeviceMatrix<Real> DeviceMatrix<Real>::from_host_native(
    std::size_t n, const std::vector<Real>& host) {
  return from_host_native(n, n, host);
}

template <typename Real>
DeviceMatrix<Real> DeviceMatrix<Real>::from_host_native(
    std::size_t rows, std::size_t columns, const std::vector<Real>& host) {
  DeviceMatrix result(rows, columns);
  result.copy_from_host_native(host);
  return result;
}

template <typename Real>
DeviceMatrix<Real> DeviceMatrix<Real>::identity(std::size_t n) {
  DeviceMatrix result(n);
  set_identity(result);
  return result;
}

template <typename Real>
void DeviceMatrix<Real>::copy_from_host(const std::vector<double>& host) {
  validate_matrix(*this, "DeviceMatrix::copy_from_host");
  if (host.size() != size()) {
    throw MatrixShapeError("DeviceMatrix::copy_from_host: host size mismatch");
  }
  std::vector<Real> converted(size());
  for (std::size_t index = 0; index < size(); ++index)
    converted[index] = real_from_fp64<Real>(host[index]);
  copy_from_host_native(converted);
}

template <typename Real>
void DeviceMatrix<Real>::copy_from_host_native(const std::vector<Real>& host) {
  validate_matrix(*this, "DeviceMatrix::copy_from_host_native");
  if (host.size() != size()) {
    throw MatrixShapeError(
        "DeviceMatrix::copy_from_host_native: host size mismatch");
  }
  check_cuda(cudaMemcpy(data_, host.data(), checked_bytes(size(), sizeof(Real)),
                        cudaMemcpyHostToDevice),
             "DeviceMatrix host-to-device copy");
  check_cuda(cudaDeviceSynchronize(), "DeviceMatrix upload synchronization");
}

template <typename Real>
std::vector<Real> DeviceMatrix<Real>::to_host() const {
  validate_matrix(*this, "DeviceMatrix::to_host");
  std::vector<Real> host(size());
  check_cuda(cudaMemcpy(host.data(), data_, checked_bytes(size(), sizeof(Real)),
                        cudaMemcpyDeviceToHost),
             "DeviceMatrix device-to-host copy");
  check_cuda(cudaDeviceSynchronize(), "DeviceMatrix download synchronization");
  return host;
}

template <typename Real>
void DeviceMatrix<Real>::reset() {
  if (data_ == nullptr) return;
  Real* const pointer = data_;
  check_cuda(cudaFree(pointer), "DeviceMatrix deallocation");
  data_ = nullptr;
  rows_ = 0;
  columns_ = 0;
}

template <typename Real>
DeviceVector<Real>::DeviceVector(std::size_t size) : size_(size) {
  if (size == 0) throw MatrixShapeError("DeviceVector requires nonempty input");
  check_cuda(cudaMalloc(&data_, checked_bytes(size, sizeof(Real))),
             "DeviceVector allocation");
}

template <typename Real>
DeviceVector<Real>::~DeviceVector() noexcept {
  if (data_ != nullptr) (void)cudaFree(data_);
}

template <typename Real>
DeviceVector<Real>::DeviceVector(DeviceVector&& other) noexcept
    : size_(std::exchange(other.size_, 0)),
      data_(std::exchange(other.data_, nullptr)) {}

template <typename Real>
DeviceVector<Real>& DeviceVector<Real>::operator=(DeviceVector&& other) {
  if (this == &other) return *this;
  reset();
  size_ = std::exchange(other.size_, 0);
  data_ = std::exchange(other.data_, nullptr);
  return *this;
}

template <typename Real>
DeviceVector<Real> DeviceVector<Real>::from_host(
    const std::vector<double>& host) {
  DeviceVector result(host.size());
  result.copy_from_host(host);
  return result;
}

template <typename Real>
DeviceVector<Real> DeviceVector<Real>::from_host_native(
    const std::vector<Real>& host) {
  DeviceVector result(host.size());
  result.copy_from_host_native(host);
  return result;
}

template <typename Real>
void DeviceVector<Real>::copy_from_host(const std::vector<double>& host) {
  validate_vector(*this, "DeviceVector::copy_from_host");
  if (host.size() != size()) {
    throw MatrixShapeError("DeviceVector::copy_from_host: host size mismatch");
  }
  std::vector<Real> converted(size());
  for (std::size_t index = 0; index < size(); ++index)
    converted[index] = real_from_fp64<Real>(host[index]);
  copy_from_host_native(converted);
}

template <typename Real>
void DeviceVector<Real>::copy_from_host_native(const std::vector<Real>& host) {
  validate_vector(*this, "DeviceVector::copy_from_host_native");
  if (host.size() != size()) {
    throw MatrixShapeError(
        "DeviceVector::copy_from_host_native: host size mismatch");
  }
  check_cuda(cudaMemcpy(data_, host.data(), checked_bytes(size(), sizeof(Real)),
                        cudaMemcpyHostToDevice),
             "DeviceVector host-to-device copy");
  check_cuda(cudaDeviceSynchronize(), "DeviceVector upload synchronization");
}

template <typename Real>
std::vector<Real> DeviceVector<Real>::to_host() const {
  validate_vector(*this, "DeviceVector::to_host");
  std::vector<Real> host(size());
  check_cuda(cudaMemcpy(host.data(), data_, checked_bytes(size(), sizeof(Real)),
                        cudaMemcpyDeviceToHost),
             "DeviceVector device-to-host copy");
  check_cuda(cudaDeviceSynchronize(), "DeviceVector download synchronization");
  return host;
}

template <typename Real>
void DeviceVector<Real>::reset() {
  if (data_ == nullptr) return;
  Real* const pointer = data_;
  check_cuda(cudaFree(pointer), "DeviceVector deallocation");
  data_ = nullptr;
  size_ = 0;
}

template <typename Real>
void set_identity(DeviceMatrix<Real>& matrix) {
  validate_matrix(matrix, "set_identity");
  identity_kernel<<<linear_blocks(matrix.size()), 128>>>(matrix.data(),
                                                          matrix.rows());
  finish_kernel("set_identity");
}

template <typename Real>
void add(const DeviceMatrix<Real>& a, const DeviceMatrix<Real>& b,
         DeviceMatrix<Real>& output) {
  validate_same_shape(a, b, "add");
  validate_same_shape(a, output, "add");
  validate_distinct_output(a, output, "add");
  validate_distinct_output(b, output, "add");
  add_kernel<<<linear_blocks(a.size()), 128>>>(a.data(), b.data(), output.data(),
                                               a.size());
  finish_kernel("add");
}

template <typename Real>
void matmul(const DeviceMatrix<Real>& a, const DeviceMatrix<Real>& b,
            DeviceMatrix<Real>& output, bool transpose_left) {
  validate_same_shape(a, b, "matmul");
  validate_same_shape(a, output, "matmul");
  validate_distinct_output(a, output, "matmul");
  validate_distinct_output(b, output, "matmul");
  matmul_kernel<<<linear_blocks(a.size()), 128>>>(
      a.data(), b.data(), output.data(), a.rows(), transpose_left);
  finish_kernel("matmul");
}

template <typename Real>
void scale_rows(const DeviceMatrix<Real>& input,
                const DeviceVector<Real>& factors,
                DeviceMatrix<Real>& output) {
  validate_same_shape(input, output, "scale_rows");
  validate_vector(factors, "scale_rows");
  validate_distinct_output(input, output, "scale_rows");
  if (factors.size() != input.rows())
    throw MatrixShapeError("scale_rows: factor count does not match rows");
  scale_rows_kernel<<<linear_blocks(input.size()), 128>>>(
      input.data(), factors.data(), output.data(), input.rows());
  finish_kernel("scale_rows");
}

template <typename Real>
void scale_cols(const DeviceMatrix<Real>& input,
                const DeviceVector<Real>& factors,
                DeviceMatrix<Real>& output) {
  validate_same_shape(input, output, "scale_cols");
  validate_vector(factors, "scale_cols");
  validate_distinct_output(input, output, "scale_cols");
  if (factors.size() != input.columns())
    throw MatrixShapeError("scale_cols: factor count does not match columns");
  scale_cols_kernel<<<linear_blocks(input.size()), 128>>>(
      input.data(), factors.data(), output.data(), input.rows());
  finish_kernel("scale_cols");
}

template <typename Real>
void swap_rows(DeviceMatrix<Real>& matrix, std::size_t first,
               std::size_t second) {
  validate_matrix(matrix, "swap_rows");
  if (first >= matrix.rows() || second >= matrix.rows())
    throw MatrixShapeError("swap_rows: row index is out of range");
  swap_rows_kernel<<<linear_blocks(matrix.rows()), 128>>>(
      matrix.data(), matrix.rows(), first, second);
  finish_kernel("swap_rows");
}

template <typename Real>
void swap_columns(DeviceMatrix<Real>& matrix, std::size_t first,
                  std::size_t second) {
  validate_matrix(matrix, "swap_columns");
  if (first >= matrix.columns() || second >= matrix.columns())
    throw MatrixShapeError("swap_columns: column index is out of range");
  swap_columns_kernel<<<linear_blocks(matrix.columns()), 128>>>(
      matrix.data(), matrix.rows(), first, second);
  finish_kernel("swap_columns");
}

template <typename Real>
void apply_row_permutation(const DeviceMatrix<Real>& input,
                           const std::vector<int>& permutation,
                           DeviceMatrix<Real>& output) {
  validate_same_shape(input, output, "apply_row_permutation");
  validate_distinct_output(input, output, "apply_row_permutation");
  validate_permutation(permutation, input.rows(), "apply_row_permutation");
  TemporaryAllocation<int> device_permutation(permutation.size(),
                                               "apply_row_permutation");
  check_cuda(cudaMemcpy(device_permutation.data(), permutation.data(),
                        checked_bytes(permutation.size(), sizeof(int)),
                        cudaMemcpyHostToDevice),
             "apply_row_permutation upload");
  row_permutation_kernel<<<linear_blocks(input.size()), 128>>>(
      input.data(), device_permutation.data(), output.data(), input.rows());
  finish_kernel("apply_row_permutation");
  device_permutation.reset();
}

template <typename Real>
void apply_column_permutation(const DeviceMatrix<Real>& input,
                              const std::vector<int>& permutation,
                              DeviceMatrix<Real>& output) {
  validate_same_shape(input, output, "apply_column_permutation");
  validate_distinct_output(input, output, "apply_column_permutation");
  validate_permutation(permutation, input.columns(),
                       "apply_column_permutation");
  TemporaryAllocation<int> device_permutation(permutation.size(),
                                               "apply_column_permutation");
  check_cuda(cudaMemcpy(device_permutation.data(), permutation.data(),
                        checked_bytes(permutation.size(), sizeof(int)),
                        cudaMemcpyHostToDevice),
             "apply_column_permutation upload");
  column_permutation_kernel<<<linear_blocks(input.size()), 128>>>(
      input.data(), device_permutation.data(), output.data(), input.rows());
  finish_kernel("apply_column_permutation");
  device_permutation.reset();
}

template <typename Real>
bool all_finite(const DeviceMatrix<Real>& matrix) {
  validate_matrix(matrix, "all_finite");
  TemporaryAllocation<int> result(1, "all_finite");
  finite_kernel<<<1, 1>>>(matrix.data(), matrix.size(), result.data());
  finish_kernel("all_finite");
  int host_result = 0;
  check_cuda(cudaMemcpy(&host_result, result.data(), sizeof(host_result),
                        cudaMemcpyDeviceToHost),
             "all_finite download");
  result.reset();
  return host_result != 0;
}

template <typename Real>
Real sum_of_squares(const DeviceMatrix<Real>& matrix) {
  return reduce_sum_of_squares(matrix, false, "sum_of_squares");
}

template <typename Real>
Real frobenius_norm(const DeviceMatrix<Real>& matrix) {
  return reduce_sum_of_squares(matrix, true, "frobenius_norm");
}

template <typename Real>
void maximum_absolute_pivot(const DeviceMatrix<Real>& matrix,
                            Pivot<Real>& result) {
  validate_matrix(matrix, "maximum_absolute_pivot");
  TemporaryAllocation<PivotWork<Real>> work(1, "maximum_absolute_pivot");
  PivotWork<Real> initial{real_from_fp64<Real>(0.0), 0, 0};
  check_cuda(cudaMemcpy(work.data(), &initial, sizeof(initial),
                        cudaMemcpyHostToDevice),
             "maximum_absolute_pivot initialization");
  pivot_kernel<<<1, 1>>>(matrix.data(), matrix.size(), work.data());
  finish_kernel("maximum_absolute_pivot");
  PivotWork<Real> host_result{};
  check_cuda(cudaMemcpy(&host_result, work.data(), sizeof(host_result),
                        cudaMemcpyDeviceToHost),
             "maximum_absolute_pivot download");
  work.reset();

  if (host_result.status != 0) {
    const char* const kind = host_result.status == 1 ? "NaN" : "infinity";
    throw NonFinitePivotError(
        std::string("maximum_absolute_pivot: ") + kind + " at flat index " +
        std::to_string(host_result.flat_index));
  }

  Pivot<Real> computed;
  computed.flat_index = host_result.flat_index;
  computed.row = computed.flat_index % matrix.rows();
  computed.column = computed.flat_index / matrix.rows();
  computed.magnitude = host_result.magnitude;
  result = computed;
}

template <typename Real>
Pivot<Real> maximum_absolute_pivot(const DeviceMatrix<Real>& matrix) {
  Pivot<Real> result;
  maximum_absolute_pivot(matrix, result);
  return result;
}

template class DeviceMatrix<double>;
template class DeviceMatrix<DoubleDouble>;
template class DeviceVector<double>;
template class DeviceVector<DoubleDouble>;

template void set_identity<double>(DeviceMatrix<double>&);
template void set_identity<DoubleDouble>(DeviceMatrix<DoubleDouble>&);
template void add<double>(const DeviceMatrix<double>&,
                          const DeviceMatrix<double>&, DeviceMatrix<double>&);
template void add<DoubleDouble>(const DeviceMatrix<DoubleDouble>&,
                                const DeviceMatrix<DoubleDouble>&,
                                DeviceMatrix<DoubleDouble>&);
template void matmul<double>(const DeviceMatrix<double>&,
                             const DeviceMatrix<double>&,
                             DeviceMatrix<double>&, bool);
template void matmul<DoubleDouble>(const DeviceMatrix<DoubleDouble>&,
                                   const DeviceMatrix<DoubleDouble>&,
                                   DeviceMatrix<DoubleDouble>&, bool);
template void scale_rows<double>(const DeviceMatrix<double>&,
                                 const DeviceVector<double>&,
                                 DeviceMatrix<double>&);
template void scale_rows<DoubleDouble>(const DeviceMatrix<DoubleDouble>&,
                                       const DeviceVector<DoubleDouble>&,
                                       DeviceMatrix<DoubleDouble>&);
template void scale_cols<double>(const DeviceMatrix<double>&,
                                 const DeviceVector<double>&,
                                 DeviceMatrix<double>&);
template void scale_cols<DoubleDouble>(const DeviceMatrix<DoubleDouble>&,
                                       const DeviceVector<DoubleDouble>&,
                                       DeviceMatrix<DoubleDouble>&);
template void swap_rows<double>(DeviceMatrix<double>&, std::size_t,
                                std::size_t);
template void swap_rows<DoubleDouble>(DeviceMatrix<DoubleDouble>&, std::size_t,
                                      std::size_t);
template void swap_columns<double>(DeviceMatrix<double>&, std::size_t,
                                   std::size_t);
template void swap_columns<DoubleDouble>(DeviceMatrix<DoubleDouble>&,
                                         std::size_t, std::size_t);
template void apply_row_permutation<double>(const DeviceMatrix<double>&,
                                            const std::vector<int>&,
                                            DeviceMatrix<double>&);
template void apply_row_permutation<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&, const std::vector<int>&,
    DeviceMatrix<DoubleDouble>&);
template void apply_column_permutation<double>(const DeviceMatrix<double>&,
                                               const std::vector<int>&,
                                               DeviceMatrix<double>&);
template void apply_column_permutation<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&, const std::vector<int>&,
    DeviceMatrix<DoubleDouble>&);
template bool all_finite<double>(const DeviceMatrix<double>&);
template bool all_finite<DoubleDouble>(const DeviceMatrix<DoubleDouble>&);
template double sum_of_squares<double>(const DeviceMatrix<double>&);
template DoubleDouble sum_of_squares<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&);
template double frobenius_norm<double>(const DeviceMatrix<double>&);
template DoubleDouble frobenius_norm<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&);
template void maximum_absolute_pivot<double>(const DeviceMatrix<double>&,
                                             Pivot<double>&);
template void maximum_absolute_pivot<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&, Pivot<DoubleDouble>&);
template Pivot<double> maximum_absolute_pivot<double>(
    const DeviceMatrix<double>&);
template Pivot<DoubleDouble> maximum_absolute_pivot<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&);

}  // namespace dqmc::gpu
