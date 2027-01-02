#include "dqmc/gpu_ldr.cuh"

#include <limits>
#include <sstream>
#include <utility>

namespace dqmc::gpu {

const char* to_string(LuCallSite call_site) noexcept {
  switch (call_site) {
    case LuCallSite::IdentityRight: return "identity_right";
    case LuCallSite::IdentityMiddle: return "identity_middle";
    case LuCallSite::PairRight: return "pair_right";
    case LuCallSite::PairMiddle: return "pair_middle";
    case LuCallSite::Standalone: return "standalone";
  }
  return "unknown";
}

const char* to_string(NumericalOperation operation) noexcept {
  switch (operation) {
    case NumericalOperation::HouseholderQr: return "Householder QR";
    case NumericalOperation::CompletePivotLu: return "complete-pivot LU";
    case NumericalOperation::TriangularSolve: return "triangular solve";
    case NumericalOperation::LuSolve: return "LU solve";
    case NumericalOperation::LdrProduct: return "LDR product";
  }
  return "unknown operation";
}

const char* to_string(NumericalFailure failure) noexcept {
  switch (failure) {
    case NumericalFailure::ZeroPivot: return "exact-zero pivot";
    case NumericalFailure::NonFinitePivot: return "non-finite pivot";
    case NumericalFailure::ZeroDiagonal: return "exact-zero diagonal";
    case NumericalFailure::NonFiniteDiagonal: return "non-finite diagonal";
    case NumericalFailure::NonFiniteValue: return "non-finite value";
  }
  return "unknown numerical failure";
}

namespace {

std::string numerical_message(const std::string& call_site,
                              NumericalOperation operation,
                              NumericalFailure failure, std::size_t step,
                              std::size_t row, std::size_t column) {
  std::ostringstream message;
  message << call_site << ": " << to_string(operation) << ": "
          << to_string(failure) << " at step=" << step << " row=" << row
          << " column=" << column;
  return message.str();
}

void check_cuda(cudaError_t status, const std::string& operation) {
  if (status != cudaSuccess) throw CudaError(operation, status);
}

void finish_kernel(const char* operation) {
  check_cuda(cudaGetLastError(), std::string(operation) + " launch");
  check_cuda(cudaDeviceSynchronize(), std::string(operation) +
                                          " synchronization");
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
void validate_same_shape(const DeviceMatrix<Real>& input,
                         const DeviceMatrix<Real>& output,
                         const char* operation) {
  validate_matrix(input, operation);
  validate_matrix(output, operation);
  if (input.rows() != output.rows()) {
    throw MatrixShapeError(std::string(operation) +
                           ": input and output shapes differ");
  }
}

template <typename Real>
void validate_vector(const DeviceVector<Real>& vector, std::size_t n,
                     const char* operation) {
  if (n == 0 || vector.size() != n || vector.data() == nullptr) {
    throw MatrixShapeError(std::string(operation) +
                           ": vector size does not match the matrix");
  }
}

template <typename Real>
void validate_ldr(const Ldr<Real>& ldr, const char* operation) {
  validate_matrix(ldr.left, operation);
  validate_matrix(ldr.right, operation);
  const std::size_t n = ldr.left.rows();
  if (ldr.right.rows() != n) {
    throw MatrixShapeError(std::string(operation) +
                           ": LDR matrix shapes differ");
  }
  validate_vector(ldr.diagonal, n, operation);
}

template <typename Real>
void validate_ldr_output(const Ldr<Real>& input, const Ldr<Real>& output,
                         const char* operation) {
  validate_ldr(input, operation);
  validate_ldr(output, operation);
  if (input.size() != output.size()) {
    throw MatrixShapeError(std::string(operation) +
                           ": input and output LDR shapes differ");
  }
}

template <typename Real>
void validate_qr_output(const DeviceMatrix<Real>& input,
                        const QrFactorization<Real>& output,
                        const char* operation) {
  validate_same_shape(input, output.packed, operation);
  validate_same_shape(input, output.q, operation);
  validate_same_shape(input, output.r, operation);
  validate_vector(output.tau, input.rows(), operation);
}

template <typename Real>
void validate_lu_output(const DeviceMatrix<Real>& input,
                        const LuFactorization<Real>& output,
                        const char* operation) {
  validate_same_shape(input, output.packed, operation);
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer(std::size_t count, const char* operation) : operation_(operation) {
    if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw MatrixShapeError(operation_ + ": invalid device buffer size");
    }
    check_cuda(cudaMalloc(&data_, count * sizeof(T)), operation_ + " allocation");
  }

  ~DeviceBuffer() noexcept {
    if (data_ != nullptr) (void)cudaFree(data_);
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }

  void upload(const std::vector<T>& host) {
    check_cuda(cudaMemcpy(data_, host.data(), host.size() * sizeof(T),
                          cudaMemcpyHostToDevice),
               operation_ + " upload");
  }

  std::vector<T> download() const {
    return download(1);
  }

  std::vector<T> download(std::size_t count) const {
    std::vector<T> host(count);
    check_cuda(cudaMemcpy(host.data(), data_, count * sizeof(T),
                          cudaMemcpyDeviceToHost),
               operation_ + " download");
    check_cuda(cudaDeviceSynchronize(), operation_ + " download synchronization");
    return host;
  }

 private:
  T* data_ = nullptr;
  std::string operation_;
};

struct DeviceStatus {
  int failure;
  std::size_t step;
  std::size_t row;
  std::size_t column;
  std::size_t pivot_count;
  int stop;
  int vector_enabled;
};

__device__ void initialize_status(DeviceStatus* status, std::size_t n) {
  status->failure = -1;
  status->step = 0;
  status->row = 0;
  status->column = 0;
  status->pivot_count = n;
  status->stop = 0;
  status->vector_enabled = 0;
}

__device__ void set_failure(DeviceStatus* status, NumericalFailure failure,
                            std::size_t step, std::size_t row,
                            std::size_t column) {
  status->failure = static_cast<int>(failure);
  status->step = step;
  status->row = row;
  status->column = column;
}

DeviceStatus download_status(const DeviceBuffer<DeviceStatus>& buffer) {
  return buffer.download().front();
}

void throw_if_failure(const DeviceStatus& status, const std::string& call_site,
                      NumericalOperation operation) {
  if (status.failure >= 0) {
    throw NumericalError(call_site, operation,
                         static_cast<NumericalFailure>(status.failure),
                         status.step, status.row, status.column);
  }
}

template <typename Real>
__host__ __device__ Real real_one() {
  return real_from_fp64<Real>(1.0);
}

template <typename Real>
__host__ __device__ Real real_zero() {
  return real_from_fp64<Real>(0.0);
}

template <typename Real>
__host__ __device__ Real minimum_normal() {
  return real_from_fp64<Real>(0x1p-1022);
}

template <typename Real>
__host__ __device__ Real qr_epsilon() {
  if constexpr (std::is_same_v<Real, double>) {
    return real_from_fp64<Real>(0x1p-52);
  } else {
    return from_fp64(2.465190328815667e-32);
  }
}

template <typename Real>
__device__ bool exact_zero(const Real& value) {
  return real_eq(value, real_zero<Real>());
}

template <typename Real>
__device__ bool apply_reflector_column(Real* matrix, const Real* packed,
                                       const Real* tau, std::size_t n,
                                       std::size_t k, std::size_t column,
                                       DeviceStatus* status) {
  Real temporary = real_zero<Real>();
  for (std::size_t row = k + 1; row < n; ++row) {
    temporary = real_add(
        temporary, real_mul(packed[row + n * k], matrix[row + n * column]));
  }
  temporary = real_add(temporary, matrix[k + n * column]);
  const Real top =
      real_sub(matrix[k + n * column], real_mul(tau[k], temporary));
  if (!isfinite(top)) {
    set_failure(status, NumericalFailure::NonFiniteValue, k, k, column);
    return false;
  }
  matrix[k + n * column] = top;
  for (std::size_t row = k + 1; row < n; ++row) {
    const Real coefficient = real_mul(tau[k], packed[row + n * k]);
    const Real updated = real_sub(matrix[row + n * column],
                                  real_mul(coefficient, temporary));
    if (!isfinite(updated)) {
      set_failure(status, NumericalFailure::NonFiniteValue, k, row, column);
      return false;
    }
    matrix[row + n * column] = updated;
  }
  return true;
}

template <typename Real>
__device__ bool apply_reflector(Real* matrix, const Real* packed,
                                const Real* tau, std::size_t n, std::size_t k,
                                std::size_t first_column,
                                DeviceStatus* status) {
  if (exact_zero(tau[k])) return true;
  for (std::size_t column = first_column; column < n; ++column) {
    if (!apply_reflector_column(matrix, packed, tau, n, k, column, status))
      return false;
  }
  return true;
}

template <typename Real>
__global__ void qr_factor_kernel(Real* packed, Real* tau,
                                 int* row_transpositions,
                                 int* column_transpositions,
                                 Pivot<Real>* pivots, std::size_t n,
                                 bool full_pivot, DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t index = 0; index < n; ++index) {
    row_transpositions[index] = static_cast<int>(index);
    column_transpositions[index] = static_cast<int>(index);
  }

  Real biggest = real_zero<Real>();
  std::size_t nonzero_pivots = n;
  for (std::size_t k = 0; k < n; ++k) {
    Real maximum = real_zero<Real>();
    std::size_t pivot_row = k;
    std::size_t pivot_column = k;
    bool found = false;
    for (std::size_t column = k; column < n; ++column) {
      for (std::size_t row = k; row < n; ++row) {
        const Real value = packed[row + n * column];
        if (!isfinite(value)) {
          set_failure(status,
                      row == k && column == k
                          ? NumericalFailure::NonFiniteDiagonal
                          : NumericalFailure::NonFiniteValue,
                      k, row, column);
          return;
        }
        const Real magnitude = real_abs(value);
        if (!found || real_gt(magnitude, maximum)) {
          found = true;
          maximum = magnitude;
          pivot_row = row;
          pivot_column = column;
        }
      }
    }

    pivots[k].row = pivot_row;
    pivots[k].column = pivot_column;
    pivots[k].flat_index = pivot_row + n * pivot_column;
    pivots[k].magnitude = maximum;

    if (full_pivot) {
      if (k == 0) biggest = maximum;
      const Real precision = real_mul(qr_epsilon<Real>(),
                                      real_from_fp64<Real>(static_cast<double>(n)));
      if (real_le(maximum, real_mul(biggest, precision))) {
        nonzero_pivots = k;
        for (std::size_t index = k; index < n; ++index) {
          row_transpositions[index] = static_cast<int>(index);
          column_transpositions[index] = static_cast<int>(index);
          tau[index] = real_zero<Real>();
        }
        for (std::size_t index = k; index < n; ++index) {
          const Real diagonal = packed[index + n * index];
          if (!isfinite(diagonal)) {
            set_failure(status, NumericalFailure::NonFiniteDiagonal, index,
                        index, index);
            return;
          }
          if (exact_zero(diagonal)) {
            set_failure(status, NumericalFailure::ZeroDiagonal, index, index,
                        index);
            return;
          }
        }
        break;
      }
      row_transpositions[k] = static_cast<int>(pivot_row);
      column_transpositions[k] = static_cast<int>(pivot_column);
      if (pivot_row != k) {
        for (std::size_t column = k; column < n; ++column) {
          const Real temporary = packed[k + n * column];
          packed[k + n * column] = packed[pivot_row + n * column];
          packed[pivot_row + n * column] = temporary;
        }
      }
      if (pivot_column != k) {
        for (std::size_t row = 0; row < n; ++row) {
          const Real temporary = packed[row + n * k];
          packed[row + n * k] = packed[row + n * pivot_column];
          packed[row + n * pivot_column] = temporary;
        }
      }
    }

    const Real c0 = packed[k + n * k];
    Real tail_squared_norm = real_zero<Real>();
    for (std::size_t row = k + 1; row < n; ++row) {
      tail_squared_norm =
          real_add(tail_squared_norm,
                   real_mul(packed[row + n * k], packed[row + n * k]));
    }
    if (!isfinite(tail_squared_norm)) {
      set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
      return;
    }

    Real beta = c0;
    tau[k] = real_zero<Real>();
    if (real_le(tail_squared_norm, minimum_normal<Real>())) {
      for (std::size_t row = k + 1; row < n; ++row)
        packed[row + n * k] = real_zero<Real>();
    } else {
      const Real norm_squared =
          real_add(real_mul(c0, c0), tail_squared_norm);
      if (!isfinite(norm_squared)) {
        set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
        return;
      }
      beta = real_sqrt(norm_squared);
      if (real_ge(c0, real_zero<Real>())) beta = real_neg(beta);
      if (!isfinite(beta)) {
        set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
        return;
      }
      const Real denominator = real_sub(c0, beta);
      tau[k] = real_div(real_sub(beta, c0), beta);
      if (!isfinite(tau[k])) {
        set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
        return;
      }
      for (std::size_t row = k + 1; row < n; ++row) {
        const Real essential = real_div(packed[row + n * k], denominator);
        if (!isfinite(essential)) {
          set_failure(status, NumericalFailure::NonFiniteValue, k, row, k);
          return;
        }
        packed[row + n * k] = essential;
      }
    }
    packed[k + n * k] = beta;
    if (!isfinite(beta)) {
      set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
      return;
    }
    if (exact_zero(beta)) {
      set_failure(status, NumericalFailure::ZeroDiagonal, k, k, k);
      return;
    }
    if (k + 1 < n &&
        !apply_reflector(packed, packed, tau, n, k, k + 1, status))
      return;

  }
  status->pivot_count = nonzero_pivots;
}

template <typename Real>
__global__ void qr_factor_single_block_kernel(
    Real* packed, Real* tau, int* row_transpositions,
    int* column_transpositions, Pivot<Real>* pivots, std::size_t n,
    bool full_pivot, DeviceStatus* status) {
  __shared__ DeviceStatus column_status[128];
  __shared__ DeviceStatus pivot_errors[128];
  __shared__ Pivot<Real> pivot_candidates[128];
  __shared__ bool pivot_found[128];
  __shared__ Real biggest;
  __shared__ std::size_t nonzero_pivots;
  __shared__ bool stop;
  if (blockIdx.x != 0) return;
  if (threadIdx.x == 0) {
    initialize_status(status, n);
    biggest = real_zero<Real>();
    nonzero_pivots = n;
    stop = false;
    for (std::size_t index = 0; index < n; ++index) {
      row_transpositions[index] = static_cast<int>(index);
      column_transpositions[index] = static_cast<int>(index);
    }
  }
  __syncthreads();

  for (std::size_t k = 0; k < n && !stop; ++k) {
    DeviceStatus pivot_error{};
    pivot_error.failure = -1;
    Pivot<Real> candidate{};
    candidate.row = k;
    candidate.column = k;
    candidate.flat_index = k + n * k;
    candidate.magnitude = real_zero<Real>();
    bool candidate_found = false;
    for (std::size_t column = k + threadIdx.x; column < n;
         column += blockDim.x) {
      for (std::size_t row = k; row < n; ++row) {
        const Real value = packed[row + n * column];
        if (!isfinite(value)) {
          set_failure(&pivot_error,
                      row == k && column == k
                          ? NumericalFailure::NonFiniteDiagonal
                          : NumericalFailure::NonFiniteValue,
                      k, row, column);
          break;
        }
        const Real magnitude = real_abs(value);
        if (!candidate_found || real_gt(magnitude, candidate.magnitude)) {
          candidate_found = true;
          candidate.magnitude = magnitude;
          candidate.row = row;
          candidate.column = column;
          candidate.flat_index = row + n * column;
        }
      }
      if (pivot_error.failure >= 0) break;
    }
    pivot_errors[threadIdx.x] = pivot_error;
    pivot_candidates[threadIdx.x] = candidate;
    pivot_found[threadIdx.x] = candidate_found;
    __syncthreads();

    if (threadIdx.x == 0) {
      [&] {
        Real maximum = real_zero<Real>();
        std::size_t pivot_row = k;
        std::size_t pivot_column = k;
        bool found = false;
        bool found_failure = false;
        std::size_t first_error_column = n;
        for (std::size_t index = 0; index < blockDim.x; ++index) {
          const DeviceStatus error = pivot_errors[index];
          if (error.failure >= 0 &&
              (!found_failure || error.column < first_error_column)) {
            found_failure = true;
            first_error_column = error.column;
            set_failure(status, static_cast<NumericalFailure>(error.failure),
                        error.step, error.row, error.column);
          }
        }
        if (found_failure) return;
        for (std::size_t index = 0; index < blockDim.x; ++index) {
          if (!pivot_found[index]) continue;
          const Pivot<Real>& choice = pivot_candidates[index];
          if (!found || real_gt(choice.magnitude, maximum) ||
              (real_eq(choice.magnitude, maximum) &&
               choice.column < pivot_column)) {
            found = true;
            maximum = choice.magnitude;
            pivot_row = choice.row;
            pivot_column = choice.column;
          }
        }

        pivots[k].row = pivot_row;
        pivots[k].column = pivot_column;
        pivots[k].flat_index = pivot_row + n * pivot_column;
        pivots[k].magnitude = maximum;

        if (full_pivot) {
          if (k == 0) biggest = maximum;
          const Real precision = real_mul(
              qr_epsilon<Real>(),
              real_from_fp64<Real>(static_cast<double>(n)));
          if (real_le(maximum, real_mul(biggest, precision))) {
            nonzero_pivots = k;
            for (std::size_t index = k; index < n; ++index) {
              row_transpositions[index] = static_cast<int>(index);
              column_transpositions[index] = static_cast<int>(index);
              tau[index] = real_zero<Real>();
            }
            for (std::size_t index = k; index < n; ++index) {
              const Real diagonal = packed[index + n * index];
              if (!isfinite(diagonal)) {
                set_failure(status, NumericalFailure::NonFiniteDiagonal, index,
                            index, index);
                return;
              }
              if (exact_zero(diagonal)) {
                set_failure(status, NumericalFailure::ZeroDiagonal, index, index,
                            index);
                return;
              }
            }
            stop = true;
            return;
          }
          row_transpositions[k] = static_cast<int>(pivot_row);
          column_transpositions[k] = static_cast<int>(pivot_column);
          if (pivot_row != k) {
            for (std::size_t column = k; column < n; ++column) {
              const Real temporary = packed[k + n * column];
              packed[k + n * column] = packed[pivot_row + n * column];
              packed[pivot_row + n * column] = temporary;
            }
          }
          if (pivot_column != k) {
            for (std::size_t row = 0; row < n; ++row) {
              const Real temporary = packed[row + n * k];
              packed[row + n * k] = packed[row + n * pivot_column];
              packed[row + n * pivot_column] = temporary;
            }
          }
        }

        const Real c0 = packed[k + n * k];
        Real tail_squared_norm = real_zero<Real>();
        for (std::size_t row = k + 1; row < n; ++row) {
          tail_squared_norm =
              real_add(tail_squared_norm,
                       real_mul(packed[row + n * k], packed[row + n * k]));
        }
        if (!isfinite(tail_squared_norm)) {
          set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
          return;
        }

        Real beta = c0;
        tau[k] = real_zero<Real>();
        if (real_le(tail_squared_norm, minimum_normal<Real>())) {
          for (std::size_t row = k + 1; row < n; ++row)
            packed[row + n * k] = real_zero<Real>();
        } else {
          const Real norm_squared =
              real_add(real_mul(c0, c0), tail_squared_norm);
          if (!isfinite(norm_squared)) {
            set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
            return;
          }
          beta = real_sqrt(norm_squared);
          if (real_ge(c0, real_zero<Real>())) beta = real_neg(beta);
          if (!isfinite(beta)) {
            set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
            return;
          }
          const Real denominator = real_sub(c0, beta);
          tau[k] = real_div(real_sub(beta, c0), beta);
          if (!isfinite(tau[k])) {
            set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
            return;
          }
          for (std::size_t row = k + 1; row < n; ++row) {
            const Real essential = real_div(packed[row + n * k], denominator);
            if (!isfinite(essential)) {
              set_failure(status, NumericalFailure::NonFiniteValue, k, row, k);
              return;
            }
            packed[row + n * k] = essential;
          }
        }
        packed[k + n * k] = beta;
        if (!isfinite(beta)) {
          set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
          return;
        }
        if (exact_zero(beta)) {
          set_failure(status, NumericalFailure::ZeroDiagonal, k, k, k);
          return;
        }
      }();
    }
    __syncthreads();
    if (stop || status->failure >= 0) break;

    DeviceStatus local{};
    local.failure = -1;
    if (k + 1 < n && !exact_zero(tau[k])) {
      for (std::size_t column = k + 1 + threadIdx.x; column < n;
           column += blockDim.x) {
        if (!apply_reflector_column(packed, packed, tau, n, k, column, &local))
          break;
      }
    }
    column_status[threadIdx.x] = local;
    __syncthreads();
    if (threadIdx.x == 0 && status->failure < 0) {
      bool found_failure = false;
      std::size_t first_column = n;
      for (std::size_t index = 0; index < blockDim.x; ++index) {
        const DeviceStatus candidate = column_status[index];
        if (candidate.failure >= 0 &&
            (!found_failure || candidate.column < first_column)) {
          found_failure = true;
          first_column = candidate.column;
          set_failure(status, NumericalFailure::NonFiniteValue, candidate.step,
                      candidate.row, candidate.column);
        }
      }
    }
    __syncthreads();

    if (status->failure >= 0) break;
  }
  if (threadIdx.x == 0 && status->failure < 0)
    status->pivot_count = nonzero_pivots;
}

template <typename Real>
__global__ void form_qr_kernel(const Real* packed, const Real* tau,
                               const int* row_transpositions, Real* q, Real* r,
                               std::size_t n, bool full_pivot,
                               DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t row = 0; row < n; ++row) {
      const std::size_t index = row + n * column;
      q[index] = real_from_fp64<Real>(row == column ? 1.0 : 0.0);
      r[index] = row <= column ? packed[index] : real_zero<Real>();
    }
  }
  for (std::size_t remaining = n; remaining > 0; --remaining) {
    const std::size_t k = remaining - 1;
    if (!apply_reflector(q, packed, tau, n, k, k, status)) return;
    if (full_pivot) {
      const std::size_t other =
          static_cast<std::size_t>(row_transpositions[k]);
      if (other != k) {
        for (std::size_t column = 0; column < n; ++column) {
          const Real temporary = q[k + n * column];
          q[k + n * column] = q[other + n * column];
          q[other + n * column] = temporary;
        }
      }
    }
  }
}

template <typename Real>
__global__ void qr_initialize_kernel(Real* tau, int* row_transpositions,
                                     int* column_transpositions, std::size_t n,
                                     DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t index = 0; index < n; ++index) {
    row_transpositions[index] = static_cast<int>(index);
    column_transpositions[index] = static_cast<int>(index);
    tau[index] = real_zero<Real>();
  }
}

template <typename Real>
__global__ void qr_pivot_search_kernel(const Real* packed,
                                       Pivot<Real>* candidates, std::size_t n,
                                       std::size_t k, DeviceStatus* status) {
  const std::size_t column =
      k + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column >= n || status->failure >= 0 || status->stop != 0) return;
  Pivot<Real> candidate{};
  candidate.row = k;
  candidate.column = column;
  candidate.flat_index = k + n * column;
  candidate.magnitude = real_zero<Real>();
  bool found = false;
  for (std::size_t row = k; row < n; ++row) {
    const Real value = packed[row + n * column];
    if (!isfinite(value)) {
      set_failure(status,
                  row == k && column == k
                      ? NumericalFailure::NonFiniteDiagonal
                      : NumericalFailure::NonFiniteValue,
                  k, row, column);
      return;
    }
    const Real magnitude = real_abs(value);
    if (!found || real_gt(magnitude, candidate.magnitude)) {
      found = true;
      candidate.magnitude = magnitude;
      candidate.row = row;
    }
  }
  candidate.flat_index = candidate.row + n * column;
  candidates[column] = candidate;
}


template <typename Real>
__global__ void qr_factor_step_kernel(Real* packed, Real* tau, Real* work,
                                      int* row_transpositions,
                                      int* column_transpositions,
                                      Pivot<Real>* pivots, std::size_t n,
                                      std::size_t k, bool full_pivot,
                                      DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || status->failure >= 0 ||
      status->stop != 0)
    return;
  Real maximum = real_zero<Real>();
  std::size_t pivot_row = k;
  std::size_t pivot_column = k;
  bool found = false;
  for (std::size_t column = k; column < n; ++column) {
    const Pivot<Real>& candidate = pivots[column];
    if (!found || real_gt(candidate.magnitude, maximum)) {
      found = true;
      maximum = candidate.magnitude;
      pivot_row = candidate.row;
      pivot_column = column;
    }
  }

  pivots[k].row = pivot_row;
  pivots[k].column = pivot_column;
  pivots[k].flat_index = pivot_row + n * pivot_column;
  pivots[k].magnitude = maximum;

  if (full_pivot) {
    const Real biggest = k == 0 ? maximum : pivots[0].magnitude;
    const Real precision = real_mul(
        qr_epsilon<Real>(), real_from_fp64<Real>(static_cast<double>(n)));
    if (real_le(maximum, real_mul(biggest, precision))) {
      status->pivot_count = k;
      for (std::size_t index = k; index < n; ++index) {
        row_transpositions[index] = static_cast<int>(index);
        column_transpositions[index] = static_cast<int>(index);
        tau[index] = real_zero<Real>();
      }
      for (std::size_t index = k; index < n; ++index) {
        const Real diagonal = packed[index + n * index];
        if (!isfinite(diagonal)) {
          set_failure(status, NumericalFailure::NonFiniteDiagonal, index,
                      index, index);
          return;
        }
        if (exact_zero(diagonal)) {
          set_failure(status, NumericalFailure::ZeroDiagonal, index, index,
                      index);
          return;
        }
      }
      status->stop = 1;
      return;
    }
    row_transpositions[k] = static_cast<int>(pivot_row);
    column_transpositions[k] = static_cast<int>(pivot_column);
    if (pivot_row != k) {
      for (std::size_t column = k; column < n; ++column) {
        const Real temporary = packed[k + n * column];
        packed[k + n * column] = packed[pivot_row + n * column];
        packed[pivot_row + n * column] = temporary;
      }
    }
    if (pivot_column != k) {
      for (std::size_t row = 0; row < n; ++row) {
        const Real temporary = packed[row + n * k];
        packed[row + n * k] = packed[row + n * pivot_column];
        packed[row + n * pivot_column] = temporary;
      }
    }
  }

  const Real c0 = packed[k + n * k];
  Real tail_squared_norm = real_zero<Real>();
  status->vector_enabled = 0;
  for (std::size_t row = k + 1; row < n; ++row) {
    tail_squared_norm =
        real_add(tail_squared_norm,
                 real_mul(packed[row + n * k], packed[row + n * k]));
  }
  if (!isfinite(tail_squared_norm)) {
    set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
    return;
  }

  Real beta = c0;
  tau[k] = real_zero<Real>();
  if (real_le(tail_squared_norm, minimum_normal<Real>())) {
    for (std::size_t row = k + 1; row < n; ++row)
      packed[row + n * k] = real_zero<Real>();
  } else {
    const Real norm_squared = real_add(real_mul(c0, c0), tail_squared_norm);
    if (!isfinite(norm_squared)) {
      set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
      return;
    }
    beta = real_sqrt(norm_squared);
    if (real_ge(c0, real_zero<Real>())) beta = real_neg(beta);
    if (!isfinite(beta)) {
      set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
      return;
    }
    work[k] = real_sub(c0, beta);
    status->vector_enabled = 1;
    tau[k] = real_div(real_sub(beta, c0), beta);
    if (!isfinite(tau[k])) {
      set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
      return;
    }
  }
  packed[k + n * k] = beta;
  if (!isfinite(beta)) {
    set_failure(status, NumericalFailure::NonFiniteDiagonal, k, k, k);
    return;
  }
  if (exact_zero(beta))
    set_failure(status, NumericalFailure::ZeroDiagonal, k, k, k);
}

template <typename Real>
__global__ void qr_householder_vector_kernel(Real* packed, const Real* work,
                                             std::size_t n, std::size_t k,
                                             DeviceStatus* status) {
  const std::size_t row = k + 1 +
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n || status->failure >= 0 || status->stop != 0 ||
      status->vector_enabled == 0)
    return;
  const Real essential = real_div(packed[row + n * k], work[k]);
  if (!isfinite(essential)) {
    set_failure(status, NumericalFailure::NonFiniteValue, k, row, k);
    return;
  }
  packed[row + n * k] = essential;
}

template <typename Real>
__global__ void reflector_terms_kernel(const Real* matrix, const Real* packed,
                                       const Real* tau, Real* terms,
                                       std::size_t n,
                                       std::size_t k, std::size_t first_column,
                                       bool honor_stop, DeviceStatus* status) {
  const std::size_t rows = n - k - 1;
  const std::size_t columns = n - first_column;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * columns || status->failure >= 0 ||
      (honor_stop && status->stop != 0) || exact_zero(tau[k]))
    return;
  const std::size_t row = k + 1 + index % rows;
  const std::size_t column = first_column + index / rows;
  terms[row + n * column] =
      real_mul(packed[row + n * k], matrix[row + n * column]);
}

template <typename Real>
__global__ void reflector_dot_kernel(const Real* matrix, const Real* terms,
                                     const Real* tau, Real* temporary,
                                     std::size_t n,
                                     std::size_t k,
                                     std::size_t first_column, bool honor_stop,
                                     DeviceStatus* status) {
  const std::size_t column = first_column +
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column >= n || status->failure >= 0 ||
      (honor_stop && status->stop != 0) || exact_zero(tau[k]))
    return;
  Real sum = real_zero<Real>();
  for (std::size_t row = k + 1; row < n; ++row)
    sum = real_add(sum, terms[row + n * column]);
  temporary[column] = real_add(sum, matrix[k + n * column]);
}

template <typename Real>
__global__ void reflector_coefficients_kernel(
    const Real* packed, const Real* tau, Real* coefficients, std::size_t n,
    std::size_t k, bool honor_stop, DeviceStatus* status) {
  const std::size_t row = k + 1 +
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n || status->failure >= 0 ||
      (honor_stop && status->stop != 0) || exact_zero(tau[k]))
    return;
  coefficients[row] = real_mul(tau[k], packed[row + n * k]);
}

template <typename Real>
__global__ void reflector_update_kernel(
    Real* matrix, const Real* tau, const Real* temporary,
    const Real* coefficients, std::size_t n, std::size_t k,
    std::size_t first_column, bool honor_stop, DeviceStatus* status) {
  const std::size_t rows = n - k;
  const std::size_t columns = n - first_column;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * columns || status->failure >= 0 ||
      (honor_stop && status->stop != 0) || exact_zero(tau[k]))
    return;
  const std::size_t row = k + index % rows;
  const std::size_t column = first_column + index / rows;
  Real updated;
  if (row == k) {
    updated = real_sub(matrix[row + n * column],
                       real_mul(tau[k], temporary[column]));
  } else {
    updated = real_sub(matrix[row + n * column],
                       real_mul(coefficients[row], temporary[column]));
  }
  if (!isfinite(updated)) {
    set_failure(status, NumericalFailure::NonFiniteValue, k, row, column);
    return;
  }
  matrix[row + n * column] = updated;
}

template <typename Real>
__global__ void form_qr_row_swap_kernel(Real* q, const int* row_transpositions,
                                        std::size_t n, std::size_t k,
                                        DeviceStatus* status) {
  const std::size_t column =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column >= n || status->failure >= 0) return;
  const std::size_t other = static_cast<std::size_t>(row_transpositions[k]);
  if (other == k) return;
  const Real temporary = q[k + n * column];
  q[k + n * column] = q[other + n * column];
  q[other + n * column] = temporary;
}

template <typename Real>
__global__ void form_qr_initialize_kernel(const Real* packed, Real* q, Real* r,
                                          std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n * n) return;
  const std::size_t row = index % n;
  const std::size_t column = index / n;
  q[index] = real_from_fp64<Real>(row == column ? 1.0 : 0.0);
  r[index] = row <= column ? packed[index] : real_zero<Real>();
}

template <typename Real>
__global__ void form_qr_single_block_kernel(
    const Real* packed, const Real* tau, const int* row_transpositions, Real* q,
    Real* r, std::size_t n, bool full_pivot, DeviceStatus* status) {
  __shared__ DeviceStatus column_status[128];
  if (blockIdx.x != 0) return;
  if (threadIdx.x == 0) initialize_status(status, n);
  for (std::size_t index = threadIdx.x; index < n * n; index += blockDim.x) {
    const std::size_t row = index % n;
    const std::size_t column = index / n;
    q[index] = real_from_fp64<Real>(row == column ? 1.0 : 0.0);
    r[index] = row <= column ? packed[index] : real_zero<Real>();
  }
  __syncthreads();

  DeviceStatus local{};
  local.failure = -1;
  for (std::size_t column = threadIdx.x; column < n && local.failure < 0;
       column += blockDim.x) {
    for (std::size_t remaining = n; remaining > 0; --remaining) {
      const std::size_t k = remaining - 1;
      if (column >= k && !exact_zero(tau[k]) &&
          !apply_reflector_column(q, packed, tau, n, k, column, &local))
        break;
      if (full_pivot) {
        const std::size_t other =
            static_cast<std::size_t>(row_transpositions[k]);
        if (other != k) {
          const Real temporary = q[k + n * column];
          q[k + n * column] = q[other + n * column];
          q[other + n * column] = temporary;
        }
      }
    }
  }
  column_status[threadIdx.x] = local;
  __syncthreads();
  if (threadIdx.x == 0) {
    bool found_failure = false;
    DeviceStatus selected{};
    for (std::size_t index = 0; index < blockDim.x; ++index) {
      const DeviceStatus candidate = column_status[index];
      if (candidate.failure >= 0 &&
          (!found_failure || candidate.step > selected.step ||
           (candidate.step == selected.step &&
            candidate.column < selected.column))) {
        found_failure = true;
        selected = candidate;
      }
    }
    if (found_failure)
      set_failure(status, NumericalFailure::NonFiniteValue, selected.step,
                  selected.row, selected.column);
  }
}


template <typename Real>
__global__ void lu_factor_kernel(Real* packed, int* row_transpositions,
                                 int* column_transpositions,
                                 Pivot<Real>* pivots, std::size_t n,
                                 DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t index = 0; index < n; ++index) {
    row_transpositions[index] = static_cast<int>(index);
    column_transpositions[index] = static_cast<int>(index);
  }

  for (std::size_t k = 0; k < n; ++k) {
    Real maximum = real_zero<Real>();
    std::size_t pivot_row = k;
    std::size_t pivot_column = k;
    bool found = false;
    for (std::size_t column = k; column < n; ++column) {
      for (std::size_t row = k; row < n; ++row) {
        const Real value = packed[row + n * column];
        if (!isfinite(value)) {
          set_failure(status,
                      row == k && column == k
                          ? NumericalFailure::NonFinitePivot
                          : NumericalFailure::NonFiniteValue,
                      k, row, column);
          return;
        }
        const Real magnitude = real_abs(value);
        if (!found || real_gt(magnitude, maximum)) {
          found = true;
          maximum = magnitude;
          pivot_row = row;
          pivot_column = column;
        }
      }
    }
    pivots[k].row = pivot_row;
    pivots[k].column = pivot_column;
    pivots[k].flat_index = pivot_row + n * pivot_column;
    pivots[k].magnitude = maximum;
    if (exact_zero(maximum)) {
      set_failure(status, NumericalFailure::ZeroPivot, k, pivot_row,
                  pivot_column);
      return;
    }

    row_transpositions[k] = static_cast<int>(pivot_row);
    column_transpositions[k] = static_cast<int>(pivot_column);
    if (pivot_row != k) {
      for (std::size_t column = 0; column < n; ++column) {
        const Real temporary = packed[k + n * column];
        packed[k + n * column] = packed[pivot_row + n * column];
        packed[pivot_row + n * column] = temporary;
      }
    }
    if (pivot_column != k) {
      for (std::size_t row = 0; row < n; ++row) {
        const Real temporary = packed[row + n * k];
        packed[row + n * k] = packed[row + n * pivot_column];
        packed[row + n * pivot_column] = temporary;
      }
    }

    const Real signed_pivot = packed[k + n * k];
    if (!isfinite(signed_pivot)) {
      set_failure(status, NumericalFailure::NonFinitePivot, k, k, k);
      return;
    }
    for (std::size_t row = k + 1; row < n; ++row) {
      const Real multiplier = real_div(packed[row + n * k], signed_pivot);
      if (!isfinite(multiplier)) {
        set_failure(status, NumericalFailure::NonFiniteValue, k, row, k);
        return;
      }
      packed[row + n * k] = multiplier;
    }
    for (std::size_t column = k + 1; column < n; ++column) {
      for (std::size_t row = k + 1; row < n; ++row) {
        const Real updated =
            real_sub(packed[row + n * column],
                     real_mul(packed[row + n * k], packed[k + n * column]));
        if (!isfinite(updated)) {
          set_failure(status, NumericalFailure::NonFiniteValue, k, row, column);
          return;
        }
        packed[row + n * column] = updated;
      }
    }
  }
}

template <typename Real>
__global__ void lu_factor_parallel_kernel(
    Real* packed, int* row_transpositions, int* column_transpositions,
    Pivot<Real>* pivots, std::size_t n, DeviceStatus* status) {
  __shared__ DeviceStatus pivot_errors[128];
  __shared__ Pivot<Real> pivot_candidates[128];
  __shared__ bool pivot_found[128];
  __shared__ DeviceStatus update_status[128];
  if (blockIdx.x != 0) return;
  if (threadIdx.x == 0) {
    initialize_status(status, n);
    for (std::size_t index = 0; index < n; ++index) {
      row_transpositions[index] = static_cast<int>(index);
      column_transpositions[index] = static_cast<int>(index);
    }
  }
  __syncthreads();

  for (std::size_t k = 0; k < n; ++k) {
    DeviceStatus pivot_error{};
    pivot_error.failure = -1;
    Pivot<Real> candidate{};
    candidate.row = k;
    candidate.column = k;
    candidate.flat_index = k + n * k;
    candidate.magnitude = real_zero<Real>();
    bool candidate_found = false;
    for (std::size_t column = k + threadIdx.x; column < n;
         column += blockDim.x) {
      for (std::size_t row = k; row < n; ++row) {
        const Real value = packed[row + n * column];
        if (!isfinite(value)) {
          set_failure(&pivot_error,
                      row == k && column == k
                          ? NumericalFailure::NonFinitePivot
                          : NumericalFailure::NonFiniteValue,
                      k, row, column);
          break;
        }
        const Real magnitude = real_abs(value);
        if (!candidate_found || real_gt(magnitude, candidate.magnitude)) {
          candidate_found = true;
          candidate.magnitude = magnitude;
          candidate.row = row;
          candidate.column = column;
          candidate.flat_index = row + n * column;
        }
      }
      if (pivot_error.failure >= 0) break;
    }
    pivot_errors[threadIdx.x] = pivot_error;
    pivot_candidates[threadIdx.x] = candidate;
    pivot_found[threadIdx.x] = candidate_found;
    __syncthreads();

    if (threadIdx.x == 0) {
      [&] {
        Real maximum = real_zero<Real>();
        std::size_t pivot_row = k;
        std::size_t pivot_column = k;
        bool found = false;
        bool found_failure = false;
        std::size_t first_error_column = n;
        for (std::size_t index = 0; index < blockDim.x; ++index) {
          const DeviceStatus error = pivot_errors[index];
          if (error.failure >= 0 &&
              (!found_failure || error.column < first_error_column)) {
            found_failure = true;
            first_error_column = error.column;
            set_failure(status, static_cast<NumericalFailure>(error.failure),
                        error.step, error.row, error.column);
          }
        }
        if (found_failure) return;
        for (std::size_t index = 0; index < blockDim.x; ++index) {
          if (!pivot_found[index]) continue;
          const Pivot<Real>& choice = pivot_candidates[index];
          if (!found || real_gt(choice.magnitude, maximum) ||
              (real_eq(choice.magnitude, maximum) &&
               choice.column < pivot_column)) {
            found = true;
            maximum = choice.magnitude;
            pivot_row = choice.row;
            pivot_column = choice.column;
          }
        }
        pivots[k].row = pivot_row;
        pivots[k].column = pivot_column;
        pivots[k].flat_index = pivot_row + n * pivot_column;
        pivots[k].magnitude = maximum;
        if (exact_zero(maximum)) {
          set_failure(status, NumericalFailure::ZeroPivot, k, pivot_row,
                      pivot_column);
          return;
        }

        row_transpositions[k] = static_cast<int>(pivot_row);
        column_transpositions[k] = static_cast<int>(pivot_column);
        if (pivot_row != k) {
          for (std::size_t column = 0; column < n; ++column) {
            const Real temporary = packed[k + n * column];
            packed[k + n * column] = packed[pivot_row + n * column];
            packed[pivot_row + n * column] = temporary;
          }
        }
        if (pivot_column != k) {
          for (std::size_t row = 0; row < n; ++row) {
            const Real temporary = packed[row + n * k];
            packed[row + n * k] = packed[row + n * pivot_column];
            packed[row + n * pivot_column] = temporary;
          }
        }
        if (!isfinite(packed[k + n * k]))
          set_failure(status, NumericalFailure::NonFinitePivot, k, k, k);
      }();
    }
    __syncthreads();
    if (status->failure >= 0) break;

    DeviceStatus local{};
    local.failure = -1;
    for (std::size_t row = k + 1 + threadIdx.x; row < n;
         row += blockDim.x) {
      const Real multiplier = real_div(packed[row + n * k], packed[k + n * k]);
      if (!isfinite(multiplier)) {
        set_failure(&local, NumericalFailure::NonFiniteValue, k, row, k);
        break;
      }
      packed[row + n * k] = multiplier;
    }
    update_status[threadIdx.x] = local;
    __syncthreads();
    if (threadIdx.x == 0 && status->failure < 0) {
      bool found_failure = false;
      DeviceStatus selected{};
      for (std::size_t index = 0; index < blockDim.x; ++index) {
        const DeviceStatus choice = update_status[index];
        if (choice.failure >= 0 &&
            (!found_failure || choice.row < selected.row)) {
          found_failure = true;
          selected = choice;
        }
      }
      if (found_failure)
        set_failure(status, NumericalFailure::NonFiniteValue, selected.step,
                    selected.row, selected.column);
    }
    __syncthreads();
    if (status->failure >= 0) break;

    local = DeviceStatus{};
    local.failure = -1;
    for (std::size_t column = k + 1 + threadIdx.x; column < n;
         column += blockDim.x) {
      for (std::size_t row = k + 1; row < n; ++row) {
        const Real updated =
            real_sub(packed[row + n * column],
                     real_mul(packed[row + n * k], packed[k + n * column]));
        if (!isfinite(updated)) {
          set_failure(&local, NumericalFailure::NonFiniteValue, k, row, column);
          break;
        }
        packed[row + n * column] = updated;
      }
      if (local.failure >= 0) break;
    }
    update_status[threadIdx.x] = local;
    __syncthreads();
    if (threadIdx.x == 0 && status->failure < 0) {
      bool found_failure = false;
      DeviceStatus selected{};
      for (std::size_t index = 0; index < blockDim.x; ++index) {
        const DeviceStatus choice = update_status[index];
        if (choice.failure >= 0 &&
            (!found_failure || choice.column < selected.column)) {
          found_failure = true;
          selected = choice;
        }
      }
      if (found_failure)
        set_failure(status, NumericalFailure::NonFiniteValue, selected.step,
                    selected.row, selected.column);
    }
    __syncthreads();
    if (status->failure >= 0) break;
  }
}

template <typename Real>
__global__ void triangular_solve_kernel(const Real* triangular, const Real* rhs,
                                        Real* output, std::size_t n,
                                        bool unit_lower, DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t index = 0; index < n * n; ++index) {
    if (!isfinite(triangular[index]) || !isfinite(rhs[index])) {
      set_failure(status, NumericalFailure::NonFiniteValue, 0, index % n,
                  index / n);
      return;
    }
  }
  if (!unit_lower) {
    for (std::size_t index = 0; index < n; ++index) {
      const Real diagonal = triangular[index + n * index];
      if (!isfinite(diagonal)) {
        set_failure(status, NumericalFailure::NonFiniteDiagonal, index, index,
                    index);
        return;
      }
      if (exact_zero(diagonal)) {
        set_failure(status, NumericalFailure::ZeroDiagonal, index, index,
                    index);
        return;
      }
    }
  }

  for (std::size_t column = 0; column < n; ++column) {
    if (unit_lower) {
      for (std::size_t row = 0; row < n; ++row) {
        Real value = rhs[row + n * column];
        for (std::size_t k = 0; k < row; ++k) {
          value = real_sub(
              value, real_mul(triangular[row + n * k], output[k + n * column]));
        }
        if (!isfinite(value)) {
          set_failure(status, NumericalFailure::NonFiniteValue, row, row,
                      column);
          return;
        }
        output[row + n * column] = value;
      }
    } else {
      for (std::size_t remaining = n; remaining > 0; --remaining) {
        const std::size_t row = remaining - 1;
        Real value = rhs[row + n * column];
        for (std::size_t k = row + 1; k < n; ++k) {
          value = real_sub(
              value, real_mul(triangular[row + n * k], output[k + n * column]));
        }
        value = real_div(value, triangular[row + n * row]);
        if (!isfinite(value)) {
          set_failure(status, NumericalFailure::NonFiniteValue, row, row,
                      column);
          return;
        }
        output[row + n * column] = value;
      }
    }
  }
}

template <typename Real>
__global__ void lu_solve_kernel(const Real* packed, const int* p_indices,
                                const int* q_indices, const Real* rhs,
                                Real* output, Real* result, std::size_t n,
                                DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t index = 0; index < n * n; ++index) {
    if (!isfinite(packed[index]) || !isfinite(rhs[index])) {
      set_failure(status, NumericalFailure::NonFiniteValue, 0, index % n,
                  index / n);
      return;
    }
  }

  for (std::size_t column = 0; column < n; ++column)
    for (std::size_t row = 0; row < n; ++row)
      output[row + n * column] =
          rhs[static_cast<std::size_t>(p_indices[row]) + n * column];

  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t row = 0; row < n; ++row) {
      Real value = output[row + n * column];
      for (std::size_t k = 0; k < row; ++k)
        value = real_sub(value,
                         real_mul(packed[row + n * k], output[k + n * column]));
      if (!isfinite(value)) {
        set_failure(status, NumericalFailure::NonFiniteValue, row, row, column);
        return;
      }
      output[row + n * column] = value;
    }
  }

  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t remaining = n; remaining > 0; --remaining) {
      const std::size_t row = remaining - 1;
      const Real diagonal = packed[row + n * row];
      if (!isfinite(diagonal)) {
        set_failure(status, NumericalFailure::NonFiniteDiagonal, row, row, row);
        return;
      }
      if (exact_zero(diagonal)) {
        set_failure(status, NumericalFailure::ZeroPivot, row, row, row);
        return;
      }
      Real value = output[row + n * column];
      for (std::size_t k = row + 1; k < n; ++k)
        value = real_sub(value,
                         real_mul(packed[row + n * k], output[k + n * column]));
      value = real_div(value, diagonal);
      if (!isfinite(value)) {
        set_failure(status, NumericalFailure::NonFiniteValue, row, row, column);
        return;
      }
      output[row + n * column] = value;
    }
  }

  for (std::size_t column = 0; column < n; ++column)
    for (std::size_t row = 0; row < n; ++row)
      result[static_cast<std::size_t>(q_indices[row]) + n * column] =
          output[row + n * column];
}

template <typename Real>
__global__ void lu_solve_parallel_kernel(
    const Real* packed, const int* p_indices, const int* q_indices,
    const Real* rhs, Real* output, Real* result, std::size_t n,
    DeviceStatus* status) {
  __shared__ DeviceStatus column_status[128];
  if (blockIdx.x != 0) return;
  if (threadIdx.x == 0) {
    initialize_status(status, n);
    for (std::size_t index = 0; index < n * n; ++index) {
      if (!isfinite(packed[index]) || !isfinite(rhs[index])) {
        set_failure(status, NumericalFailure::NonFiniteValue, 0, index % n,
                    index / n);
        break;
      }
    }
  }
  __syncthreads();
  if (status->failure >= 0) return;

  for (std::size_t index = threadIdx.x; index < n * n; index += blockDim.x) {
    const std::size_t row = index % n;
    const std::size_t column = index / n;
    output[index] = rhs[static_cast<std::size_t>(p_indices[row]) + n * column];
  }
  __syncthreads();

  DeviceStatus local{};
  local.failure = -1;
  for (std::size_t column = threadIdx.x; column < n && local.failure < 0;
       column += blockDim.x) {
    for (std::size_t row = 0; row < n; ++row) {
      Real value = output[row + n * column];
      for (std::size_t k = 0; k < row; ++k)
        value = real_sub(value,
                         real_mul(packed[row + n * k], output[k + n * column]));
      if (!isfinite(value)) {
        set_failure(&local, NumericalFailure::NonFiniteValue, row, row, column);
        break;
      }
      output[row + n * column] = value;
    }
    if (local.failure >= 0) break;
    for (std::size_t remaining = n; remaining > 0; --remaining) {
      const std::size_t row = remaining - 1;
      const Real diagonal = packed[row + n * row];
      if (!isfinite(diagonal)) {
        set_failure(&local, NumericalFailure::NonFiniteDiagonal, row, row, row);
        break;
      }
      if (exact_zero(diagonal)) {
        set_failure(&local, NumericalFailure::ZeroPivot, row, row, row);
        break;
      }
      Real value = output[row + n * column];
      for (std::size_t k = row + 1; k < n; ++k)
        value = real_sub(value,
                         real_mul(packed[row + n * k], output[k + n * column]));
      value = real_div(value, diagonal);
      if (!isfinite(value)) {
        set_failure(&local, NumericalFailure::NonFiniteValue, row, row, column);
        break;
      }
      output[row + n * column] = value;
    }
    if (local.failure >= 0) break;
    for (std::size_t row = 0; row < n; ++row)
      result[static_cast<std::size_t>(q_indices[row]) + n * column] =
          output[row + n * column];
  }
  column_status[threadIdx.x] = local;
  __syncthreads();
  if (threadIdx.x == 0 && status->failure < 0) {
    bool found_failure = false;
    DeviceStatus selected{};
    for (std::size_t index = 0; index < blockDim.x; ++index) {
      const DeviceStatus choice = column_status[index];
      if (choice.failure >= 0 &&
          (!found_failure || choice.column < selected.column)) {
        found_failure = true;
        selected = choice;
      }
    }
    if (found_failure)
      set_failure(status, static_cast<NumericalFailure>(selected.failure),
                  selected.step, selected.row, selected.column);
  }
}

template <typename Real>
__global__ void finite_matrix_kernel(const Real* values, std::size_t n,
                                     DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t index = 0; index < n * n; ++index) {
    if (!isfinite(values[index])) {
      set_failure(status, NumericalFailure::NonFiniteValue, 0, index % n,
                  index / n);
      return;
    }
  }
}

template <typename Real>
__global__ void finite_vector_kernel(const Real* values, std::size_t n,
                                     DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t index = 0; index < n; ++index) {
    if (!isfinite(values[index])) {
      set_failure(status, NumericalFailure::NonFiniteValue, 0, index, 0);
      return;
    }
  }
}

template <typename Real>
__global__ void fill_one_kernel(Real* values, std::size_t n) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (std::size_t index = 0; index < n; ++index) values[index] = real_one<Real>();
}

template <typename Real>
__global__ void diagonal_scales_kernel(const Real* r, Real* diagonal,
                                       Real* inverse, std::size_t n,
                                       DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t index = 0; index < n; ++index) {
    const Real value = r[index + n * index];
    if (!isfinite(value)) {
      set_failure(status, NumericalFailure::NonFiniteDiagonal, index, index,
                  index);
      return;
    }
    if (exact_zero(value)) {
      set_failure(status, NumericalFailure::ZeroDiagonal, index, index, index);
      return;
    }
    diagonal[index] = real_abs(value);
    inverse[index] = real_div(real_one<Real>(), diagonal[index]);
    if (!isfinite(inverse[index])) {
      set_failure(status, NumericalFailure::NonFiniteDiagonal, index, index,
                  index);
      return;
    }
  }
}

template <typename Real>
__global__ void inverse_extrema_kernel(const Real* diagonal, Real* d_min,
                                       Real* d_max, Real* inverse_max,
                                       std::size_t n, DeviceStatus* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  initialize_status(status, n);
  for (std::size_t index = 0; index < n; ++index) {
    if (!isfinite(diagonal[index])) {
      set_failure(status, NumericalFailure::NonFiniteDiagonal, 0, index, 0);
      return;
    }
    d_min[index] = real_lt(diagonal[index], real_one<Real>())
                       ? diagonal[index]
                       : real_one<Real>();
    d_max[index] = real_gt(diagonal[index], real_one<Real>())
                       ? diagonal[index]
                       : real_one<Real>();
    inverse_max[index] = real_div(real_one<Real>(), d_max[index]);
    if (!isfinite(inverse_max[index])) {
      set_failure(status, NumericalFailure::NonFiniteDiagonal, 0, index, 0);
      return;
    }
  }
}

template <typename Real>
DeviceMatrix<Real> copy_matrix(const DeviceMatrix<Real>& input,
                               const char* operation) {
  DeviceMatrix<Real> result(input.rows());
  check_cuda(cudaMemcpy(result.data(), input.data(), input.size() * sizeof(Real),
                        cudaMemcpyDeviceToDevice),
             std::string(operation) + " device copy");
  return result;
}

template <typename Real>
DeviceMatrix<Real> multiply(const DeviceMatrix<Real>& a,
                            const DeviceMatrix<Real>& b,
                            bool transpose_left = false) {
  DeviceMatrix<Real> result(a.rows());
  matmul(a, b, result, transpose_left);
  return result;
}

template <typename Real>
DeviceMatrix<Real> add_matrices(const DeviceMatrix<Real>& a,
                                const DeviceMatrix<Real>& b) {
  DeviceMatrix<Real> result(a.rows());
  add(a, b, result);
  return result;
}

template <typename Real>
DeviceMatrix<Real> scaled_rows(const DeviceMatrix<Real>& input,
                               const DeviceVector<Real>& factors) {
  DeviceMatrix<Real> result(input.rows());
  scale_rows(input, factors, result);
  return result;
}

template <typename Real>
DeviceMatrix<Real> scaled_columns(const DeviceMatrix<Real>& input,
                                  const DeviceVector<Real>& factors) {
  DeviceMatrix<Real> result(input.rows());
  scale_cols(input, factors, result);
  return result;
}

template <typename Real>
void ensure_finite_matrix(const DeviceMatrix<Real>& matrix,
                          const std::string& call_site,
                          NumericalOperation operation) {
  DeviceBuffer<DeviceStatus> status(1, "finite matrix status");
  finite_matrix_kernel<<<1, 1>>>(matrix.data(), matrix.rows(), status.data());
  finish_kernel("finite matrix scan");
  throw_if_failure(download_status(status), call_site, operation);
}

template <typename Real>
void ensure_finite_vector(const DeviceVector<Real>& vector,
                          const std::string& call_site,
                          NumericalOperation operation) {
  DeviceBuffer<DeviceStatus> status(1, "finite vector status");
  finite_vector_kernel<<<1, 1>>>(vector.data(), vector.size(), status.data());
  finish_kernel("finite vector scan");
  throw_if_failure(download_status(status), call_site, operation);
}

template <typename Real>
void ensure_finite_ldr(const Ldr<Real>& ldr, const std::string& call_site) {
  ensure_finite_matrix(ldr.left, call_site, NumericalOperation::LdrProduct);
  ensure_finite_vector(ldr.diagonal, call_site, NumericalOperation::LdrProduct);
  ensure_finite_matrix(ldr.right, call_site, NumericalOperation::LdrProduct);
}

template <typename Real>
void extract_diagonal_scales(const DeviceMatrix<Real>& r,
                             DeviceVector<Real>& diagonal,
                             DeviceVector<Real>& inverse,
                             const std::string& call_site) {
  DeviceBuffer<DeviceStatus> status(1, "QR diagonal status");
  diagonal_scales_kernel<<<1, 1>>>(r.data(), diagonal.data(), inverse.data(),
                                   r.rows(), status.data());
  finish_kernel("QR diagonal extraction");
  throw_if_failure(download_status(status), call_site,
                   NumericalOperation::HouseholderQr);
}

template <typename Real>
void launch_reflector_step(Real* matrix, const Real* packed, const Real* tau,
                           DeviceMatrix<Real>& terms,
                           DeviceVector<Real>& temporary,
                           DeviceVector<Real>& coefficients, std::size_t n,
                           std::size_t k, std::size_t first_column,
                           bool honor_stop, DeviceStatus* status) {
  if (first_column >= n) return;
  const auto blocks = [](std::size_t count) {
    return static_cast<unsigned int>(count / 32 + (count % 32 == 0 ? 0 : 1));
  };
  const std::size_t tail_rows = n - k - 1;
  const std::size_t columns = n - first_column;
  if (tail_rows != 0) {
    reflector_terms_kernel<<<blocks(tail_rows * columns), 32>>>(
        matrix, packed, tau, terms.data(), n, k, first_column, honor_stop,
        status);
  }
  reflector_dot_kernel<<<blocks(columns), 32>>>(
      matrix, terms.data(), tau, temporary.data(), n, k, first_column,
      honor_stop, status);
  if (tail_rows != 0) {
    reflector_coefficients_kernel<<<blocks(tail_rows), 32>>>(
        packed, tau, coefficients.data(), n, k, honor_stop, status);
  }
  reflector_update_kernel<<<blocks((n - k) * columns), 32>>>(
      matrix, tau, temporary.data(), coefficients.data(), n, k, first_column,
      honor_stop, status);
}

template <typename Real>
QrFactorization<Real> factorize_qr(const DeviceMatrix<Real>& matrix,
                                   bool full_pivot,
                                   const std::string& call_site) {
  validate_matrix(matrix, call_site.c_str());
  const std::size_t n = matrix.rows();
  DeviceMatrix<Real> packed = copy_matrix(matrix, call_site.c_str());
  DeviceMatrix<Real> q(n);
  DeviceMatrix<Real> r(n);
  DeviceVector<Real> tau(n);
  DeviceVector<Real> work(n);
  DeviceMatrix<Real> reflector_terms(n);
  DeviceVector<Real> reflector_temporary(n);
  DeviceVector<Real> reflector_coefficients(n);
  DeviceBuffer<int> row_transpositions(n, "QR row transpositions");
  DeviceBuffer<int> column_transpositions(n, "QR column transpositions");
  DeviceBuffer<Pivot<Real>> pivots(n, "QR pivots");
  DeviceBuffer<DeviceStatus> status(1, "QR status");

  DeviceStatus factor_status{};
  if (n <= 2) {
    qr_factor_single_block_kernel<<<1, 128>>>(
        packed.data(), tau.data(), row_transpositions.data(),
        column_transpositions.data(), pivots.data(), n, full_pivot,
        status.data());
    finish_kernel("single-block Householder QR factorization");
    factor_status = download_status(status);
  } else {
    qr_initialize_kernel<<<1, 1>>>(tau.data(), row_transpositions.data(),
                                   column_transpositions.data(), n, status.data());
    for (std::size_t k = 0; k < n; ++k) {
      const unsigned int pivot_blocks =
          static_cast<unsigned int>((n - k + 31) / 32);
      qr_pivot_search_kernel<<<pivot_blocks, 32>>>(
          packed.data(), pivots.data(), n, k, status.data());
      qr_factor_step_kernel<<<1, 1>>>(
          packed.data(), tau.data(), work.data(), row_transpositions.data(),
          column_transpositions.data(), pivots.data(), n, k, full_pivot,
          status.data());
      if (k + 1 < n) {
        const unsigned int reflector_blocks =
            static_cast<unsigned int>((n - k - 1 + 31) / 32);
        qr_householder_vector_kernel<<<reflector_blocks, 32>>>(
            packed.data(), work.data(), n, k, status.data());
        launch_reflector_step(
            packed.data(), packed.data(), tau.data(), reflector_terms,
            reflector_temporary, reflector_coefficients, n, k, k + 1, true,
            status.data());
      }
      finish_kernel("multi-block Householder QR factorization step");
      factor_status = download_status(status);
      if (factor_status.failure >= 0 || factor_status.stop != 0) break;
    }
  }
  if (factor_status.failure >= 0) {
    check_cuda(cudaMemcpy(packed.data(), matrix.data(),
                          matrix.size() * sizeof(Real), cudaMemcpyDeviceToDevice),
               "serial QR failure recovery copy");
    qr_factor_kernel<<<1, 1>>>(packed.data(), tau.data(),
                               row_transpositions.data(),
                               column_transpositions.data(), pivots.data(), n,
                               full_pivot, status.data());
    finish_kernel("serial Householder QR failure recovery");
    factor_status = download_status(status);
  }
  throw_if_failure(factor_status, call_site, NumericalOperation::HouseholderQr);
  const std::size_t nonzero_pivots = factor_status.pivot_count;
  DeviceStatus form_status{};
  if (n <= 2) {
    form_qr_single_block_kernel<<<1, 128>>>(
        packed.data(), tau.data(), row_transpositions.data(), q.data(), r.data(),
        n, full_pivot, status.data());
    finish_kernel("single-block Householder QR Q formation");
    form_status = download_status(status);
  } else {
    form_qr_initialize_kernel<<<static_cast<unsigned int>((n * n + 31) / 32),
                                32>>>(packed.data(), q.data(), r.data(), n);
    for (std::size_t remaining = n; remaining > 0; --remaining) {
      const std::size_t k = remaining - 1;
      launch_reflector_step(
          q.data(), packed.data(), tau.data(), reflector_terms,
          reflector_temporary, reflector_coefficients, n, k, k, false,
          status.data());
      if (full_pivot) {
        form_qr_row_swap_kernel<<<static_cast<unsigned int>((n + 31) / 32),
                                  32>>>(q.data(), row_transpositions.data(), n,
                                        k, status.data());
      }
      finish_kernel("multi-block Householder QR Q-formation step");
      form_status = download_status(status);
      if (form_status.failure >= 0) break;
    }
  }
  if (form_status.failure >= 0) {
    form_qr_kernel<<<1, 1>>>(packed.data(), tau.data(),
                             row_transpositions.data(), q.data(), r.data(), n,
                             full_pivot, status.data());
    finish_kernel("serial Householder QR Q-formation failure recovery");
    form_status = download_status(status);
  }
  throw_if_failure(form_status, call_site, NumericalOperation::HouseholderQr);

  std::vector<int> host_rows = row_transpositions.download(n);
  std::vector<int> host_columns = column_transpositions.download(n);
  std::vector<Pivot<Real>> host_pivots = pivots.download(n);
  host_pivots.resize(nonzero_pivots);
  std::vector<int> column_permutation(n);
  for (std::size_t index = 0; index < n; ++index)
    column_permutation[index] = static_cast<int>(index);
  if (full_pivot) {
    for (std::size_t k = 0; k < n; ++k)
      std::swap(column_permutation[k],
                column_permutation[static_cast<std::size_t>(host_columns[k])]);
  }
  return QrFactorization<Real>(
      std::move(packed), std::move(q), std::move(r), std::move(tau),
      std::move(host_rows), std::move(host_columns),
      std::move(column_permutation), std::move(host_pivots), nonzero_pivots);
}

template <typename Real>
LuFactorization<Real> factorize_lu(const DeviceMatrix<Real>& matrix,
                                   LuCallSite call_site) {
  validate_matrix(matrix, "complete_pivot_lu");
  const std::size_t n = matrix.rows();
  DeviceMatrix<Real> packed = copy_matrix(matrix, "complete_pivot_lu");
  DeviceBuffer<int> row_transpositions(n, "LU row transpositions");
  DeviceBuffer<int> column_transpositions(n, "LU column transpositions");
  DeviceBuffer<Pivot<Real>> pivots(n, "LU pivots");
  DeviceBuffer<DeviceStatus> status(1, "LU status");
  lu_factor_parallel_kernel<<<1, 128>>>(
      packed.data(), row_transpositions.data(), column_transpositions.data(),
      pivots.data(), n, status.data());
  finish_kernel("complete-pivot LU factorization");
  DeviceStatus factor_status = download_status(status);
  if (factor_status.failure >= 0) {
    check_cuda(cudaMemcpy(packed.data(), matrix.data(),
                          matrix.size() * sizeof(Real), cudaMemcpyDeviceToDevice),
               "serial LU failure recovery copy");
    lu_factor_kernel<<<1, 1>>>(packed.data(), row_transpositions.data(),
                               column_transpositions.data(), pivots.data(), n,
                               status.data());
    finish_kernel("serial complete-pivot LU failure recovery");
    factor_status = download_status(status);
  }
  throw_if_failure(factor_status, to_string(call_site),
                   NumericalOperation::CompletePivotLu);

  std::vector<int> host_rows = row_transpositions.download(n);
  std::vector<int> host_columns = column_transpositions.download(n);
  std::vector<Pivot<Real>> host_pivots = pivots.download(n);
  std::vector<int> p_indices(n);
  std::vector<int> q_indices(n);
  for (std::size_t index = 0; index < n; ++index) {
    p_indices[index] = static_cast<int>(index);
    q_indices[index] = static_cast<int>(index);
  }
  for (std::size_t k = 0; k < n; ++k)
    std::swap(p_indices[k],
              p_indices[static_cast<std::size_t>(host_rows[k])]);
  for (std::size_t k = 0; k < n; ++k)
    std::swap(q_indices[k],
              q_indices[static_cast<std::size_t>(host_columns[k])]);
  return LuFactorization<Real>(
      std::move(packed), std::move(host_rows), std::move(host_columns),
      std::move(p_indices), std::move(q_indices), std::move(host_pivots),
      call_site);
}

void validate_permutation(const std::vector<int>& permutation, std::size_t n,
                          const char* operation) {
  if (permutation.size() != n) {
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
void solve_lu(const LuFactorization<Real>& lu, const DeviceMatrix<Real>& rhs,
              DeviceMatrix<Real>& output) {
  validate_same_shape(lu.packed, rhs, "solve_complete_pivot_lu");
  validate_same_shape(lu.packed, output, "solve_complete_pivot_lu");
  const std::size_t n = lu.size();
  validate_permutation(lu.p_indices, n, "solve_complete_pivot_lu");
  validate_permutation(lu.q_indices, n, "solve_complete_pivot_lu");
  DeviceBuffer<int> p_indices(n, "LU P permutation");
  DeviceBuffer<int> q_indices(n, "LU Q permutation");
  p_indices.upload(lu.p_indices);
  q_indices.upload(lu.q_indices);
  DeviceMatrix<Real> work(n);
  DeviceMatrix<Real> computed(n);
  DeviceBuffer<DeviceStatus> status(1, "LU solve status");
  lu_solve_parallel_kernel<<<1, 128>>>(
      lu.packed.data(), p_indices.data(), q_indices.data(), rhs.data(),
      work.data(), computed.data(), n, status.data());
  finish_kernel("complete-pivot LU solve");
  DeviceStatus solve_status = download_status(status);
  if (solve_status.failure >= 0) {
    lu_solve_kernel<<<1, 1>>>(lu.packed.data(), p_indices.data(), q_indices.data(),
                              rhs.data(), work.data(), computed.data(), n,
                              status.data());
    finish_kernel("serial complete-pivot LU solve failure recovery");
    solve_status = download_status(status);
  }
  throw_if_failure(solve_status, to_string(lu.site),
                   NumericalOperation::LuSolve);
  output = std::move(computed);
}

template <typename Real>
struct InverseScaling {
  explicit InverseScaling(std::size_t n) : minimum(n), maximum(n), inverse(n) {}
  DeviceVector<Real> minimum;
  DeviceVector<Real> maximum;
  DeviceVector<Real> inverse;
};

template <typename Real>
InverseScaling<Real> inverse_scaling(const Ldr<Real>& ldr,
                                     const std::string& call_site) {
  InverseScaling<Real> result(ldr.size());
  DeviceBuffer<DeviceStatus> status(1, "LDR inverse scaling status");
  inverse_extrema_kernel<<<1, 1>>>(ldr.diagonal.data(), result.minimum.data(),
                                   result.maximum.data(), result.inverse.data(),
                                   ldr.size(), status.data());
  finish_kernel("LDR inverse diagonal scaling");
  throw_if_failure(download_status(status), call_site,
                   NumericalOperation::LdrProduct);
  return result;
}

template <typename Real>
Ldr<Real> make_identity(std::size_t n) {
  if (n == 0) throw MatrixShapeError("identity_ldr requires nonempty input");
  DeviceMatrix<Real> left = DeviceMatrix<Real>::identity(n);
  DeviceVector<Real> diagonal(n);
  fill_one_kernel<<<1, 1>>>(diagonal.data(), n);
  finish_kernel("identity LDR diagonal");
  DeviceMatrix<Real> right = DeviceMatrix<Real>::identity(n);
  return Ldr<Real>(std::move(left), std::move(diagonal), std::move(right));
}

template <typename Real>
Ldr<Real> make_ldr_impl(const DeviceMatrix<Real>& matrix) {
  QrFactorization<Real> qr =
      factorize_qr(matrix, true, "make_ldr");
  DeviceVector<Real> diagonal(matrix.rows());
  DeviceVector<Real> inverse_diagonal(matrix.rows());
  extract_diagonal_scales(qr.r, diagonal, inverse_diagonal, "make_ldr");
  DeviceMatrix<Real> scaled = scaled_rows(qr.r, inverse_diagonal);
  std::vector<int> inverse_column_permutation(matrix.rows());
  for (std::size_t index = 0; index < matrix.rows(); ++index) {
    inverse_column_permutation[static_cast<std::size_t>(
        qr.column_permutation[index])] = static_cast<int>(index);
  }
  DeviceMatrix<Real> right(matrix.rows());
  apply_column_permutation(scaled, inverse_column_permutation, right);
  ensure_finite_matrix(right, "make_ldr", NumericalOperation::LdrProduct);
  return Ldr<Real>(std::move(qr.q), std::move(diagonal), std::move(right));
}

template <typename Real>
Ldr<Real> prepend_ldr_impl(const Ldr<Real>& previous,
                           const DeviceMatrix<Real>& b) {
  DeviceMatrix<Real> product = multiply(b, previous.left);
  DeviceMatrix<Real> weighted = scaled_columns(product, previous.diagonal);
  QrFactorization<Real> qr = factorize_qr(weighted, false, "prepend_ldr");
  DeviceVector<Real> diagonal(previous.size());
  DeviceVector<Real> inverse_diagonal(previous.size());
  extract_diagonal_scales(qr.r, diagonal, inverse_diagonal, "prepend_ldr");
  DeviceMatrix<Real> scaled = scaled_rows(qr.r, inverse_diagonal);
  DeviceMatrix<Real> right = multiply(scaled, previous.right);
  ensure_finite_matrix(right, "prepend_ldr", NumericalOperation::LdrProduct);
  return Ldr<Real>(std::move(qr.q), std::move(diagonal), std::move(right));
}

}  // namespace

NumericalError::NumericalError(std::string call_site,
                               NumericalOperation operation,
                               NumericalFailure failure, std::size_t step,
                               std::size_t row, std::size_t column)
    : std::runtime_error(numerical_message(call_site, operation, failure, step,
                                           row, column)),
      call_site_(std::move(call_site)),
      operation_(operation),
      failure_(failure),
      step_(step),
      row_(row),
      column_(column) {}

template <typename Real>
Ldr<Real> identity_ldr(std::size_t n) {
  return make_identity<Real>(n);
}

template <typename Real>
void identity_ldr(std::size_t n, Ldr<Real>& output) {
  validate_ldr(output, "identity_ldr");
  if (output.size() != n)
    throw MatrixShapeError("identity_ldr: output shape differs");
  Ldr<Real> computed = make_identity<Real>(n);
  output = std::move(computed);
}

template <typename Real>
QrFactorization<Real> householder_qr(const DeviceMatrix<Real>& matrix) {
  return factorize_qr(matrix, false, "householder_qr");
}

template <typename Real>
void householder_qr(const DeviceMatrix<Real>& matrix,
                    QrFactorization<Real>& output) {
  validate_qr_output(matrix, output, "householder_qr");
  QrFactorization<Real> computed =
      factorize_qr(matrix, false, "householder_qr");
  output = std::move(computed);
}

template <typename Real>
QrFactorization<Real> full_pivot_householder_qr(
    const DeviceMatrix<Real>& matrix) {
  return factorize_qr(matrix, true, "full_pivot_householder_qr");
}

template <typename Real>
void full_pivot_householder_qr(const DeviceMatrix<Real>& matrix,
                               QrFactorization<Real>& output) {
  validate_qr_output(matrix, output, "full_pivot_householder_qr");
  QrFactorization<Real> computed =
      factorize_qr(matrix, true, "full_pivot_householder_qr");
  output = std::move(computed);
}

template <typename Real>
Ldr<Real> make_ldr(const DeviceMatrix<Real>& matrix) {
  return make_ldr_impl(matrix);
}

template <typename Real>
void make_ldr(const DeviceMatrix<Real>& matrix, Ldr<Real>& output) {
  validate_matrix(matrix, "make_ldr");
  validate_ldr(output, "make_ldr");
  if (matrix.rows() != output.size())
    throw MatrixShapeError("make_ldr: output shape differs");
  Ldr<Real> computed = make_ldr_impl(matrix);
  output = std::move(computed);
}

template <typename Real>
Ldr<Real> prepend_ldr(const Ldr<Real>& previous,
                      const DeviceMatrix<Real>& b) {
  validate_ldr(previous, "prepend_ldr");
  validate_same_shape(previous.left, b, "prepend_ldr");
  ensure_finite_ldr(previous, "prepend_ldr");
  ensure_finite_matrix(b, "prepend_ldr", NumericalOperation::HouseholderQr);
  return prepend_ldr_impl(previous, b);
}

template <typename Real>
void prepend_ldr(const Ldr<Real>& previous, const DeviceMatrix<Real>& b,
                 Ldr<Real>& output) {
  validate_ldr_output(previous, output, "prepend_ldr");
  validate_same_shape(previous.left, b, "prepend_ldr");
  ensure_finite_ldr(previous, "prepend_ldr");
  ensure_finite_matrix(b, "prepend_ldr", NumericalOperation::HouseholderQr);
  Ldr<Real> computed = prepend_ldr_impl(previous, b);
  output = std::move(computed);
}

template <typename Real>
LuFactorization<Real> complete_pivot_lu(const DeviceMatrix<Real>& matrix,
                                        LuCallSite call_site) {
  return factorize_lu(matrix, call_site);
}

template <typename Real>
void complete_pivot_lu(const DeviceMatrix<Real>& matrix, LuCallSite call_site,
                       LuFactorization<Real>& output) {
  validate_lu_output(matrix, output, "complete_pivot_lu");
  LuFactorization<Real> computed = factorize_lu(matrix, call_site);
  output = std::move(computed);
}

template <typename Real>
void triangular_solve(const DeviceMatrix<Real>& triangular,
                      const DeviceMatrix<Real>& rhs, TriangularKind kind,
                      DeviceMatrix<Real>& output) {
  validate_same_shape(triangular, rhs, "triangular_solve");
  validate_same_shape(triangular, output, "triangular_solve");
  DeviceMatrix<Real> computed(triangular.rows());
  DeviceBuffer<DeviceStatus> status(1, "triangular solve status");
  triangular_solve_kernel<<<1, 1>>>(
      triangular.data(), rhs.data(), computed.data(), triangular.rows(),
      kind == TriangularKind::UnitLower, status.data());
  finish_kernel("triangular solve");
  throw_if_failure(download_status(status), "triangular_solve",
                   NumericalOperation::TriangularSolve);
  output = std::move(computed);
}

template <typename Real>
void solve_complete_pivot_lu(const LuFactorization<Real>& lu,
                             const DeviceMatrix<Real>& rhs,
                             DeviceMatrix<Real>& output) {
  solve_lu(lu, rhs, output);
}

template <typename Real>
DeviceMatrix<Real> pivoted_inverse(const DeviceMatrix<Real>& matrix,
                                   LuCallSite call_site) {
  DeviceMatrix<Real> result(matrix.rows());
  pivoted_inverse(matrix, call_site, result);
  return result;
}

template <typename Real>
void pivoted_inverse(const DeviceMatrix<Real>& matrix, LuCallSite call_site,
                     DeviceMatrix<Real>& output) {
  validate_same_shape(matrix, output, "pivoted_inverse");
  LuFactorization<Real> lu = factorize_lu(matrix, call_site);
  DeviceMatrix<Real> identity = DeviceMatrix<Real>::identity(matrix.rows());
  solve_lu(lu, identity, output);
}

template <typename Real>
DeviceMatrix<Real> inverse_identity_plus(const Ldr<Real>& a) {
  DeviceMatrix<Real> result(a.size());
  inverse_identity_plus(a, result);
  return result;
}

template <typename Real>
void inverse_identity_plus(const Ldr<Real>& a, DeviceMatrix<Real>& output) {
  validate_ldr(a, "inverse_identity_plus");
  validate_same_shape(a.left, output, "inverse_identity_plus");
  ensure_finite_ldr(a, "inverse_identity_plus");
  InverseScaling<Real> scaling = inverse_scaling(a, "inverse_identity_plus");
  DeviceMatrix<Real> inverse_right =
      pivoted_inverse(a.right, LuCallSite::IdentityRight);
  DeviceMatrix<Real> r_d_max = scaled_columns(inverse_right, scaling.inverse);
  DeviceMatrix<Real> left_d_min = scaled_columns(a.left, scaling.minimum);
  DeviceMatrix<Real> middle = add_matrices(r_d_max, left_d_min);
  DeviceMatrix<Real> inverse_middle =
      pivoted_inverse(middle, LuCallSite::IdentityMiddle);
  DeviceMatrix<Real> computed = multiply(r_d_max, inverse_middle);
  ensure_finite_matrix(computed, "inverse_identity_plus",
                       NumericalOperation::LdrProduct);
  output = std::move(computed);
}

template <typename Real>
DeviceMatrix<Real> inverse_inverse_plus(const Ldr<Real>& u, const Ldr<Real>& v) {
  DeviceMatrix<Real> result(u.size());
  inverse_inverse_plus(u, v, result);
  return result;
}

template <typename Real>
void inverse_inverse_plus(const Ldr<Real>& u, const Ldr<Real>& v,
                          DeviceMatrix<Real>& output) {
  validate_ldr(u, "inverse_inverse_plus");
  validate_ldr(v, "inverse_inverse_plus");
  if (u.size() != v.size())
    throw MatrixShapeError("inverse_inverse_plus: LDR shapes differ");
  validate_same_shape(u.left, output, "inverse_inverse_plus");
  ensure_finite_ldr(u, "inverse_inverse_plus");
  ensure_finite_ldr(v, "inverse_inverse_plus");
  InverseScaling<Real> us = inverse_scaling(u, "inverse_inverse_plus");
  InverseScaling<Real> vs = inverse_scaling(v, "inverse_inverse_plus");

  DeviceMatrix<Real> inverse_v_right =
      pivoted_inverse(v.right, LuCallSite::PairRight);
  DeviceMatrix<Real> rv_dv_max = scaled_columns(inverse_v_right, vs.inverse);
  DeviceMatrix<Real> scaled_u_left = scaled_columns(u.left, us.inverse);
  DeviceMatrix<Real> first = multiply(scaled_u_left, rv_dv_max, true);

  DeviceMatrix<Real> du_min_u_right = scaled_rows(u.right, us.minimum);
  DeviceMatrix<Real> second = multiply(du_min_u_right, v.left);
  second = scaled_columns(second, vs.minimum);
  DeviceMatrix<Real> middle = add_matrices(first, second);
  DeviceMatrix<Real> inverse_middle =
      pivoted_inverse(middle, LuCallSite::PairMiddle);

  DeviceMatrix<Real> computed = multiply(rv_dv_max, inverse_middle);
  computed = scaled_columns(computed, us.minimum);
  DeviceMatrix<Real> final = multiply(computed, u.right);
  ensure_finite_matrix(final, "inverse_inverse_plus",
                       NumericalOperation::LdrProduct);
  output = std::move(final);
}

template struct Ldr<double>;
template struct Ldr<DoubleDouble>;
template struct QrFactorization<double>;
template struct QrFactorization<DoubleDouble>;
template struct LuFactorization<double>;
template struct LuFactorization<DoubleDouble>;

template Ldr<double> identity_ldr<double>(std::size_t);
template Ldr<DoubleDouble> identity_ldr<DoubleDouble>(std::size_t);
template void identity_ldr<double>(std::size_t, Ldr<double>&);
template void identity_ldr<DoubleDouble>(std::size_t, Ldr<DoubleDouble>&);
template QrFactorization<double> householder_qr<double>(
    const DeviceMatrix<double>&);
template QrFactorization<DoubleDouble> householder_qr<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&);
template void householder_qr<double>(const DeviceMatrix<double>&,
                                     QrFactorization<double>&);
template void householder_qr<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&, QrFactorization<DoubleDouble>&);
template QrFactorization<double> full_pivot_householder_qr<double>(
    const DeviceMatrix<double>&);
template QrFactorization<DoubleDouble> full_pivot_householder_qr<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&);
template void full_pivot_householder_qr<double>(
    const DeviceMatrix<double>&, QrFactorization<double>&);
template void full_pivot_householder_qr<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&, QrFactorization<DoubleDouble>&);
template Ldr<double> make_ldr<double>(const DeviceMatrix<double>&);
template Ldr<DoubleDouble> make_ldr<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&);
template void make_ldr<double>(const DeviceMatrix<double>&, Ldr<double>&);
template void make_ldr<DoubleDouble>(const DeviceMatrix<DoubleDouble>&,
                                     Ldr<DoubleDouble>&);
template Ldr<double> prepend_ldr<double>(const Ldr<double>&,
                                         const DeviceMatrix<double>&);
template Ldr<DoubleDouble> prepend_ldr<DoubleDouble>(
    const Ldr<DoubleDouble>&, const DeviceMatrix<DoubleDouble>&);
template void prepend_ldr<double>(const Ldr<double>&,
                                  const DeviceMatrix<double>&, Ldr<double>&);
template void prepend_ldr<DoubleDouble>(const Ldr<DoubleDouble>&,
                                        const DeviceMatrix<DoubleDouble>&,
                                        Ldr<DoubleDouble>&);
template LuFactorization<double> complete_pivot_lu<double>(
    const DeviceMatrix<double>&, LuCallSite);
template LuFactorization<DoubleDouble> complete_pivot_lu<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&, LuCallSite);
template void complete_pivot_lu<double>(const DeviceMatrix<double>&, LuCallSite,
                                        LuFactorization<double>&);
template void complete_pivot_lu<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&, LuCallSite,
    LuFactorization<DoubleDouble>&);
template void triangular_solve<double>(const DeviceMatrix<double>&,
                                       const DeviceMatrix<double>&,
                                       TriangularKind, DeviceMatrix<double>&);
template void triangular_solve<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&, const DeviceMatrix<DoubleDouble>&,
    TriangularKind, DeviceMatrix<DoubleDouble>&);
template void solve_complete_pivot_lu<double>(const LuFactorization<double>&,
                                              const DeviceMatrix<double>&,
                                              DeviceMatrix<double>&);
template void solve_complete_pivot_lu<DoubleDouble>(
    const LuFactorization<DoubleDouble>&, const DeviceMatrix<DoubleDouble>&,
    DeviceMatrix<DoubleDouble>&);
template DeviceMatrix<double> pivoted_inverse<double>(
    const DeviceMatrix<double>&, LuCallSite);
template DeviceMatrix<DoubleDouble> pivoted_inverse<DoubleDouble>(
    const DeviceMatrix<DoubleDouble>&, LuCallSite);
template void pivoted_inverse<double>(const DeviceMatrix<double>&, LuCallSite,
                                      DeviceMatrix<double>&);
template void pivoted_inverse<DoubleDouble>(const DeviceMatrix<DoubleDouble>&,
                                            LuCallSite,
                                            DeviceMatrix<DoubleDouble>&);
template DeviceMatrix<double> inverse_identity_plus<double>(
    const Ldr<double>&);
template DeviceMatrix<DoubleDouble> inverse_identity_plus<DoubleDouble>(
    const Ldr<DoubleDouble>&);
template void inverse_identity_plus<double>(const Ldr<double>&,
                                            DeviceMatrix<double>&);
template void inverse_identity_plus<DoubleDouble>(
    const Ldr<DoubleDouble>&, DeviceMatrix<DoubleDouble>&);
template DeviceMatrix<double> inverse_inverse_plus<double>(
    const Ldr<double>&, const Ldr<double>&);
template DeviceMatrix<DoubleDouble> inverse_inverse_plus<DoubleDouble>(
    const Ldr<DoubleDouble>&, const Ldr<DoubleDouble>&);
template void inverse_inverse_plus<double>(const Ldr<double>&,
                                           const Ldr<double>&,
                                           DeviceMatrix<double>&);
template void inverse_inverse_plus<DoubleDouble>(
    const Ldr<DoubleDouble>&, const Ldr<DoubleDouble>&,
    DeviceMatrix<DoubleDouble>&);

}  // namespace dqmc::gpu
