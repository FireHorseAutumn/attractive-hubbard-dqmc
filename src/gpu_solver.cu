#include "dqmc/gpu_solver.cuh"

#include "dqmc/gpu_ldr.cuh"
#include "checkpoint_internal.hpp"

#include <Eigen/Eigenvalues>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dqmc::gpu {
namespace {

void check_cuda(cudaError_t status, const std::string& operation) {
  if (status != cudaSuccess) throw CudaError(operation, status);
}

void finish_kernel(const char* operation) {
  check_cuda(cudaGetLastError(), std::string(operation) + " launch");
  check_cuda(cudaDeviceSynchronize(),
             std::string(operation) + " synchronization");
}

unsigned int linear_blocks(std::size_t count) {
  constexpr std::size_t threads = 128;
  const std::size_t blocks = (count + threads - 1) / threads;
  if (blocks == 0 || blocks > std::numeric_limits<unsigned int>::max())
    throw MatrixShapeError("solver shape exceeds the linear launch geometry");
  return static_cast<unsigned int>(blocks);
}

std::size_t checked_product(std::size_t a, std::size_t b,
                            const char* description) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::invalid_argument(std::string(description) + " overflows size_t");
  return a * b;
}

int checked_nsites(const Parameters& params) {
  if (params.lx <= 0 || params.ly <= 0)
    throw std::invalid_argument("invalid GPU checkpoint lattice size");
  const long long count = static_cast<long long>(params.lx) * params.ly;
  if (count > std::numeric_limits<int>::max())
    throw std::invalid_argument("GPU checkpoint lattice is too large");
  return static_cast<int>(count);
}

std::size_t checked_field_count(const Parameters& params, int nsites) {
  if (params.slices <= 0)
    throw std::invalid_argument("invalid GPU checkpoint slice count");
  return checked_product(static_cast<std::size_t>(nsites),
                         static_cast<std::size_t>(params.slices),
                         "GPU checkpoint field count");
}

std::size_t checked_b_count(const Parameters& params, int nsites) {
  const std::size_t matrix_size = checked_product(
      static_cast<std::size_t>(nsites), static_cast<std::size_t>(nsites),
      "GPU checkpoint B-matrix size");
  return checked_product(matrix_size, static_cast<std::size_t>(params.slices),
                         "GPU checkpoint B-matrix storage");
}

template <typename T>
class DeviceAllocation {
 public:
  explicit DeviceAllocation(std::size_t count) : count_(count) {
    if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::invalid_argument("invalid GPU solver allocation size");
    check_cuda(cudaMalloc(&data_, count * sizeof(T)),
               "GpuSolver device allocation");
  }

  ~DeviceAllocation() noexcept {
    if (data_ != nullptr) (void)cudaFree(data_);
  }

  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return count_; }

  void upload(const std::vector<T>& host, const char* operation) {
    if (host.size() != count_)
      throw std::invalid_argument(std::string(operation) + ": size mismatch");
    check_cuda(cudaMemcpy(data_, host.data(), count_ * sizeof(T),
                          cudaMemcpyHostToDevice),
               operation);
    check_cuda(cudaDeviceSynchronize(),
               std::string(operation) + " synchronization");
  }

  void upload_value(const T& host, const char* operation) {
    if (count_ != 1) throw std::logic_error("invalid scalar device upload");
    check_cuda(cudaMemcpy(data_, &host, sizeof(T), cudaMemcpyHostToDevice),
               operation);
    check_cuda(cudaDeviceSynchronize(),
               std::string(operation) + " synchronization");
  }

  std::vector<T> download(const char* operation) const {
    std::vector<T> host(count_);
    check_cuda(cudaMemcpy(host.data(), data_, count_ * sizeof(T),
                          cudaMemcpyDeviceToHost),
               operation);
    check_cuda(cudaDeviceSynchronize(),
               std::string(operation) + " synchronization");
    return host;
  }

  T download_value(const char* operation) const {
    if (count_ != 1) throw std::logic_error("invalid scalar device download");
    T host;
    check_cuda(cudaMemcpy(&host, data_, sizeof(T), cudaMemcpyDeviceToHost),
               operation);
    check_cuda(cudaDeviceSynchronize(),
               std::string(operation) + " synchronization");
    return host;
  }

 private:
  std::size_t count_ = 0;
  T* data_ = nullptr;
};

template <typename Real>
struct DeviceState {
  std::uint64_t accepted;
  std::uint64_t attempted;
  std::uint64_t green_rebuilds;
  Real sweep_frobenius;
  Real sweep_diagonal;
  Real cumulative_frobenius;
  Real cumulative_diagonal;
  int sweep_finite;
  int finite;
};

template <typename Real>
__global__ void begin_sweep_kernel(DeviceState<Real>* state) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  state->sweep_frobenius = real_from_fp64<Real>(0.0);
  state->sweep_diagonal = real_from_fp64<Real>(0.0);
  state->sweep_finite = 1;
}

template <typename Real>
__global__ void attempt_flip_kernel(
    std::int8_t* fields, double* bmat, Real* green, Real* rank_column,
    Real* rank_row, const double* uniforms, const Real* flip_r,
    const double* flip_r_fp64, const Real* flip_weight,
    DeviceState<Real>* state, std::size_t n, int slice, int site) {
  __shared__ Real shared_scale;
  __shared__ int shared_accepted;

  const std::size_t field_index = static_cast<std::size_t>(slice) * n + site;
  if (threadIdx.x == 0) {
    const int old_field = fields[field_index];
    const int sign_index = old_field > 0 ? 0 : 1;
    const Real one = real_from_fp64<Real>(1.0);
    const Real r = flip_r[sign_index];
    const Real delta = real_sub(r, one);
    const Real ratio = real_add(
        one, real_mul(delta,
                      real_sub(one, green[site + n * static_cast<std::size_t>(site)])));
    const Real weight_ratio = real_mul(real_mul(ratio, ratio),
                                       flip_weight[sign_index]);
    ++state->attempted;
    const Real uniform = real_from_fp64<Real>(uniforms[field_index]);
    shared_accepted = real_ge(uniform, weight_ratio) ? 0 : 1;
    if (shared_accepted != 0) shared_scale = real_div(delta, ratio);
  }
  __syncthreads();
  if (shared_accepted == 0) return;

  const int old_field = fields[field_index];
  const int sign_index = old_field > 0 ? 0 : 1;
  for (std::size_t index = threadIdx.x; index < n; index += blockDim.x) {
    rank_column[index] = real_sub(
        real_from_fp64<Real>(index == static_cast<std::size_t>(site) ? 1.0 : 0.0),
        green[index + n * static_cast<std::size_t>(site)]);
    rank_row[index] = green[site + n * index];
  }
  __syncthreads();

  for (std::size_t flat = threadIdx.x; flat < n * n; flat += blockDim.x) {
    const std::size_t row = flat % n;
    const std::size_t column = flat / n;
    green[flat] = real_sub(
        green[flat],
        real_mul(shared_scale, real_mul(rank_column[row], rank_row[column])));
  }

  const std::size_t b_offset = static_cast<std::size_t>(slice) * n * n;
  for (std::size_t row = threadIdx.x; row < n; row += blockDim.x) {
    const std::size_t index = b_offset + row + n * static_cast<std::size_t>(site);
    bmat[index] = bmat[index] * flip_r_fp64[sign_index];
  }
  if (threadIdx.x == 0) {
    fields[field_index] = static_cast<std::int8_t>(-fields[field_index]);
    ++state->accepted;
  }
}

template <typename Real>
__global__ void rescale_green_kernel(Real* green, const std::int8_t* fields,
                                     const Real* field_exp, std::size_t n,
                                     int slice) {
  const std::size_t flat =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= n * n) return;
  const std::size_t row = flat % n;
  const std::size_t column = flat / n;
  const std::size_t field_offset = static_cast<std::size_t>(slice) * n;
  const int difference = fields[field_offset + row] - fields[field_offset + column];
  const int factor_index = difference == 0 ? 1 : (difference > 0 ? 2 : 0);
  green[flat] = real_mul(green[flat], field_exp[factor_index]);
}

template <typename Real>
__global__ void convert_b_kernel(const double* input, Real* output,
                                 std::size_t count) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) output[index] = real_from_fp64<Real>(input[index]);
}

template <typename Real>
__global__ void drift_kernel(const Real* propagated, const Real* stabilized,
                             DeviceState<Real>* state, std::size_t n) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const Real zero = real_from_fp64<Real>(0.0);
  Real squared = zero;
  Real diagonal = zero;
  bool matrices_finite = true;
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t column = 0; column < n; ++column) {
      const std::size_t index = row + n * column;
      if (!isfinite(propagated[index]) || !isfinite(stabilized[index]))
        matrices_finite = false;
      const Real difference = real_sub(propagated[index], stabilized[index]);
      squared = real_add(squared, real_mul(difference, difference));
    }
    const std::size_t index = row + n * row;
    const Real difference = real_abs(real_sub(propagated[index], stabilized[index]));
    if (real_gt(difference, diagonal)) diagonal = difference;
  }
  const Real frobenius = real_div(
      real_sqrt(squared), real_from_fp64<Real>(static_cast<double>(n)));
  const bool finite = matrices_finite && isfinite(frobenius) && isfinite(diagonal);
  if (finite) {
    if (real_gt(frobenius, state->sweep_frobenius))
      state->sweep_frobenius = frobenius;
    if (real_gt(diagonal, state->sweep_diagonal))
      state->sweep_diagonal = diagonal;
    if (real_gt(frobenius, state->cumulative_frobenius))
      state->cumulative_frobenius = frobenius;
    if (real_gt(diagonal, state->cumulative_diagonal))
      state->cumulative_diagonal = diagonal;
  } else {
    state->sweep_finite = 0;
    state->finite = 0;
  }
  ++state->green_rebuilds;
}

struct HostDerived {
  Matrix exp_k;
  Matrix exp_minus_k;
  std::array<double, 3> field_exp;
  std::array<double, 2> flip_r;
  std::array<double, 2> flip_weight;
};

HostDerived build_host_derived(const Parameters& params, double lambda) {
  const Matrix kinetic =
      square_lattice_kinetic(params.lx, params.ly, params.t, params.mu);
  Eigen::SelfAdjointEigenSolver<Matrix> eigensolver(kinetic);
  if (eigensolver.info() != Eigen::Success)
    throw std::runtime_error("kinetic diagonalization failed");
  const Vector values = eigensolver.eigenvalues();
  const Matrix vectors = eigensolver.eigenvectors();

  HostDerived derived;
  derived.exp_k = vectors *
                  (params.dtau * values.array()).exp().matrix().asDiagonal() *
                  vectors.transpose();
  derived.exp_minus_k =
      vectors * (-params.dtau * values.array()).exp().matrix().asDiagonal() *
      vectors.transpose();
  derived.field_exp = {std::exp(-2.0 * lambda), std::exp(0.0 * lambda),
                       std::exp(2.0 * lambda)};
  for (int index = 0; index < 2; ++index) {
    const double field = index == 0 ? 1.0 : -1.0;
    derived.flip_r[index] = std::exp(-2.0 * lambda * field);
    derived.flip_weight[index] = std::exp(2.0 * lambda * field);
  }
  return derived;
}

template <typename Real, std::size_t N>
std::vector<Real> native_values(const std::array<double, N>& input) {
  std::vector<Real> output(N);
  for (std::size_t index = 0; index < N; ++index)
    output[index] = real_from_fp64<Real>(input[index]);
  return output;
}

std::vector<double> host_values(const Matrix& matrix) {
  return std::vector<double>(matrix.data(), matrix.data() + matrix.size());
}

}  // namespace

template <typename Real>
struct GpuSolver<Real>::Impl {
  explicit Impl(const dqmc::detail::CheckpointState& state)
      : params_(state.params),
        nsites_(checked_nsites(state.params)),
        lambda_(hs_lambda(state.params.dtau, state.params.abs_u)),
        accepted_(state.accepted),
        attempted_(state.attempted),
        sweep_tag_(state.sweep_tag),
        rng_(state.rng),
        fields_(checked_field_count(state.params, nsites_)),
        bmat_(checked_b_count(state.params, nsites_)),
        uniforms_(fields_.size()),
        flip_r_(2),
        flip_r_fp64_(2),
        flip_weight_(2),
        field_exp_(3),
        device_state_(1),
        exp_k_(static_cast<std::size_t>(nsites_)),
        exp_minus_k_(static_cast<std::size_t>(nsites_)),
        green_(static_cast<std::size_t>(nsites_)),
        stabilized_green_(static_cast<std::size_t>(nsites_)),
        b_real_(static_cast<std::size_t>(nsites_)),
        propagation_left_(static_cast<std::size_t>(nsites_)),
        propagation_out_(static_cast<std::size_t>(nsites_)),
        rank_column_(static_cast<std::size_t>(nsites_)),
        rank_row_(static_cast<std::size_t>(nsites_)),
        ldr_(identity_ldr<Real>(static_cast<std::size_t>(nsites_))) {
    if (params_.dtau <= 0.0 || params_.green_rebuild_interval <= 0)
      throw std::invalid_argument("invalid GPU checkpoint parameters");
    if (state.fields.size() != fields_.size())
      throw std::invalid_argument("GPU checkpoint field count mismatch");
    for (const std::int8_t field : state.fields)
      if (field != -1 && field != 1)
        throw std::invalid_argument("GPU checkpoint field value out of range");
    if (state.bmat.size() != static_cast<std::size_t>(params_.slices))
      throw std::invalid_argument("GPU checkpoint B-matrix count mismatch");
    if (accepted_ > attempted_)
      throw std::invalid_argument("GPU checkpoint update counters are inconsistent");

    const std::size_t matrix_size =
        static_cast<std::size_t>(nsites_) * static_cast<std::size_t>(nsites_);
    std::vector<double> host_b(bmat_.size());
    for (int slice = 0; slice < params_.slices; ++slice) {
      const Matrix& matrix = state.bmat[static_cast<std::size_t>(slice)];
      if (matrix.rows() != nsites_ || matrix.cols() != nsites_)
        throw std::invalid_argument("GPU checkpoint B-matrix shape mismatch");
      std::memcpy(host_b.data() + static_cast<std::size_t>(slice) * matrix_size,
                  matrix.data(), matrix_size * sizeof(double));
    }
    fields_.upload(state.fields, "GpuSolver field upload");
    bmat_.upload(host_b, "GpuSolver B-matrix upload");
    host_uniforms_.resize(uniforms_.size());

    const HostDerived derived = build_host_derived(params_, lambda_);
    exp_k_.copy_from_host(host_values(derived.exp_k));
    exp_minus_k_.copy_from_host(host_values(derived.exp_minus_k));
    field_exp_.upload(native_values<Real>(derived.field_exp),
                      "GpuSolver field-factor upload");
    flip_r_.upload(native_values<Real>(derived.flip_r),
                   "GpuSolver flip-ratio upload");
    flip_r_fp64_.upload(std::vector<double>(derived.flip_r.begin(),
                                            derived.flip_r.end()),
                        "GpuSolver FP64 flip-ratio upload");
    flip_weight_.upload(native_values<Real>(derived.flip_weight),
                        "GpuSolver flip-weight upload");

    DeviceState<Real> initial{};
    initial.accepted = accepted_;
    initial.attempted = attempted_;
    initial.green_rebuilds = 0;
    initial.sweep_frobenius = real_from_fp64<Real>(0.0);
    initial.sweep_diagonal = real_from_fp64<Real>(0.0);
    initial.cumulative_frobenius = real_from_fp64<Real>(0.0);
    initial.cumulative_diagonal = real_from_fp64<Real>(0.0);
    initial.sweep_finite = 1;
    initial.finite = 1;
    device_state_.upload_value(initial, "GpuSolver state upload");

    green_at_slice(0, green_);
    boundary_valid_ = true;
  }

  void green_at_slice(int slice, DeviceMatrix<Real>& output) {
    if (slice < 0 || slice >= params_.slices)
      throw std::out_of_range("invalid GPU Green slice");
    const std::size_t n = static_cast<std::size_t>(nsites_);
    identity_ldr(n, ldr_);
    const auto prepend = [&](int index) {
      convert_b_kernel<<<linear_blocks(n * n), 128>>>(
          bmat_.data() + static_cast<std::size_t>(index) * n * n, b_real_.data(),
          n * n);
      finish_kernel("B-matrix Real conversion");
      prepend_ldr(ldr_, b_real_, ldr_);
    };
    for (int index = slice; index < params_.slices; ++index) prepend(index);
    for (int index = 0; index < slice; ++index) prepend(index);
    inverse_identity_plus(ldr_, output);
  }

  void propagate_to_next_slice(int slice) {
    const std::size_t n = static_cast<std::size_t>(nsites_);
    rescale_green_kernel<<<linear_blocks(n * n), 128>>>(
        green_.data(), fields_.data(), field_exp_.data(), n, slice);
    finish_kernel("current-field Green rescaling");
    matmul(exp_minus_k_, green_, propagation_left_);
    matmul(propagation_left_, exp_k_, propagation_out_);
    std::swap(green_, propagation_out_);
  }

  void rebuild_green(int slice) {
    green_at_slice(slice, stabilized_green_);
    const std::size_t n = static_cast<std::size_t>(nsites_);
    drift_kernel<<<1, 1>>>(green_.data(), stabilized_green_.data(),
                           device_state_.data(), n);
    finish_kernel("Green drift evaluation");
    std::swap(green_, stabilized_green_);
  }

  std::uint64_t rebuilds_per_sweep() const {
    std::uint64_t count = static_cast<std::uint64_t>(
        params_.slices / params_.green_rebuild_interval);
    if (params_.recompute_after_sweep &&
        params_.slices % params_.green_rebuild_interval != 0)
      ++count;
    return count;
  }

  SweepRecord sweep() {
    if (!boundary_valid_)
      throw std::logic_error("a failed GPU sweep is not resumable");
    if (!cumulative_drift_.finite)
      throw std::runtime_error("cannot continue after non-finite GPU drift");
    if (sweep_tag_ == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("GPU sweep tag overflow");

    const std::uint64_t trials = static_cast<std::uint64_t>(uniforms_.size());
    const std::uint64_t expected_rebuilds = rebuilds_per_sweep();
    if (trials > std::numeric_limits<std::uint64_t>::max() - attempted_ ||
        trials > std::numeric_limits<std::uint64_t>::max() - accepted_ ||
        expected_rebuilds >
            std::numeric_limits<std::uint64_t>::max() - green_rebuilds_)
      throw std::overflow_error("GPU solver counter overflow");

    const std::uint64_t old_accepted = accepted_;
    const std::uint64_t old_attempted = attempted_;
    const std::uint64_t old_rebuilds = green_rebuilds_;
    boundary_valid_ = false;
    current_sweep_ = sweep_tag_ + 1;
    active_slice_ = -1;
    phase_ = "host RNG batching";

    try {
      for (double& uniform : host_uniforms_) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        uniform = distribution(rng_);
      }
      uniforms_.upload(host_uniforms_, "GpuSolver sweep RNG upload");
      begin_sweep_kernel<<<1, 1>>>(device_state_.data());

      for (int slice = 0; slice < params_.slices; ++slice) {
        active_slice_ = slice;
        phase_ = "site updates";
        for (int site = 0; site < nsites_; ++site) {
          attempt_flip_kernel<<<1, 128>>>(
              fields_.data(), bmat_.data(), green_.data(), rank_column_.data(),
              rank_row_.data(), uniforms_.data(), flip_r_.data(),
              flip_r_fp64_.data(), flip_weight_.data(), device_state_.data(),
              static_cast<std::size_t>(nsites_), slice, site);
        }
        finish_kernel("attempt_flip");

        phase_ = "Green propagation";
        propagate_to_next_slice(slice);
        if ((slice + 1) % params_.green_rebuild_interval == 0) {
          active_slice_ = (slice + 1) % params_.slices;
          phase_ = "cyclic LDR rebuild";
          rebuild_green(active_slice_);
        }
      }
      if (params_.recompute_after_sweep &&
          params_.slices % params_.green_rebuild_interval != 0) {
        active_slice_ = 0;
        phase_ = "sweep-boundary cyclic LDR rebuild";
        rebuild_green(0);
      }

      active_slice_ = -1;
      phase_ = "sweep telemetry";
      const DeviceState<Real> device =
          device_state_.download_value("GpuSolver sweep telemetry download");
      if (device.attempted != old_attempted + trials)
        throw std::runtime_error("attempted-counter gate failed");
      if (device.accepted < old_accepted ||
          device.accepted - old_accepted > trials ||
          device.accepted > device.attempted)
        throw std::runtime_error("accepted-counter gate failed");
      if (device.green_rebuilds != old_rebuilds + expected_rebuilds)
        throw std::runtime_error("Green-rebuild counter gate failed");

      accepted_ = device.accepted;
      attempted_ = device.attempted;
      green_rebuilds_ = device.green_rebuilds;
      ++sweep_tag_;

      SweepRecord record;
      record.sweep_tag = sweep_tag_;
      record.accepted = accepted_;
      record.attempted = attempted_;
      record.green_rebuilds = green_rebuilds_;
      record.raw_drift.frobenius_per_site = to_fp64(device.sweep_frobenius);
      record.raw_drift.diagonal = to_fp64(device.sweep_diagonal);
      record.raw_drift.finite = device.sweep_finite != 0;
      record.cumulative_drift.frobenius_per_site =
          to_fp64(device.cumulative_frobenius);
      record.cumulative_drift.diagonal = to_fp64(device.cumulative_diagonal);
      record.cumulative_drift.finite = device.finite != 0;
      cumulative_drift_ = record.cumulative_drift;
      boundary_valid_ = true;
      return record;
    } catch (const std::exception& error) {
      boundary_valid_ = false;
      std::ostringstream message;
      message << "sweep " << current_sweep_;
      if (active_slice_ >= 0) message << " slice " << active_slice_;
      message << " during " << phase_ << ": " << error.what();
      throw std::runtime_error(message.str());
    } catch (...) {
      boundary_valid_ = false;
      throw;
    }
  }

  void set_green_rebuild_interval(int interval) {
    if (interval <= 0) throw std::invalid_argument("invalid Green rebuild interval");
    if (!boundary_valid_)
      throw std::logic_error("cannot change cadence during a failed GPU sweep");
    params_.green_rebuild_interval = interval;
  }

  void save_checkpoint(const std::string& path) const {
    if (!boundary_valid_)
      throw std::runtime_error("refusing to checkpoint a partial GPU sweep");
    if (params_.slices % params_.green_rebuild_interval != 0 &&
        !params_.recompute_after_sweep)
      throw std::runtime_error("checkpointing requires a boundary Green rebuild");

    dqmc::detail::CheckpointState state;
    state.params = params_;
    state.accepted = accepted_;
    state.attempted = attempted_;
    state.sweep_tag = sweep_tag_;
    state.rng = rng_;
    state.fields = fields_.download("GpuSolver checkpoint field download");
    const std::vector<double> host_b =
        bmat_.download("GpuSolver checkpoint B-matrix download");
    const std::size_t matrix_size =
        static_cast<std::size_t>(nsites_) * static_cast<std::size_t>(nsites_);
    state.bmat.reserve(static_cast<std::size_t>(params_.slices));
    for (int slice = 0; slice < params_.slices; ++slice) {
      Matrix matrix(nsites_, nsites_);
      std::memcpy(matrix.data(),
                  host_b.data() + static_cast<std::size_t>(slice) * matrix_size,
                  matrix_size * sizeof(double));
      state.bmat.push_back(std::move(matrix));
    }
    dqmc::detail::write_checkpoint(path, state);
  }

  Parameters params_;
  int nsites_;
  double lambda_;
  std::uint64_t accepted_ = 0;
  std::uint64_t attempted_ = 0;
  std::uint64_t sweep_tag_ = 0;
  std::uint64_t green_rebuilds_ = 0;
  std::mt19937_64 rng_;
  DriftMetrics cumulative_drift_;
  bool boundary_valid_ = false;
  std::uint64_t current_sweep_ = 0;
  int active_slice_ = -1;
  const char* phase_ = "construction";

  DeviceAllocation<std::int8_t> fields_;
  DeviceAllocation<double> bmat_;
  DeviceAllocation<double> uniforms_;
  DeviceAllocation<Real> flip_r_;
  DeviceAllocation<double> flip_r_fp64_;
  DeviceAllocation<Real> flip_weight_;
  DeviceAllocation<Real> field_exp_;
  DeviceAllocation<DeviceState<Real>> device_state_;

  DeviceMatrix<Real> exp_k_;
  DeviceMatrix<Real> exp_minus_k_;
  DeviceMatrix<Real> green_;
  DeviceMatrix<Real> stabilized_green_;
  DeviceMatrix<Real> b_real_;
  DeviceMatrix<Real> propagation_left_;
  DeviceMatrix<Real> propagation_out_;
  DeviceVector<Real> rank_column_;
  DeviceVector<Real> rank_row_;
  Ldr<Real> ldr_;
  std::vector<double> host_uniforms_;
};

template <typename Real>
GpuSolver<Real>::GpuSolver(const dqmc::detail::CheckpointState& state)
    : impl_(std::make_unique<Impl>(state)) {}

template <typename Real>
GpuSolver<Real>::~GpuSolver() = default;

template <typename Real>
GpuSolver<Real>::GpuSolver(GpuSolver&&) noexcept = default;

template <typename Real>
GpuSolver<Real>& GpuSolver<Real>::operator=(GpuSolver&&) noexcept = default;

template <typename Real>
GpuSolver<Real> GpuSolver<Real>::load_checkpoint(const std::string& path) {
  return GpuSolver(dqmc::detail::read_checkpoint(path));
}

template <typename Real>
void GpuSolver<Real>::save_checkpoint(const std::string& path) const {
  impl_->save_checkpoint(path);
}

template <typename Real>
SweepRecord GpuSolver<Real>::sweep() {
  return impl_->sweep();
}

template <typename Real>
void GpuSolver<Real>::set_green_rebuild_interval(int interval) {
  impl_->set_green_rebuild_interval(interval);
}

template <typename Real>
const Parameters& GpuSolver<Real>::params() const {
  return impl_->params_;
}

template <typename Real>
std::uint64_t GpuSolver<Real>::accepted() const {
  return impl_->accepted_;
}

template <typename Real>
std::uint64_t GpuSolver<Real>::attempted() const {
  return impl_->attempted_;
}

template <typename Real>
std::uint64_t GpuSolver<Real>::sweep_tag() const {
  return impl_->sweep_tag_;
}

template <typename Real>
std::uint64_t GpuSolver<Real>::green_rebuilds() const {
  return impl_->green_rebuilds_;
}

template <typename Real>
double GpuSolver<Real>::max_green_frobenius_drift_per_site() const {
  return impl_->cumulative_drift_.frobenius_per_site;
}

template <typename Real>
double GpuSolver<Real>::max_green_diagonal_drift() const {
  return impl_->cumulative_drift_.diagonal;
}

template <typename Real>
bool GpuSolver<Real>::green_drift_finite() const {
  return impl_->cumulative_drift_.finite;
}

template <typename Real>
bool GpuSolver<Real>::at_sweep_boundary() const {
  return impl_->boundary_valid_;
}

template class GpuSolver<double>;
template class GpuSolver<DoubleDouble>;

}  // namespace dqmc::gpu
