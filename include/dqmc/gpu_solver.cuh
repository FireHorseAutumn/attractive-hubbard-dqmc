#pragma once

#include "dqmc/dqmc.hpp"
#include "dqmc/gpu_real.cuh"

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>

namespace dqmc {
namespace detail {
struct CheckpointState;
}  // namespace detail

namespace gpu {

struct DriftMetrics {
  double frobenius_per_site = 0.0;
  double diagonal = 0.0;
  bool finite = true;
};

struct SweepRecord {
  std::uint64_t sweep_tag = 0;
  std::uint64_t accepted = 0;
  std::uint64_t attempted = 0;
  std::uint64_t green_rebuilds = 0;
  DriftMetrics raw_drift;
  DriftMetrics cumulative_drift;
};

template <typename Real>
class GpuSolver {
  static_assert(std::is_same_v<Real, double> ||
                std::is_same_v<Real, DoubleDouble>);

 public:
  explicit GpuSolver(const dqmc::detail::CheckpointState& state);
  ~GpuSolver();

  GpuSolver(const GpuSolver&) = delete;
  GpuSolver& operator=(const GpuSolver&) = delete;
  GpuSolver(GpuSolver&&) noexcept;
  GpuSolver& operator=(GpuSolver&&) noexcept;

  static GpuSolver load_checkpoint(const std::string& path);
  void save_checkpoint(const std::string& path) const;

  SweepRecord sweep();
  void set_green_rebuild_interval(int interval);

  const Parameters& params() const;
  std::uint64_t accepted() const;
  std::uint64_t attempted() const;
  std::uint64_t sweep_tag() const;
  std::uint64_t green_rebuilds() const;
  double max_green_frobenius_drift_per_site() const;
  double max_green_diagonal_drift() const;
  bool green_drift_finite() const;
  bool at_sweep_boundary() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

extern template class GpuSolver<double>;
extern template class GpuSolver<DoubleDouble>;

}  // namespace gpu
}  // namespace dqmc
