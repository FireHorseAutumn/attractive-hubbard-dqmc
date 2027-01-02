#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <random>
#include <vector>

namespace dqmc {

using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using WideMatrix = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
using WideVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;

struct ReferenceResult {
  double density = 0.0;
  double energy = 0.0;
  double double_occupancy = 0.0;
  double pair_structure = 0.0;
  Matrix green;
};

struct CalibrationResult {
  double mu = 0.0;
  double density = 0.0;
  int iterations = 0;
};

struct CurrentResult {
  double response = 0.0;
  double minus_kinetic_x = 0.0;
};

struct Parameters {
  int lx = 2;
  int ly = 1;
  int slices = 20;
  double t = 1.0;
  double abs_u = 2.0;
  double mu = 0.0;
  double dtau = 0.1;
  std::uint64_t seed = 12345;
  int green_rebuild_interval = 1;
  bool recompute_after_sweep = true;
};

Matrix square_lattice_kinetic(int lx, int ly, double t, double mu);
double hs_lambda(double dtau, double abs_u);
ReferenceResult free_fermion_reference(const Matrix& kinetic, double beta);
ReferenceResult exact_tiny_reference(const Matrix& kinetic, double abs_u,
                                     double beta);
CalibrationResult calibrate_mu(Parameters params, double target_density,
                               int warmup, int measure, double tolerance,
                               int max_iterations);

class Solver {
public:
  explicit Solver(Parameters params);

  void initialize();
  void sweep();
  double flip_for_test(int site);
  double density() const;
  double energy() const;
  double double_occupancy() const;
  double pair_structure() const;
  ReferenceResult measure() const;
  double minus_kinetic_x() const;
  CurrentResult current_response(int qx, int qy) const;

  // Checkpoints are valid at sweep boundaries. Saving requires a boundary
  // rebuild so the Green function is a pure function of the stored state. The
  // format is native-endian and versioned; a trailing checksum covers the
  // whole payload. Version-1 checkpoints remain readable.
  static constexpr std::uint32_t checkpoint_version = 2;
  void save_checkpoint(const std::string& path, std::uint64_t sweep_tag) const;
  static Solver load_checkpoint(const std::string& path);
  std::uint64_t sweep_tag() const { return sweep_tag_; }

  Matrix green_at_slice(int slice) const;
  double determinant_at_slice_zero() const;
  void set_fields_for_test(const std::vector<std::int8_t>& fields);
  double field_weight_for_test() const;
  Matrix green() const { return green_.cast<double>(); }
  const Matrix& kinetic() const { return kinetic_; }
  double lambda() const { return lambda_; }
  std::uint64_t accepted() const { return accepted_; }
  std::uint64_t attempted() const { return attempted_; }
  std::uint64_t green_rebuilds() const { return green_rebuilds_; }
  double max_green_frobenius_drift() const { return max_green_frobenius_drift_; }
  double max_green_diagonal_drift() const { return max_green_diagonal_drift_; }
  bool green_drift_finite() const { return green_drift_finite_; }
  const Parameters& params() const { return params_; }
  void set_green_rebuild_interval(int interval);

private:
  struct UninitializedTag {};
  Solver(Parameters params, UninitializedTag);
  void build_derived();

  Parameters params_;
  int nsites_;
  double lambda_;
  // Ising fields are ±1, so every field-factor exponent is -2λ, 0, or +2λ;
  // cache the three values once (same std::exp calls, same arguments as the
  // per-element form — bitwise identical).
  double exp_m2lambda_ = 0.0;
  double exp_0lambda_ = 1.0;
  double exp_p2lambda_ = 0.0;
  Matrix kinetic_;
  Matrix exp_k_;
  Matrix exp_minus_k_;
  WideMatrix wide_exp_k_;
  WideMatrix wide_exp_minus_k_;
  WideMatrix green_;
  WideMatrix scaled_scratch_;  // reusable per-slice rescale target
  WideVector rk_col_;          // reusable rank-1 update scratch
  WideVector rk_row_;
  std::vector<Matrix> bmat_;
  std::vector<std::int8_t> fields_;
  std::mt19937_64 rng_;
  std::uint64_t accepted_ = 0;
  std::uint64_t attempted_ = 0;
  std::uint64_t sweep_tag_ = 0;
  std::uint64_t green_rebuilds_ = 0;
  long double max_green_frobenius_drift_ = 0.0;
  long double max_green_diagonal_drift_ = 0.0;
  bool green_drift_finite_ = true;

  void rebuild_bmatrices();
  void rebuild_green(int slice);
  WideMatrix green_at_slice_wide(int slice) const;
  void propagate_to_next_slice(int slice);
  double attempt_flip(int site, int slice);
};

}  // namespace dqmc
