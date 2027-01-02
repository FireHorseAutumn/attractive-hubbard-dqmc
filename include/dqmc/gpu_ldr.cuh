#pragma once

#include "dqmc/gpu_matrix.cuh"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace dqmc::gpu {

enum class LuCallSite {
  IdentityRight,
  IdentityMiddle,
  PairRight,
  PairMiddle,
  Standalone,
};

const char* to_string(LuCallSite call_site) noexcept;

enum class NumericalOperation {
  HouseholderQr,
  CompletePivotLu,
  TriangularSolve,
  LuSolve,
  LdrProduct,
};

enum class NumericalFailure {
  ZeroPivot,
  NonFinitePivot,
  ZeroDiagonal,
  NonFiniteDiagonal,
  NonFiniteValue,
};

const char* to_string(NumericalOperation operation) noexcept;
const char* to_string(NumericalFailure failure) noexcept;

class NumericalError : public std::runtime_error {
 public:
  NumericalError(std::string call_site, NumericalOperation operation,
                 NumericalFailure failure, std::size_t step, std::size_t row,
                 std::size_t column);

  const std::string& call_site() const noexcept { return call_site_; }
  NumericalOperation operation() const noexcept { return operation_; }
  NumericalFailure failure() const noexcept { return failure_; }
  std::size_t step() const noexcept { return step_; }
  std::size_t row() const noexcept { return row_; }
  std::size_t column() const noexcept { return column_; }

 private:
  std::string call_site_;
  NumericalOperation operation_;
  NumericalFailure failure_;
  std::size_t step_;
  std::size_t row_;
  std::size_t column_;
};

template <typename Real>
struct Ldr {
  static_assert(std::is_same_v<Real, double> ||
                std::is_same_v<Real, DoubleDouble>);

  DeviceMatrix<Real> left;
  DeviceVector<Real> diagonal;
  DeviceMatrix<Real> right;

  Ldr(DeviceMatrix<Real>&& left_, DeviceVector<Real>&& diagonal_,
      DeviceMatrix<Real>&& right_)
      : left(std::move(left_)),
        diagonal(std::move(diagonal_)),
        right(std::move(right_)) {}

  Ldr(const Ldr&) = delete;
  Ldr& operator=(const Ldr&) = delete;
  Ldr(Ldr&&) noexcept = default;
  Ldr& operator=(Ldr&&) = default;

  std::size_t size() const noexcept { return diagonal.size(); }
};

template <typename Real>
struct QrFactorization {
  static_assert(std::is_same_v<Real, double> ||
                std::is_same_v<Real, DoubleDouble>);

  DeviceMatrix<Real> packed;
  DeviceMatrix<Real> q;
  DeviceMatrix<Real> r;
  DeviceVector<Real> tau;
  std::vector<int> row_transpositions;
  std::vector<int> column_transpositions;
  // Forward transposition product: a column gather gives A*P_c. Its inverse
  // gather gives the final LDR factor scaled(R0)*P_c^-1.
  std::vector<int> column_permutation;
  std::vector<Pivot<Real>> pivot_sequence;
  std::size_t nonzero_pivots;

  QrFactorization(DeviceMatrix<Real>&& packed_, DeviceMatrix<Real>&& q_,
                  DeviceMatrix<Real>&& r_, DeviceVector<Real>&& tau_,
                  std::vector<int> row_transpositions_,
                  std::vector<int> column_transpositions_,
                  std::vector<int> column_permutation_,
                  std::vector<Pivot<Real>> pivot_sequence_,
                  std::size_t nonzero_pivots_)
      : packed(std::move(packed_)),
        q(std::move(q_)),
        r(std::move(r_)),
        tau(std::move(tau_)),
        row_transpositions(std::move(row_transpositions_)),
        column_transpositions(std::move(column_transpositions_)),
        column_permutation(std::move(column_permutation_)),
        pivot_sequence(std::move(pivot_sequence_)),
        nonzero_pivots(nonzero_pivots_) {}

  QrFactorization(const QrFactorization&) = delete;
  QrFactorization& operator=(const QrFactorization&) = delete;
  QrFactorization(QrFactorization&&) noexcept = default;
  QrFactorization& operator=(QrFactorization&&) = default;

  std::size_t size() const noexcept { return tau.size(); }
};

template <typename Real>
struct LuFactorization {
  static_assert(std::is_same_v<Real, double> ||
                std::is_same_v<Real, DoubleDouble>);

  DeviceMatrix<Real> packed;
  std::vector<int> row_transpositions;
  std::vector<int> column_transpositions;
  // p_indices is the forward row-swap gather for P*B. q_indices is the
  // forward column-swap scatter for Q*Z.
  std::vector<int> p_indices;
  std::vector<int> q_indices;
  std::vector<Pivot<Real>> pivot_sequence;
  LuCallSite site;

  LuFactorization(DeviceMatrix<Real>&& packed_,
                  std::vector<int> row_transpositions_,
                  std::vector<int> column_transpositions_,
                  std::vector<int> p_indices_, std::vector<int> q_indices_,
                  std::vector<Pivot<Real>> pivot_sequence_, LuCallSite site_)
      : packed(std::move(packed_)),
        row_transpositions(std::move(row_transpositions_)),
        column_transpositions(std::move(column_transpositions_)),
        p_indices(std::move(p_indices_)),
        q_indices(std::move(q_indices_)),
        pivot_sequence(std::move(pivot_sequence_)),
        site(site_) {}

  LuFactorization(const LuFactorization&) = delete;
  LuFactorization& operator=(const LuFactorization&) = delete;
  LuFactorization(LuFactorization&&) noexcept = default;
  LuFactorization& operator=(LuFactorization&&) = default;

  std::size_t size() const noexcept { return packed.rows(); }
};

template <typename Real>
Ldr<Real> identity_ldr(std::size_t n);
template <typename Real>
void identity_ldr(std::size_t n, Ldr<Real>& output);

// Reflectors use Eigen's beta sign convention. A tail squared norm no greater
// than 2^-1022 is degenerate: tau=0, beta=c0, and the essential tail is zero.
// Full pivoting uses n*epsilon, with epsilon=2^-105 for DoubleDouble.
template <typename Real>
QrFactorization<Real> householder_qr(const DeviceMatrix<Real>& matrix);
template <typename Real>
void householder_qr(const DeviceMatrix<Real>& matrix,
                    QrFactorization<Real>& output);
template <typename Real>
QrFactorization<Real> full_pivot_householder_qr(
    const DeviceMatrix<Real>& matrix);
template <typename Real>
void full_pivot_householder_qr(const DeviceMatrix<Real>& matrix,
                               QrFactorization<Real>& output);

template <typename Real>
Ldr<Real> make_ldr(const DeviceMatrix<Real>& matrix);
template <typename Real>
void make_ldr(const DeviceMatrix<Real>& matrix, Ldr<Real>& output);
template <typename Real>
Ldr<Real> prepend_ldr(const Ldr<Real>& previous,
                      const DeviceMatrix<Real>& b);
template <typename Real>
void prepend_ldr(const Ldr<Real>& previous, const DeviceMatrix<Real>& b,
                 Ldr<Real>& output);

template <typename Real>
LuFactorization<Real> complete_pivot_lu(const DeviceMatrix<Real>& matrix,
                                        LuCallSite call_site);
template <typename Real>
void complete_pivot_lu(const DeviceMatrix<Real>& matrix, LuCallSite call_site,
                       LuFactorization<Real>& output);

enum class TriangularKind {
  UnitLower,
  Upper,
};

template <typename Real>
void triangular_solve(const DeviceMatrix<Real>& triangular,
                      const DeviceMatrix<Real>& rhs, TriangularKind kind,
                      DeviceMatrix<Real>& output);
template <typename Real>
void solve_complete_pivot_lu(const LuFactorization<Real>& lu,
                             const DeviceMatrix<Real>& rhs,
                             DeviceMatrix<Real>& output);
// LU accepts every finite nonzero pivot. Numerical failures are reported by
// NumericalError before an output parameter or input LDR is modified.
template <typename Real>
DeviceMatrix<Real> pivoted_inverse(const DeviceMatrix<Real>& matrix,
                                   LuCallSite call_site);
template <typename Real>
void pivoted_inverse(const DeviceMatrix<Real>& matrix, LuCallSite call_site,
                     DeviceMatrix<Real>& output);

template <typename Real>
DeviceMatrix<Real> inverse_identity_plus(const Ldr<Real>& a);
template <typename Real>
void inverse_identity_plus(const Ldr<Real>& a, DeviceMatrix<Real>& output);
template <typename Real>
DeviceMatrix<Real> inverse_inverse_plus(const Ldr<Real>& u, const Ldr<Real>& v);
template <typename Real>
void inverse_inverse_plus(const Ldr<Real>& u, const Ldr<Real>& v,
                          DeviceMatrix<Real>& output);

}  // namespace dqmc::gpu
