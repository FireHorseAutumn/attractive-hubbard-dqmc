#include "dqmc/gpu_ldr.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using dqmc::gpu::DeviceMatrix;
using dqmc::gpu::DeviceVector;
using dqmc::gpu::DoubleDouble;
using dqmc::gpu::Ldr;
using dqmc::gpu::LuCallSite;
using dqmc::gpu::LuFactorization;
using dqmc::gpu::NumericalError;
using dqmc::gpu::NumericalFailure;
using dqmc::gpu::NumericalOperation;
using dqmc::gpu::Pivot;
using dqmc::gpu::QrFactorization;
using dqmc::gpu::TriangularKind;

using HostMatrix = std::vector<double>;
using WideMatrix = std::vector<long double>;
using Quad = __float128;
using QuadMatrix = std::vector<Quad>;

int failures = 0;

void check(bool condition, const std::string& name) {
  if (!condition) {
    ++failures;
    std::cerr << "FAIL: " << name << '\n';
  }
}

std::uint64_t bits(double value) {
  std::uint64_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

double from_bits(std::uint64_t value) {
  double result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

bool same_bits(double a, double b) { return bits(a) == bits(b); }

bool same_bits(const DoubleDouble& a, const DoubleDouble& b) {
  return same_bits(a.hi, b.hi) && same_bits(a.lo, b.lo);
}

long double wide_value(double value) { return value; }

long double wide_value(const DoubleDouble& value) {
  return static_cast<long double>(value.hi) + value.lo;
}

std::string precise(long double value) {
  std::ostringstream output;
  output << std::scientific
         << std::setprecision(std::numeric_limits<long double>::max_digits10)
         << value;
  return output.str();
}

template <typename Real>
void check_real_bits(const Real& actual, const Real& expected,
                     const std::string& name) {
  check(same_bits(actual, expected), name);
}

template <typename Real>
std::vector<Real> native_values(const HostMatrix& host) {
  std::vector<Real> result(host.size());
  for (std::size_t index = 0; index < host.size(); ++index)
    result[index] = dqmc::gpu::real_from_fp64<Real>(host[index]);
  return result;
}

template <typename Real>
bool same_bytes(const std::vector<Real>& a, const std::vector<Real>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(Real)) == 0;
}

template <typename Real>
void check_same_bytes(const std::vector<Real>& a, const std::vector<Real>& b,
                      const std::string& name) {
  check(same_bytes(a, b), name);
}

HostMatrix matrix_from_rows(const std::vector<std::vector<double>>& rows) {
  const std::size_t n = rows.size();
  HostMatrix result(n * n, 0.0);
  for (std::size_t row = 0; row < n; ++row) {
    check(rows[row].size() == n, "test matrix row length");
    for (std::size_t column = 0; column < n && column < rows[row].size();
         ++column)
      result[row + n * column] = rows[row][column];
  }
  return result;
}

HostMatrix identity_matrix(std::size_t n) {
  HostMatrix result(n * n, 0.0);
  for (std::size_t index = 0; index < n; ++index)
    result[index + n * index] = 1.0;
  return result;
}

HostMatrix diagonal_matrix(const std::vector<double>& diagonal) {
  HostMatrix result(diagonal.size() * diagonal.size(), 0.0);
  for (std::size_t index = 0; index < diagonal.size(); ++index)
    result[index + diagonal.size() * index] = diagonal[index];
  return result;
}

WideMatrix wide_identity(std::size_t n) {
  WideMatrix result(n * n, 0.0L);
  for (std::size_t index = 0; index < n; ++index)
    result[index + n * index] = 1.0L;
  return result;
}

WideMatrix wide_matrix(const HostMatrix& input) {
  return WideMatrix(input.begin(), input.end());
}

WideMatrix wide_add(const WideMatrix& a, const WideMatrix& b) {
  WideMatrix result(a.size());
  for (std::size_t index = 0; index < a.size(); ++index)
    result[index] = a[index] + b[index];
  return result;
}

WideMatrix wide_multiply(const WideMatrix& a, const WideMatrix& b,
                         std::size_t n) {
  WideMatrix result(n * n, 0.0L);
  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t row = 0; row < n; ++row) {
      long double sum = 0.0L;
      for (std::size_t k = 0; k < n; ++k)
        sum += a[row + n * k] * b[k + n * column];
      result[row + n * column] = sum;
    }
  }
  return result;
}

Quad quad_value(double value) { return value; }

Quad quad_value(const DoubleDouble& value) {
  return static_cast<Quad>(value.hi) + value.lo;
}

template <typename Real>
QuadMatrix quad_matrix(const std::vector<Real>& input) {
  QuadMatrix result;
  result.reserve(input.size());
  for (const Real& value : input) result.push_back(quad_value(value));
  return result;
}

QuadMatrix quad_multiply(const QuadMatrix& a, const QuadMatrix& b,
                         std::size_t n) {
  QuadMatrix result(n * n, 0);
  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t row = 0; row < n; ++row) {
      Quad sum = 0;
      for (std::size_t k = 0; k < n; ++k)
        sum += a[row + n * k] * b[k + n * column];
      result[row + n * column] = sum;
    }
  }
  return result;
}

WideMatrix wide_inverse(const WideMatrix& input, std::size_t n) {
  WideMatrix lu = input;
  std::vector<std::size_t> row_transpositions(n);
  std::vector<std::size_t> column_transpositions(n);
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t pivot_row = k;
    std::size_t pivot_column = k;
    long double maximum = -1.0L;
    for (std::size_t column = k; column < n; ++column) {
      for (std::size_t row = k; row < n; ++row) {
        const long double magnitude = std::abs(lu[row + n * column]);
        if (magnitude > maximum) {
          maximum = magnitude;
          pivot_row = row;
          pivot_column = column;
        }
      }
    }
    if (!(maximum > 0.0L) || !std::isfinite(maximum))
      throw std::runtime_error("host inverse oracle requires a finite full-rank matrix");
    row_transpositions[k] = pivot_row;
    column_transpositions[k] = pivot_column;
    if (pivot_row != k) {
      for (std::size_t column = 0; column < n; ++column)
        std::swap(lu[k + n * column], lu[pivot_row + n * column]);
    }
    if (pivot_column != k) {
      for (std::size_t row = 0; row < n; ++row)
        std::swap(lu[row + n * k], lu[row + n * pivot_column]);
    }
    for (std::size_t row = k + 1; row < n; ++row)
      lu[row + n * k] /= lu[k + n * k];
    for (std::size_t column = k + 1; column < n; ++column)
      for (std::size_t row = k + 1; row < n; ++row)
        lu[row + n * column] -= lu[row + n * k] * lu[k + n * column];
  }

  std::vector<std::size_t> p(n);
  std::vector<std::size_t> q(n);
  for (std::size_t index = 0; index < n; ++index) {
    p[index] = index;
    q[index] = index;
  }
  for (std::size_t k = 0; k < n; ++k)
    std::swap(p[k], p[row_transpositions[k]]);
  for (std::size_t k = 0; k < n; ++k)
    std::swap(q[k], q[column_transpositions[k]]);

  WideMatrix result(n * n, 0.0L);
  WideMatrix work(n * n, 0.0L);
  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t row = 0; row < n; ++row)
      work[row + n * column] = p[row] == column ? 1.0L : 0.0L;
    for (std::size_t row = 0; row < n; ++row) {
      long double value = work[row + n * column];
      for (std::size_t k = 0; k < row; ++k)
        value -= lu[row + n * k] * work[k + n * column];
      work[row + n * column] = value;
    }
    for (std::size_t remaining = n; remaining > 0; --remaining) {
      const std::size_t row = remaining - 1;
      long double value = work[row + n * column];
      for (std::size_t k = row + 1; k < n; ++k)
        value -= lu[row + n * k] * work[k + n * column];
      work[row + n * column] = value / lu[row + n * row];
    }
    for (std::size_t row = 0; row < n; ++row)
      result[q[row] + n * column] = work[row + n * column];
  }
  return result;
}

WideMatrix wide_triangular_solve(const WideMatrix& triangular,
                                 const WideMatrix& rhs, std::size_t n,
                                 bool unit_lower) {
  WideMatrix result(n * n, 0.0L);
  for (std::size_t column = 0; column < n; ++column) {
    if (unit_lower) {
      for (std::size_t row = 0; row < n; ++row) {
        long double value = rhs[row + n * column];
        for (std::size_t k = 0; k < row; ++k)
          value -= triangular[row + n * k] * result[k + n * column];
        result[row + n * column] = value;
      }
    } else {
      for (std::size_t remaining = n; remaining > 0; --remaining) {
        const std::size_t row = remaining - 1;
        long double value = rhs[row + n * column];
        for (std::size_t k = row + 1; k < n; ++k)
          value -= triangular[row + n * k] * result[k + n * column];
        result[row + n * column] = value / triangular[row + n * row];
      }
    }
  }
  return result;
}

HostMatrix fp64_multiply(const HostMatrix& a, const HostMatrix& b,
                         std::size_t n) {
  HostMatrix result(n * n, 0.0);
  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t row = 0; row < n; ++row) {
      double sum = 0.0;
      for (std::size_t k = 0; k < n; ++k) sum += a[row + n * k] * b[k + n * column];
      result[row + n * column] = sum;
    }
  }
  return result;
}

template <typename Real>
long double roundoff() {
  if constexpr (std::is_same_v<Real, double>) {
    return std::ldexp(1.0L, -52);
  } else {
    return std::ldexp(1.0L, -104);
  }
}

template <typename Real>
long double operation_tolerance(std::size_t n, std::size_t operations,
                                long double scale = 1.0L) {
  return 512.0L * static_cast<long double>(n) *
         static_cast<long double>(operations) * roundoff<Real>() *
         std::max(1.0L, scale);
}

template <typename Real>
void check_matrix_close(const std::vector<Real>& actual,
                        const WideMatrix& expected, long double tolerance,
                        const std::string& name) {
  check(actual.size() == expected.size(), name + ": element count");
  long double squared = 0.0L;
  const std::size_t count = std::min(actual.size(), expected.size());
  for (std::size_t index = 0; index < count; ++index) {
    const long double difference = wide_value(actual[index]) - expected[index];
    squared += difference * difference;
  }
  const long double residual = std::sqrt(squared);
  check(std::isfinite(residual) && residual <= tolerance,
        name + ": residual=" + precise(residual) +
            " tolerance=" + precise(tolerance));
}

template <typename Real>
void check_matrix_quad(const std::vector<Real>& actual,
                       const QuadMatrix& expected, long double tolerance,
                       const std::string& name) {
  check(actual.size() == expected.size(), name + ": element count");
  Quad squared = 0;
  const std::size_t count = std::min(actual.size(), expected.size());
  for (std::size_t index = 0; index < count; ++index) {
    const Quad difference = quad_value(actual[index]) - expected[index];
    squared += difference * difference;
  }
  const Quad quad_tolerance = tolerance;
  const long double residual = std::sqrt(static_cast<long double>(squared));
  check(squared <= quad_tolerance * quad_tolerance,
        name + ": residual=" + precise(residual) +
            " tolerance=" + precise(tolerance));
}

template <typename Real>
void check_native_matrices_close(const DeviceMatrix<Real>& actual,
                                 const DeviceMatrix<Real>& expected,
                                 long double tolerance,
                                 const std::string& name) {
  const std::vector<Real> a = actual.to_host();
  const std::vector<Real> b = expected.to_host();
  check(a.size() == b.size(), name + ": element count");
  long double squared = 0.0L;
  for (std::size_t index = 0; index < std::min(a.size(), b.size()); ++index) {
    const long double difference = wide_value(a[index]) - wide_value(b[index]);
    squared += difference * difference;
  }
  const long double residual = std::sqrt(squared);
  check(std::isfinite(residual) && residual <= tolerance,
        name + ": residual=" + precise(residual) +
            " tolerance=" + precise(tolerance));
}

template <typename Real>
std::vector<Real> sentinel_values(std::size_t count) {
  std::vector<Real> values(count);
  for (std::size_t index = 0; index < count; ++index) {
    if constexpr (std::is_same_v<Real, double>) {
      values[index] = 7000.0 + static_cast<double>(index);
    } else {
      values[index] = {7000.0 + static_cast<double>(index),
                       index % 2 == 0 ? 0.125 : -0.125};
    }
  }
  return values;
}

template <typename Real>
void poison(DeviceMatrix<Real>& matrix) {
  matrix.copy_from_host_native(sentinel_values<Real>(matrix.size()));
}

template <typename Real>
void poison(DeviceVector<Real>& vector) {
  vector.copy_from_host_native(sentinel_values<Real>(vector.size()));
}

template <typename Real>
Ldr<Real> sentinel_ldr(std::size_t n) {
  Ldr<Real> result = dqmc::gpu::identity_ldr<Real>(n);
  poison(result.left);
  poison(result.diagonal);
  poison(result.right);
  return result;
}

template <typename Real>
void poison(Ldr<Real>& ldr) {
  poison(ldr.left);
  poison(ldr.diagonal);
  poison(ldr.right);
}

template <typename Real>
struct LdrSnapshot {
  std::vector<Real> left;
  std::vector<Real> diagonal;
  std::vector<Real> right;
};

template <typename Real>
LdrSnapshot<Real> snapshot(const Ldr<Real>& ldr) {
  return {ldr.left.to_host(), ldr.diagonal.to_host(), ldr.right.to_host()};
}

template <typename Real>
void check_same(const LdrSnapshot<Real>& a, const LdrSnapshot<Real>& b,
                const std::string& name) {
  check_same_bytes(a.left, b.left, name + ": left native bytes");
  check_same_bytes(a.diagonal, b.diagonal, name + ": diagonal native bytes");
  check_same_bytes(a.right, b.right, name + ": right native bytes");
}

template <typename Real>
void check_same(const std::vector<Pivot<Real>>& a,
                const std::vector<Pivot<Real>>& b, const std::string& name) {
  check(a.size() == b.size(), name + ": pivot count");
  for (std::size_t index = 0; index < std::min(a.size(), b.size()); ++index) {
    check(a[index].row == b[index].row &&
              a[index].column == b[index].column &&
              a[index].flat_index == b[index].flat_index,
          name + ": pivot indices at " + std::to_string(index));
    check_real_bits(a[index].magnitude, b[index].magnitude,
                    name + ": pivot magnitude limbs at " + std::to_string(index));
  }
}

template <typename Real>
struct QrSnapshot {
  std::vector<Real> packed;
  std::vector<Real> q;
  std::vector<Real> r;
  std::vector<Real> tau;
  std::vector<int> rows;
  std::vector<int> columns;
  std::vector<int> permutation;
  std::vector<Pivot<Real>> pivots;
  std::size_t nonzero;
};

template <typename Real>
QrSnapshot<Real> snapshot(const QrFactorization<Real>& qr) {
  return {qr.packed.to_host(),          qr.q.to_host(),
          qr.r.to_host(),               qr.tau.to_host(),
          qr.row_transpositions,        qr.column_transpositions,
          qr.column_permutation,        qr.pivot_sequence,
          qr.nonzero_pivots};
}

template <typename Real>
void check_same(const QrSnapshot<Real>& a, const QrSnapshot<Real>& b,
                const std::string& name) {
  check_same_bytes(a.packed, b.packed, name + ": packed native bytes");
  check_same_bytes(a.q, b.q, name + ": Q native bytes");
  check_same_bytes(a.r, b.r, name + ": R native bytes");
  check_same_bytes(a.tau, b.tau, name + ": tau native bytes");
  check(a.rows == b.rows && a.columns == b.columns &&
            a.permutation == b.permutation && a.nonzero == b.nonzero,
        name + ": transpositions, permutation, and nonzero status");
  check_same(a.pivots, b.pivots, name + ": pivot sequence");
}

template <typename Real>
struct LuSnapshot {
  std::vector<Real> packed;
  std::vector<int> rows;
  std::vector<int> columns;
  std::vector<int> p;
  std::vector<int> q;
  std::vector<Pivot<Real>> pivots;
  LuCallSite site;
};

template <typename Real>
LuSnapshot<Real> snapshot(const LuFactorization<Real>& lu) {
  return {lu.packed.to_host(), lu.row_transpositions, lu.column_transpositions,
          lu.p_indices,         lu.q_indices,          lu.pivot_sequence,
          lu.site};
}

template <typename Real>
void check_same(const LuSnapshot<Real>& a, const LuSnapshot<Real>& b,
                const std::string& name) {
  check_same_bytes(a.packed, b.packed, name + ": packed native bytes");
  check(a.rows == b.rows && a.columns == b.columns && a.p == b.p &&
            a.q == b.q && a.site == b.site,
        name + ": permutations and call-site status");
  check_same(a.pivots, b.pivots, name + ": pivot sequence");
}

struct ErrorSnapshot {
  std::string call_site;
  NumericalOperation operation;
  NumericalFailure failure;
  std::size_t step;
  std::size_t row;
  std::size_t column;
  std::string message;
};

template <typename Operation>
ErrorSnapshot capture_error(Operation&& operation, const std::string& name) {
  try {
    operation();
    check(false, name + ": expected NumericalError");
  } catch (const NumericalError& error) {
    return {error.call_site(), error.operation(), error.failure(), error.step(),
            error.row(), error.column(), error.what()};
  } catch (const std::exception& error) {
    check(false, name + ": wrong exception: " + error.what());
  } catch (...) {
    check(false, name + ": wrong non-standard exception");
  }
  return {"", NumericalOperation::LdrProduct, NumericalFailure::NonFiniteValue,
          0, 0, 0, ""};
}

void check_same(const ErrorSnapshot& a, const ErrorSnapshot& b,
                const std::string& name) {
  check(a.call_site == b.call_site && a.operation == b.operation &&
            a.failure == b.failure && a.step == b.step && a.row == b.row &&
            a.column == b.column && a.message == b.message,
        name + ": repeated error status and message bytes");
}

template <typename Real>
DeviceMatrix<Real> negative_identity(std::size_t n) {
  HostMatrix host(n * n, 0.0);
  for (std::size_t index = 0; index < n; ++index)
    host[index + n * index] = -1.0;
  return DeviceMatrix<Real>::from_host(n, host);
}

template <typename Real>
DeviceMatrix<Real> multiply(const DeviceMatrix<Real>& a,
                            const DeviceMatrix<Real>& b,
                            bool transpose_left = false) {
  DeviceMatrix<Real> result(a.rows());
  dqmc::gpu::matmul(a, b, result, transpose_left);
  return result;
}

template <typename Real>
DeviceMatrix<Real> reconstruct(const Ldr<Real>& ldr) {
  DeviceMatrix<Real> scaled(ldr.size());
  dqmc::gpu::scale_cols(ldr.left, ldr.diagonal, scaled);
  return multiply(scaled, ldr.right);
}

template <typename Real>
void check_orthogonal_q(const DeviceMatrix<Real>& q, const std::string& label) {
  const std::size_t n = q.rows();
  DeviceMatrix<Real> qtq = multiply(q, q, true);
  check_matrix_close(qtq.to_host(), wide_identity(n),
                     operation_tolerance<Real>(n, 2 * n),
                     label + ": Q^T Q");
}

template <typename Real>
void check_ldr_reconstruction_quad(const Ldr<Real>& ldr,
                                   const QuadMatrix& expected,
                                   const std::string& label) {
  const std::size_t n = ldr.size();
  check_orthogonal_q(ldr.left, label);
  DeviceMatrix<Real> reconstructed = reconstruct(ldr);
  check_matrix_quad(reconstructed.to_host(), expected,
                    operation_tolerance<Real>(n, 4 * n),
                    label + ": L*D*R reconstruction");
}

template <typename Real>
void check_ldr_reconstruction(const Ldr<Real>& ldr, const HostMatrix& expected,
                              const std::string& label) {
  check_ldr_reconstruction_quad(ldr, quad_matrix(expected), label);
}

template <typename Real>
void check_inverse_residuals(const DeviceMatrix<Real>& matrix,
                             const DeviceMatrix<Real>& inverse,
                             const std::string& label) {
  const std::size_t n = matrix.rows();
  const auto maximum_entry = [](const DeviceMatrix<Real>& values) {
    long double maximum = 0.0L;
    for (const Real& value : values.to_host())
      maximum = std::max(maximum, std::abs(wide_value(value)));
    return maximum;
  };
  const long double matrix_maximum = maximum_entry(matrix);
  const long double inverse_maximum = maximum_entry(inverse);
  const long double tolerance = operation_tolerance<Real>(
      n, 4 * n, matrix_maximum * inverse_maximum);
  DeviceMatrix<Real> minus_identity = negative_identity<Real>(n);
  DeviceMatrix<Real> left = multiply(matrix, inverse);
  DeviceMatrix<Real> left_residual(n);
  dqmc::gpu::add(left, minus_identity, left_residual);
  DeviceMatrix<Real> right = multiply(inverse, matrix);
  DeviceMatrix<Real> right_residual(n);
  dqmc::gpu::add(right, minus_identity, right_residual);
  const long double left_norm =
      wide_value(dqmc::gpu::frobenius_norm(left_residual));
  const long double right_norm =
      wide_value(dqmc::gpu::frobenius_norm(right_residual));
  check(std::isfinite(left_norm) && left_norm <= tolerance,
        label + ": left residual=" + std::to_string(left_norm) +
            " tolerance=" + precise(tolerance));
  check(std::isfinite(right_norm) && right_norm <= tolerance,
        label + ": right residual=" + std::to_string(right_norm) +
            " tolerance=" + precise(tolerance));
}

template <typename Real, typename Operation>
std::vector<Real> run_matrix_twice(DeviceMatrix<Real>& output,
                                   Operation&& operation,
                                   const std::string& label) {
  poison(output);
  operation();
  const std::vector<Real> first = output.to_host();
  poison(output);
  operation();
  const std::vector<Real> second = output.to_host();
  check_same_bytes(first, second, label + ": repeated native output bytes");
  return second;
}

}  // namespace

namespace {

template <typename Real>
void test_inverse_identity_case(const HostMatrix& host, const std::string& label) {
  const std::size_t n = 3;
  auto matrix = DeviceMatrix<Real>::from_host(n, host);
  Ldr<Real> ldr = dqmc::gpu::make_ldr(matrix);
  check_ldr_reconstruction(ldr, host, label + ": make_ldr");

  DeviceMatrix<Real> identity = DeviceMatrix<Real>::identity(n);
  DeviceMatrix<Real> identity_plus(n);
  dqmc::gpu::add(identity, matrix, identity_plus);
  DeviceMatrix<Real> output(n);
  const std::vector<Real> inverse = run_matrix_twice(
      output, [&] { dqmc::gpu::inverse_identity_plus(ldr, output); },
      label + ": inverse_identity_plus");
  const WideMatrix expected =
      wide_inverse(wide_add(wide_identity(n), wide_matrix(host)), n);
  check_matrix_close(inverse, expected, 1.0e-11L,
                     label + ": existing (I+A)^-1 acceptance");
  check_inverse_residuals(identity_plus, output,
                          label + ": inverse_identity_plus");
}

template <typename Real>
void test_inverse_pair_case(const HostMatrix& u_host, const HostMatrix& v_host,
                            const std::string& label, bool expect_distinct) {
  constexpr std::size_t n = 3;
  auto u_matrix = DeviceMatrix<Real>::from_host(n, u_host);
  auto v_matrix = DeviceMatrix<Real>::from_host(n, v_host);
  Ldr<Real> u = dqmc::gpu::make_ldr(u_matrix);
  Ldr<Real> v = dqmc::gpu::make_ldr(v_matrix);

  DeviceMatrix<Real> output(n);
  const std::vector<Real> forward = run_matrix_twice(
      output, [&] { dqmc::gpu::inverse_inverse_plus(u, v, output); },
      label + ": inverse_inverse_plus(U,V)");
  DeviceMatrix<Real> reversed = dqmc::gpu::inverse_inverse_plus(v, u);

  const WideMatrix u_inverse = wide_inverse(wide_matrix(u_host), n);
  const WideMatrix v_inverse = wide_inverse(wide_matrix(v_host), n);
  const WideMatrix forward_expected = wide_inverse(
      wide_add(u_inverse, wide_matrix(v_host)), n);
  const WideMatrix reversed_expected = wide_inverse(
      wide_add(v_inverse, wide_matrix(u_host)), n);
  check_matrix_close(forward, forward_expected, 1.0e-11L,
                     label + ": existing (U^-1+V)^-1 acceptance");
  check_matrix_close(reversed.to_host(), reversed_expected, 1.0e-11L,
                     label + ": reversed (V^-1+U)^-1 acceptance");
  if (expect_distinct)
    check(!same_bytes(forward, reversed.to_host()),
          label + ": reversed argument order changes the result");

  DeviceMatrix<Real> u_inverse_device =
      dqmc::gpu::pivoted_inverse(u_matrix, LuCallSite::Standalone);
  DeviceMatrix<Real> forward_middle(n);
  dqmc::gpu::add(u_inverse_device, v_matrix, forward_middle);
  check_inverse_residuals(forward_middle, output,
                          label + ": forward pair identity");
  DeviceMatrix<Real> v_inverse_device =
      dqmc::gpu::pivoted_inverse(v_matrix, LuCallSite::Standalone);
  DeviceMatrix<Real> reversed_middle(n);
  dqmc::gpu::add(v_inverse_device, u_matrix, reversed_middle);
  check_inverse_residuals(reversed_middle, reversed,
                          label + ": reversed pair identity");
}

template <typename Real>
void test_existing_cases(const std::string& label) {
  static_assert(!std::is_copy_constructible_v<Ldr<Real>>);
  static_assert(!std::is_copy_assignable_v<Ldr<Real>>);
  static_assert(std::is_move_constructible_v<Ldr<Real>>);
  static_assert(std::is_move_assignable_v<Ldr<Real>>);

  const HostMatrix identity = identity_matrix(3);
  const HostMatrix diagonal = diagonal_matrix({2.0, 3.0, 4.0});
  const HostMatrix permutation = matrix_from_rows({
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
      {1.0, 0.0, 0.0},
  });
  const HostMatrix a = matrix_from_rows({
      {2.0, 0.2, 0.1},
      {0.3, 3.0, 0.4},
      {0.1, 0.2, 4.0},
  });
  const HostMatrix b = matrix_from_rows({
      {1.5, 0.1, 0.0},
      {0.2, 2.0, 0.3},
      {0.1, 0.0, 2.5},
  });
  const HostMatrix ill_conditioned = diagonal_matrix({1.0, 1.0e-12, 2.0});

  test_inverse_identity_case<Real>(identity, label + ": identity");
  test_inverse_identity_case<Real>(diagonal, label + ": diagonal");
  test_inverse_identity_case<Real>(permutation, label + ": permutation");
  test_inverse_identity_case<Real>(a, label + ": well-conditioned");
  test_inverse_identity_case<Real>(ill_conditioned,
                                   label + ": ill-conditioned nonsingular");

  test_inverse_pair_case<Real>(identity, identity, label + ": identity pair", false);
  test_inverse_pair_case<Real>(diagonal, diagonal, label + ": diagonal pair", false);
  test_inverse_pair_case<Real>(permutation, diagonal,
                               label + ": permutation pair", true);
  test_inverse_pair_case<Real>(a, b, label + ": well-conditioned pair", true);

  const HostMatrix factor_a = matrix_from_rows({
      {0.50, 0.08, 0.03},
      {0.04, 0.60, 0.06},
      {0.02, 0.05, 0.70},
  });
  const HostMatrix factor_b = matrix_from_rows({
      {0.55, 0.04, 0.02},
      {0.03, 0.65, 0.05},
      {0.01, 0.04, 0.60},
  });
  auto device_a = DeviceMatrix<Real>::from_host(3, factor_a);
  auto device_b = DeviceMatrix<Real>::from_host(3, factor_b);
  Ldr<Real> product = dqmc::gpu::identity_ldr<Real>(3);
  Ldr<Real> in_place = dqmc::gpu::identity_ldr<Real>(3);
  HostMatrix direct = identity;
  for (int index = 0; index < 40; ++index) {
    const bool use_a = index % 2 == 0;
    const auto& factor = use_a ? device_a : device_b;
    const auto& host_factor = use_a ? factor_a : factor_b;
    product = dqmc::gpu::prepend_ldr(product, factor);
    dqmc::gpu::prepend_ldr(in_place, factor, in_place);
    direct = fp64_multiply(host_factor, direct, 3);
  }
  check_same(snapshot(product), snapshot(in_place),
             label + ": 40-factor fresh versus in-place LDR replay");
  DeviceMatrix<Real> reconstructed = reconstruct(product);
  check_matrix_close(reconstructed.to_host(), wide_matrix(direct), 1.0e-10L,
                     label + ": existing 40-factor acceptance");

  Ldr<Real> previous = dqmc::gpu::make_ldr(device_a);
  const LdrSnapshot<Real> previous_before = snapshot(previous);
  Ldr<Real> next = dqmc::gpu::prepend_ldr(previous, device_b);
  check_same(previous_before, snapshot(previous),
             label + ": successful prepend preserves previous LDR");
  Ldr<Real> reused_next = sentinel_ldr<Real>(3);
  dqmc::gpu::prepend_ldr(previous, device_b, reused_next);
  const LdrSnapshot<Real> next_first = snapshot(reused_next);
  poison(reused_next);
  dqmc::gpu::prepend_ldr(previous, device_b, reused_next);
  check_same(snapshot(next), next_first,
             label + ": prepend fresh versus sentinel-reused output");
  check_same(next_first, snapshot(reused_next),
             label + ": repeated prepend complete native outputs");
  check_same(previous_before, snapshot(previous),
             label + ": reused prepend preserves previous LDR");
  check_ldr_reconstruction_quad(
      next, quad_multiply(quad_matrix(factor_b), quad_matrix(factor_a), 3),
      label + ": prepend left-associated product");
}

template <typename Real>
void poison(QrFactorization<Real>& qr) {
  poison(qr.packed);
  poison(qr.q);
  poison(qr.r);
  poison(qr.tau);
  qr.row_transpositions.assign(qr.size(), -1);
  qr.column_transpositions.assign(qr.size(), -2);
  qr.column_permutation.assign(qr.size(), -3);
  qr.pivot_sequence.clear();
  qr.nonzero_pivots = 999;
}

template <typename Real>
void test_qr_and_make_ldr(const std::string& label) {
  constexpr std::size_t n = 3;
  const HostMatrix host = matrix_from_rows({
      {1.0, 2.0, 3.0},
      {4.0, 5.0, 6.0},
      {7.0, 8.0, 10.0},
  });
  auto matrix = DeviceMatrix<Real>::from_host(n, host);
  QrFactorization<Real> fresh = dqmc::gpu::full_pivot_householder_qr(matrix);
  const QrSnapshot<Real> fresh_snapshot = snapshot(fresh);
  QrFactorization<Real> reused = dqmc::gpu::householder_qr(matrix);
  poison(reused);
  dqmc::gpu::full_pivot_householder_qr(matrix, reused);
  const QrSnapshot<Real> first = snapshot(reused);
  poison(reused);
  dqmc::gpu::full_pivot_householder_qr(matrix, reused);
  const QrSnapshot<Real> second = snapshot(reused);
  check_same(fresh_snapshot, first,
             label + ": fresh versus sentinel-reused QR scratch");
  check_same(first, second, label + ": repeated complete QR native outputs");

  check(!fresh.row_transpositions.empty() &&
            fresh.row_transpositions.front() == 2 &&
            fresh.column_transpositions.front() == 2 &&
            fresh.pivot_sequence.front().row == 2 &&
            fresh.pivot_sequence.front().column == 2 &&
            fresh.pivot_sequence.front().flat_index == 8,
        label + ": direct row and column QR pivot");
  const std::vector<Real> r = fresh.r.to_host();
  for (std::size_t column = 0; column < n; ++column)
    for (std::size_t row = column + 1; row < n; ++row)
      check_real_bits(r[row + n * column], dqmc::gpu::real_from_fp64<Real>(0.0),
                      label + ": fresh R is upper triangular");
  check_orthogonal_q(fresh.q, label + ": full-pivot QR");

  DeviceMatrix<Real> a_pc(n);
  dqmc::gpu::apply_column_permutation(matrix, fresh.column_permutation, a_pc);
  DeviceMatrix<Real> qr_product = multiply(fresh.q, fresh.r);
  check_native_matrices_close(qr_product, a_pc,
                              operation_tolerance<Real>(n, 6 * n),
                              label + ": A*P_c=Q*R0");

  Ldr<Real> ldr = dqmc::gpu::make_ldr(matrix);
  Ldr<Real> reused_ldr = sentinel_ldr<Real>(n);
  dqmc::gpu::make_ldr(matrix, reused_ldr);
  const LdrSnapshot<Real> ldr_first = snapshot(reused_ldr);
  poison(reused_ldr);
  dqmc::gpu::make_ldr(matrix, reused_ldr);
  check_same(snapshot(ldr), ldr_first,
             label + ": make_ldr fresh versus sentinel-reused output");
  check_same(ldr_first, snapshot(reused_ldr),
             label + ": repeated make_ldr complete native outputs");
  check_same_bytes(ldr.left.to_host(), fresh.q.to_host(),
                   label + ": make_ldr uses full-pivot interleaved Q");
  check_ldr_reconstruction(ldr, host, label + ": direct pivoted make_ldr");
  const std::vector<Real> right = ldr.right.to_host();
  std::size_t below_diagonal_nonzeros = 0;
  for (std::size_t column = 0; column < n; ++column)
    for (std::size_t row = column + 1; row < n; ++row)
      if (wide_value(right[row + n * column]) != 0.0L)
        ++below_diagonal_nonzeros;
  check(below_diagonal_nonzeros > 0,
        label + ": final LDR right is generally dense");

  const std::vector<Real> diagonal = ldr.diagonal.to_host();
  std::vector<Real> inverse_diagonal(n);
  for (std::size_t index = 0; index < n; ++index)
    inverse_diagonal[index] =
        dqmc::gpu::real_div(dqmc::gpu::real_from_fp64<Real>(1.0), diagonal[index]);
  auto device_inverse = DeviceVector<Real>::from_host_native(inverse_diagonal);
  DeviceMatrix<Real> scaled(n);
  dqmc::gpu::scale_rows(fresh.r, device_inverse, scaled);
  std::vector<int> inverse_column_permutation(n);
  for (std::size_t index = 0; index < n; ++index) {
    inverse_column_permutation[static_cast<std::size_t>(
        fresh.column_permutation[index])] = static_cast<int>(index);
  }
  DeviceMatrix<Real> expected_right(n);
  dqmc::gpu::apply_column_permutation(scaled, inverse_column_permutation,
                                      expected_right);
  check_same_bytes(ldr.right.to_host(), expected_right.to_host(),
                   label + ": scaled R0 then P_c^-1 native bytes");

  const HostMatrix multi_qr_host = matrix_from_rows({
      {0.0, 2.0, 0.0},
      {4.0, 0.0, 0.0},
      {0.0, 0.0, 6.0},
  });
  auto multi_qr_matrix = DeviceMatrix<Real>::from_host(n, multi_qr_host);
  QrFactorization<Real> multi_qr =
      dqmc::gpu::full_pivot_householder_qr(multi_qr_matrix);
  check(multi_qr.row_transpositions == std::vector<int>({2, 1, 2}) &&
            multi_qr.column_transpositions == std::vector<int>({2, 2, 2}) &&
            multi_qr.column_permutation == std::vector<int>({2, 0, 1}),
        label + ": QR multi-transposition 3-cycle");
  std::vector<int> pc_squared(n);
  for (std::size_t index = 0; index < n; ++index) {
    pc_squared[index] = multi_qr.column_permutation[static_cast<std::size_t>(
        multi_qr.column_permutation[index])];
  }
  check(pc_squared == std::vector<int>({1, 2, 0}),
        label + ": QR P_c is not self-inverse");

  const HostMatrix expected_multi_apc = matrix_from_rows({
      {0.0, 0.0, 2.0},
      {0.0, 4.0, 0.0},
      {6.0, 0.0, 0.0},
  });
  DeviceMatrix<Real> multi_apc(n);
  dqmc::gpu::apply_column_permutation(
      multi_qr_matrix, multi_qr.column_permutation, multi_apc);
  check_matrix_close(multi_apc.to_host(), wide_matrix(expected_multi_apc), 0.0L,
                     label + ": independent A*P_c gather");
  DeviceMatrix<Real> multi_qr_product = multiply(multi_qr.q, multi_qr.r);
  check_matrix_close(multi_qr_product.to_host(), wide_matrix(expected_multi_apc),
                     0.0L, label + ": multi-transposition A*P_c=Q*R0");
  const HostMatrix expected_multi_q = matrix_from_rows({
      {0.0, 0.0, 1.0},
      {0.0, 1.0, 0.0},
      {1.0, 0.0, 0.0},
  });
  check_matrix_close(multi_qr.q.to_host(), wide_matrix(expected_multi_q), 0.0L,
                     label + ": multi-transposition QR Q formation");

  Ldr<Real> multi_ldr = dqmc::gpu::make_ldr(multi_qr_matrix);
  check_matrix_close(multi_ldr.diagonal.to_host(), WideMatrix{6.0L, 4.0L, 2.0L},
                     0.0L, label + ": multi-transposition LDR diagonal");
  const HostMatrix expected_multi_pc_inverse = matrix_from_rows({
      {0.0, 0.0, 1.0},
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
  });
  check_matrix_close(multi_ldr.right.to_host(),
                     wide_matrix(expected_multi_pc_inverse), 0.0L,
                     label + ": independent scaled R0*P_c^-1");
  check_ldr_reconstruction(multi_ldr, multi_qr_host,
                           label + ": multi-transposition L*D*R=A");

  const HostMatrix tie_host = matrix_from_rows({
      {0.0, 1.0, 0.0},
      {1.0, 0.0, 0.0},
      {0.0, 0.0, -1.0},
  });
  auto tie_matrix = DeviceMatrix<Real>::from_host(n, tie_host);
  QrFactorization<Real> tie = dqmc::gpu::full_pivot_householder_qr(tie_matrix);
  check(tie.pivot_sequence.front().row == 1 &&
            tie.pivot_sequence.front().column == 0 &&
            tie.pivot_sequence.front().flat_index == 1,
        label + ": QR lowest-flat-index pivot tie");

  const HostMatrix positive_host = matrix_from_rows({
      {3.0, 0.0},
      {4.0, 1.0},
  });
  auto positive = DeviceMatrix<Real>::from_host(2, positive_host);
  QrFactorization<Real> positive_qr = dqmc::gpu::householder_qr(positive);
  const std::vector<Real> positive_packed = positive_qr.packed.to_host();
  const std::vector<Real> positive_tau = positive_qr.tau.to_host();
  const std::vector<Real> positive_r = positive_qr.r.to_host();
  check_real_bits(positive_r[0], dqmc::gpu::real_from_fp64<Real>(-5.0),
                  label + ": positive c0 gives negative Eigen beta");
  check_real_bits(positive_packed[1], dqmc::gpu::real_from_fp64<Real>(0.5),
                  label + ": positive c0 Householder essential");
  check_matrix_close(positive_tau,
                     WideMatrix{8.0L / 5.0L, 0.0L},
                     operation_tolerance<Real>(2, 4),
                     label + ": positive c0 Householder tau");
  check_matrix_close(positive_qr.q.to_host(),
                     WideMatrix{-0.6L, -0.8L, -0.8L, 0.6L},
                     operation_tolerance<Real>(2, 8),
                     label + ": explicit Householder Q known answer");

  const HostMatrix negative_host = matrix_from_rows({
      {-3.0, 0.0},
      {4.0, 1.0},
  });
  auto negative = DeviceMatrix<Real>::from_host(2, negative_host);
  QrFactorization<Real> negative_qr = dqmc::gpu::householder_qr(negative);
  const std::vector<Real> negative_packed = negative_qr.packed.to_host();
  const std::vector<Real> negative_r = negative_qr.r.to_host();
  check_real_bits(negative_r[0], dqmc::gpu::real_from_fp64<Real>(5.0),
                  label + ": negative c0 gives positive Eigen beta");
  check_real_bits(negative_packed[1], dqmc::gpu::real_from_fp64<Real>(-0.5),
                  label + ": negative c0 Householder essential");

  const double tiny = std::ldexp(1.0, -511);
  const HostMatrix zero_tail_host = matrix_from_rows({
      {2.0, 0.0},
      {tiny, 1.0},
  });
  auto zero_tail = DeviceMatrix<Real>::from_host(2, zero_tail_host);
  QrFactorization<Real> zero_tail_qr = dqmc::gpu::householder_qr(zero_tail);
  const std::vector<Real> zero_tail_packed = zero_tail_qr.packed.to_host();
  const std::vector<Real> zero_tail_tau = zero_tail_qr.tau.to_host();
  const std::vector<Real> zero_tail_r = zero_tail_qr.r.to_host();
  check_real_bits(zero_tail_tau[0], dqmc::gpu::real_from_fp64<Real>(0.0),
                  label + ": min-normal tail-square uses degenerate tau");
  check_real_bits(zero_tail_packed[1], dqmc::gpu::real_from_fp64<Real>(0.0),
                  label + ": degenerate reflector clears essential tail");
  check_real_bits(zero_tail_r[0], dqmc::gpu::real_from_fp64<Real>(2.0),
                  label + ": degenerate reflector preserves signed c0");

  const double above = std::ldexp(1.0, -510);
  const HostMatrix above_tail_host = matrix_from_rows({
      {2.0, 0.0},
      {above, 1.0},
  });
  auto above_tail = DeviceMatrix<Real>::from_host(2, above_tail_host);
  QrFactorization<Real> above_tail_qr = dqmc::gpu::householder_qr(above_tail);
  const std::vector<Real> above_tau = above_tail_qr.tau.to_host();
  check(!dqmc::gpu::real_eq(above_tau[0], dqmc::gpu::real_from_fp64<Real>(0.0)),
        label + ": tail-square above min normal is nondegenerate");

  auto negative_scalar = DeviceMatrix<Real>::from_host(1, {-4.0});
  Ldr<Real> negative_ldr = dqmc::gpu::make_ldr(negative_scalar);
  check_real_bits(negative_ldr.left.to_host().front(),
                  dqmc::gpu::real_from_fp64<Real>(1.0),
                  label + ": 1x1 negative QR keeps Q unsigned");
  check_real_bits(negative_ldr.diagonal.to_host().front(),
                  dqmc::gpu::real_from_fp64<Real>(4.0),
                  label + ": D is abs of the signed R0 diagonal");
  check_real_bits(negative_ldr.right.to_host().front(),
                  dqmc::gpu::real_from_fp64<Real>(-1.0),
                  label + ": scaled R preserves the negative QR sign");
}

}  // namespace

namespace {

template <typename Real>
void poison(LuFactorization<Real>& lu) {
  poison(lu.packed);
  lu.row_transpositions.assign(lu.size(), -1);
  lu.column_transpositions.assign(lu.size(), -2);
  lu.p_indices.assign(lu.size(), -3);
  lu.q_indices.assign(lu.size(), -4);
  lu.pivot_sequence.clear();
}

template <typename Real>
void test_lu_and_solves(const std::string& label) {
  constexpr std::size_t n = 3;
  const HostMatrix host = matrix_from_rows({
      {1.0, 0.0, 2.0},
      {3.0, 1.0, 0.0},
      {0.0, 4.0, 1.0},
  });
  auto matrix = DeviceMatrix<Real>::from_host(n, host);
  LuFactorization<Real> fresh =
      dqmc::gpu::complete_pivot_lu(matrix, LuCallSite::Standalone);
  const LuSnapshot<Real> fresh_snapshot = snapshot(fresh);
  LuFactorization<Real> reused =
      dqmc::gpu::complete_pivot_lu(matrix, LuCallSite::Standalone);
  poison(reused);
  dqmc::gpu::complete_pivot_lu(matrix, LuCallSite::Standalone, reused);
  const LuSnapshot<Real> first = snapshot(reused);
  poison(reused);
  dqmc::gpu::complete_pivot_lu(matrix, LuCallSite::Standalone, reused);
  const LuSnapshot<Real> second = snapshot(reused);
  check_same(fresh_snapshot, first,
             label + ": fresh versus sentinel-reused LU scratch");
  check_same(first, second, label + ": repeated complete LU native outputs");

  check(fresh.row_transpositions == std::vector<int>({2, 1, 2}) &&
            fresh.column_transpositions == std::vector<int>({1, 1, 2}) &&
            fresh.p_indices == std::vector<int>({2, 1, 0}) &&
            fresh.q_indices == std::vector<int>({1, 0, 2}),
        label + ": nontrivial P and Q permutation sequences");
  check(fresh.pivot_sequence.size() == n &&
            fresh.pivot_sequence[0].row == 2 &&
            fresh.pivot_sequence[0].column == 1 &&
            fresh.pivot_sequence[0].flat_index == 5,
        label + ": first complete pivot location");
  const std::vector<Real> packed = fresh.packed.to_host();
  const QuadMatrix expected_packed = {
      Quad(4), Quad(0.25), Quad(0),
      Quad(0), Quad(3), Quad(1) / 3,
      Quad(1), Quad(-0.25), Quad(25) / 12,
  };
  check_matrix_quad(packed, expected_packed,
                    operation_tolerance<Real>(n, 8),
                    label + ": signed pivots and subdiagonal multipliers");
  check(wide_value(packed[1]) != 0.0L && wide_value(packed[5]) != 0.0L,
        label + ": nontrivial subdiagonal multipliers are exercised");

  DeviceMatrix<Real> pa(n);
  dqmc::gpu::apply_row_permutation(matrix, fresh.p_indices, pa);
  DeviceMatrix<Real> paq(n);
  dqmc::gpu::apply_column_permutation(pa, fresh.q_indices, paq);
  QuadMatrix lower(n * n, 0);
  QuadMatrix upper(n * n, 0);
  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t row = 0; row < n; ++row) {
      if (row == column) lower[row + n * column] = 1;
      if (row > column) lower[row + n * column] = quad_value(packed[row + n * column]);
      if (row <= column) upper[row + n * column] = quad_value(packed[row + n * column]);
    }
  }
  check_matrix_quad(paq.to_host(), quad_multiply(lower, upper, n),
                    operation_tolerance<Real>(n, 4 * n),
                    label + ": P*A*Q=L*U reconstruction");

  const HostMatrix rhs_host = matrix_from_rows({
      {1.0, 2.0, 0.0},
      {0.0, 1.0, 3.0},
      {4.0, 0.0, 1.0},
  });
  auto rhs = DeviceMatrix<Real>::from_host(n, rhs_host);
  DeviceMatrix<Real> solution(n);
  const std::vector<Real> solved = run_matrix_twice(
      solution, [&] { dqmc::gpu::solve_complete_pivot_lu(fresh, rhs, solution); },
      label + ": known multi-RHS complete-pivot solve");
  const WideMatrix expected_solution =
      wide_multiply(wide_inverse(wide_matrix(host), n), wide_matrix(rhs_host), n);
  check_matrix_close(solved, expected_solution, 1.0e-11L,
                     label + ": known multi-RHS solve acceptance");
  DeviceMatrix<Real> ax = multiply(matrix, solution);
  check_native_matrices_close(ax, rhs, operation_tolerance<Real>(n, 4 * n),
                              label + ": multi-RHS A*X=B residual");

  DeviceMatrix<Real> unit_lower_solution(n);
  const std::vector<Real> lower_solved = run_matrix_twice(
      unit_lower_solution,
      [&] {
        dqmc::gpu::triangular_solve(fresh.packed, rhs,
                                    TriangularKind::UnitLower,
                                    unit_lower_solution);
      },
      label + ": unit-lower multi-RHS triangular solve");
  WideMatrix packed_wide(n * n);
  for (std::size_t index = 0; index < packed.size(); ++index)
    packed_wide[index] = wide_value(packed[index]);
  check_matrix_close(lower_solved,
                     wide_triangular_solve(packed_wide, wide_matrix(rhs_host), n,
                                           true),
                     1.0e-11L,
                     label + ": known unit-lower multi-RHS values");
  DeviceMatrix<Real> upper_solution(n);
  const std::vector<Real> upper_solved = run_matrix_twice(
      upper_solution,
      [&] {
        dqmc::gpu::triangular_solve(fresh.packed, rhs, TriangularKind::Upper,
                                    upper_solution);
      },
      label + ": upper multi-RHS triangular solve");
  check_matrix_close(upper_solved,
                     wide_triangular_solve(packed_wide, wide_matrix(rhs_host), n,
                                           false),
                     1.0e-11L,
                     label + ": known upper multi-RHS values");

  DeviceMatrix<Real> inverse(n);
  const std::vector<Real> inverted = run_matrix_twice(
      inverse,
      [&] {
        dqmc::gpu::pivoted_inverse(matrix, LuCallSite::Standalone, inverse);
      },
      label + ": identity-RHS pivoted inverse");
  check_matrix_close(inverted, wide_inverse(wide_matrix(host), n), 1.0e-11L,
                     label + ": pivoted inverse known values");
  check_inverse_residuals(matrix, inverse, label + ": pivoted inverse");

  const HostMatrix multi_lu_host = diagonal_matrix({4.0, 2.0, 6.0});
  auto multi_lu_matrix = DeviceMatrix<Real>::from_host(n, multi_lu_host);
  LuFactorization<Real> multi_lu =
      dqmc::gpu::complete_pivot_lu(multi_lu_matrix, LuCallSite::Standalone);
  check(multi_lu.row_transpositions == std::vector<int>({2, 2, 2}) &&
            multi_lu.column_transpositions == std::vector<int>({2, 2, 2}) &&
            multi_lu.p_indices == std::vector<int>({2, 0, 1}) &&
            multi_lu.q_indices == std::vector<int>({2, 0, 1}),
        label + ": LU multi-transposition P and Q");
  std::vector<int> p_squared(n);
  std::vector<int> q_squared(n);
  for (std::size_t index = 0; index < n; ++index) {
    p_squared[index] =
        multi_lu.p_indices[static_cast<std::size_t>(multi_lu.p_indices[index])];
    q_squared[index] =
        multi_lu.q_indices[static_cast<std::size_t>(multi_lu.q_indices[index])];
  }
  check(p_squared == std::vector<int>({1, 2, 0}) &&
            q_squared == std::vector<int>({1, 2, 0}),
        label + ": LU P and Q are not self-inverse");

  DeviceMatrix<Real> multi_pa(n);
  dqmc::gpu::apply_row_permutation(multi_lu_matrix, multi_lu.p_indices,
                                   multi_pa);
  DeviceMatrix<Real> multi_paq(n);
  dqmc::gpu::apply_column_permutation(multi_pa, multi_lu.q_indices, multi_paq);
  auto sequential_paq = DeviceMatrix<Real>::from_host(n, multi_lu_host);
  dqmc::gpu::swap_rows(sequential_paq, 0, 2);
  dqmc::gpu::swap_rows(sequential_paq, 1, 2);
  dqmc::gpu::swap_columns(sequential_paq, 0, 2);
  dqmc::gpu::swap_columns(sequential_paq, 1, 2);
  check_same_bytes(multi_paq.to_host(), sequential_paq.to_host(),
                   label + ": independent forward P*A*Q transpositions");
  const HostMatrix expected_multi_lu = diagonal_matrix({6.0, 4.0, 2.0});
  check_matrix_close(multi_paq.to_host(), wide_matrix(expected_multi_lu), 0.0L,
                     label + ": multi-transposition P*A*Q=L*U");
  check_matrix_close(multi_lu.packed.to_host(), wide_matrix(expected_multi_lu),
                     0.0L, label + ": multi-transposition packed LU");

  DeviceMatrix<Real> multi_solution(n);
  dqmc::gpu::solve_complete_pivot_lu(multi_lu, rhs, multi_solution);
  WideMatrix expected_multi_solution(n * n, 0.0L);
  const double multi_diagonal[n] = {4.0, 2.0, 6.0};
  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t row = 0; row < n; ++row) {
      expected_multi_solution[row + n * column] =
          static_cast<long double>(rhs_host[row + n * column]) /
          multi_diagonal[row];
    }
  }
  check_matrix_close(multi_solution.to_host(), expected_multi_solution,
                     1.0e-11L,
                     label + ": multi-transposition known solve");
  DeviceMatrix<Real> multi_ax = multiply(multi_lu_matrix, multi_solution);
  check_native_matrices_close(multi_ax, rhs, operation_tolerance<Real>(n, 4 * n),
                              label + ": multi-transposition A*X=B");

  const HostMatrix negative_host = matrix_from_rows({
      {-4.0, 1.0},
      {2.0, 3.0},
  });
  auto negative = DeviceMatrix<Real>::from_host(2, negative_host);
  LuFactorization<Real> negative_lu =
      dqmc::gpu::complete_pivot_lu(negative, LuCallSite::Standalone);
  check_real_bits(negative_lu.packed.to_host()[0],
                  dqmc::gpu::real_from_fp64<Real>(-4.0),
                  label + ": LU retains the signed pivot");

  const HostMatrix later_tie_host = matrix_from_rows({
      {4.0, 1.0, 2.0},
      {1.0, 2.0, 1.0},
      {2.0, 0.5, 2.75},
  });
  auto later_tie = DeviceMatrix<Real>::from_host(n, later_tie_host);
  LuFactorization<Real> later =
      dqmc::gpu::complete_pivot_lu(later_tie, LuCallSite::Standalone);
  check(later.pivot_sequence.size() == n &&
            later.pivot_sequence[0].flat_index == 0 &&
            later.pivot_sequence[1].row == 1 &&
            later.pivot_sequence[1].column == 1 &&
            later.pivot_sequence[1].flat_index == 4 &&
            dqmc::gpu::real_eq(later.pivot_sequence[1].magnitude,
                               dqmc::gpu::real_from_fp64<Real>(1.75)),
        label + ": Schur update creates a later lowest-flat-index tie");

  const HostMatrix initial_tie_host = matrix_from_rows({
      {0.0, 1.0, 0.0},
      {1.0, 0.0, 0.0},
      {0.0, 0.0, -1.0},
  });
  auto initial_tie = DeviceMatrix<Real>::from_host(n, initial_tie_host);
  LuFactorization<Real> initial =
      dqmc::gpu::complete_pivot_lu(initial_tie, LuCallSite::Standalone);
  check(initial.pivot_sequence.front().row == 1 &&
            initial.pivot_sequence.front().column == 0 &&
            initial.pivot_sequence.front().flat_index == 1,
        label + ": initial LU lowest-flat-index tie");
}

template <typename Real>
void test_native_low_limbs(const std::string& label) {
  Real input = dqmc::gpu::real_from_fp64<Real>(4.0);
  if constexpr (std::is_same_v<Real, DoubleDouble>)
    input = dqmc::gpu::make_double_double(4.0, std::ldexp(1.0, -60));
  auto matrix = DeviceMatrix<Real>::from_host_native(1, {input});
  Ldr<Real> ldr = dqmc::gpu::make_ldr(matrix);
  check_real_bits(ldr.diagonal.to_host().front(), input,
                  label + ": 1x1 LDR diagonal preserves native limbs");
  check_real_bits(ldr.left.to_host().front(),
                  dqmc::gpu::real_from_fp64<Real>(1.0),
                  label + ": 1x1 Q");
  check_real_bits(ldr.right.to_host().front(),
                  dqmc::gpu::real_from_fp64<Real>(1.0),
                  label + ": 1x1 scaled R");
  DeviceMatrix<Real> inverse(1);
  const std::vector<Real> result = run_matrix_twice(
      inverse,
      [&] { dqmc::gpu::pivoted_inverse(matrix, LuCallSite::Standalone, inverse); },
      label + ": 1x1 native inverse");
  const Real expected =
      dqmc::gpu::real_div(dqmc::gpu::real_from_fp64<Real>(1.0), input);
  check_real_bits(result.front(), expected,
                  label + ": inverse checks native low-limb output");
  check_inverse_residuals(matrix, inverse, label + ": 1x1 native inverse");
  if constexpr (std::is_same_v<Real, DoubleDouble>) {
    check(input.lo != 0.0 && result.front().lo != 0.0,
          label + ": DD check does not reduce to FP64 downcasts");
  }

  const HostMatrix base = matrix_from_rows({
      {2.0, 0.2, 0.1},
      {0.3, 3.0, 0.4},
      {0.1, 0.2, 4.0},
  });
  std::vector<Real> native(base.size());
  for (std::size_t index = 0; index < base.size(); ++index) {
    native[index] = dqmc::gpu::real_from_fp64<Real>(base[index]);
    if constexpr (std::is_same_v<Real, DoubleDouble>) {
      if (base[index] != 0.0)
        native[index] = dqmc::gpu::make_double_double(
            base[index], std::ldexp(base[index], -60));
    }
  }
  auto native_matrix = DeviceMatrix<Real>::from_host_native(3, native);
  Ldr<Real> native_ldr = dqmc::gpu::make_ldr(native_matrix);
  DeviceMatrix<Real> native_inverse =
      dqmc::gpu::inverse_identity_plus(native_ldr);
  if constexpr (std::is_same_v<Real, DoubleDouble>) {
    std::size_t low_limbs = 0;
    for (const DoubleDouble& value : native_ldr.left.to_host())
      if (value.lo != 0.0) ++low_limbs;
    for (const DoubleDouble& value : native_ldr.diagonal.to_host())
      if (value.lo != 0.0) ++low_limbs;
    for (const DoubleDouble& value : native_ldr.right.to_host())
      if (value.lo != 0.0) ++low_limbs;
    for (const DoubleDouble& value : native_inverse.to_host())
      if (value.lo != 0.0) ++low_limbs;
    check(low_limbs > 0,
          label + ": nontrivial QR/LU/LDR outputs retain DD low limbs");
  }
}

}  // namespace

namespace {

void check_error_fields(const ErrorSnapshot& error, const std::string& call_site,
                        NumericalOperation operation,
                        NumericalFailure failure, std::size_t step,
                        std::size_t row, std::size_t column,
                        const std::string& label) {
  check(error.call_site == call_site && error.operation == operation &&
            error.failure == failure && error.step == step &&
            error.row == row && error.column == column,
        label + ": call-site/step/row/column/failure status; message=" +
            error.message);
  check(error.message.find(call_site) != std::string::npos &&
            error.message.find("step=" + std::to_string(step)) !=
                std::string::npos &&
            error.message.find("row=" + std::to_string(row)) !=
                std::string::npos &&
            error.message.find("column=" + std::to_string(column)) !=
                std::string::npos,
        label + ": diagnostic message fields");
}

template <typename Real>
void check_qr_failure(const DeviceMatrix<Real>& matrix, Ldr<Real>& output,
                      NumericalFailure failure, std::size_t step,
                      std::size_t row, std::size_t column,
                      const std::string& label) {
  const LdrSnapshot<Real> before = snapshot(output);
  const ErrorSnapshot first = capture_error(
      [&] { dqmc::gpu::make_ldr(matrix, output); }, label + ": first rejection");
  check_same(before, snapshot(output), label + ": first failure is output atomic");
  const ErrorSnapshot second = capture_error(
      [&] { dqmc::gpu::make_ldr(matrix, output); }, label + ": second rejection");
  check_same(before, snapshot(output), label + ": second failure is output atomic");
  check_same(first, second, label);
  check_error_fields(first, "make_ldr", NumericalOperation::HouseholderQr,
                     failure, step, row, column, label);
}

template <typename Real>
void check_lu_failure(const DeviceMatrix<Real>& matrix,
                      DeviceMatrix<Real>& output, NumericalFailure failure,
                      std::size_t step, std::size_t row, std::size_t column,
                      const std::string& label) {
  const std::vector<Real> before = output.to_host();
  const ErrorSnapshot first = capture_error(
      [&] {
        dqmc::gpu::pivoted_inverse(matrix, LuCallSite::Standalone, output);
      },
      label + ": first rejection");
  check_same_bytes(before, output.to_host(),
                   label + ": first failure is output atomic");
  const ErrorSnapshot second = capture_error(
      [&] {
        dqmc::gpu::pivoted_inverse(matrix, LuCallSite::Standalone, output);
      },
      label + ": second rejection");
  check_same_bytes(before, output.to_host(),
                   label + ": second failure is output atomic");
  check_same(first, second, label);
  check_error_fields(first, "standalone", NumericalOperation::CompletePivotLu,
                     failure, step, row, column, label);
}

template <typename Real>
void check_prepend_failure(Ldr<Real>& previous,
                           const DeviceMatrix<Real>& b,
                           NumericalFailure failure, std::size_t step,
                           std::size_t row, std::size_t column,
                           const std::string& label) {
  Ldr<Real> output = sentinel_ldr<Real>(previous.size());
  const LdrSnapshot<Real> previous_before = snapshot(previous);
  const LdrSnapshot<Real> output_before = snapshot(output);
  const ErrorSnapshot first = capture_error(
      [&] { dqmc::gpu::prepend_ldr(previous, b, output); },
      label + ": separate output");
  check_same(previous_before, snapshot(previous),
             label + ": separate failure preserves previous state");
  check_same(output_before, snapshot(output),
             label + ": separate failure preserves sentinel output");

  const ErrorSnapshot second = capture_error(
      [&] { dqmc::gpu::prepend_ldr(previous, b, previous); },
      label + ": aliased previous/output");
  check_same(previous_before, snapshot(previous),
             label + ": aliased failure preserves previous state");
  check_same(first, second, label + ": separate versus aliased status");
  check_error_fields(first, "prepend_ldr", NumericalOperation::HouseholderQr,
                     failure, step, row, column, label);
}

template <typename Real>
void test_failure_atomicity(const std::string& label) {
  constexpr std::size_t n = 3;
  const HostMatrix finite_host = matrix_from_rows({
      {2.0, 0.2, 0.1},
      {0.3, 3.0, 0.4},
      {0.1, 0.2, 4.0},
  });
  const double nan = from_bits(0x7ff8000000000042ULL);
  const double inf = std::numeric_limits<double>::infinity();
  for (const double special : {nan, inf, -inf}) {
    HostMatrix host = finite_host;
    host[5] = special;
    auto matrix = DeviceMatrix<Real>::from_host(n, host);
    Ldr<Real> qr_output = sentinel_ldr<Real>(n);
    check_qr_failure(matrix, qr_output, NumericalFailure::NonFiniteValue, 0, 2,
                     1, label + ": nonpivot-location QR nonfinite");
    DeviceMatrix<Real> lu_output(n);
    poison(lu_output);
    check_lu_failure(matrix, lu_output, NumericalFailure::NonFiniteValue, 0, 2,
                     1, label + ": nonpivot-location LU nonfinite");
  }

  HostMatrix diagonal_nonfinite_host = finite_host;
  diagonal_nonfinite_host[0] = inf;
  auto diagonal_nonfinite =
      DeviceMatrix<Real>::from_host(n, diagonal_nonfinite_host);
  DeviceMatrix<Real> nonfinite_pivot_output(n);
  poison(nonfinite_pivot_output);
  check_lu_failure(diagonal_nonfinite, nonfinite_pivot_output,
                   NumericalFailure::NonFinitePivot, 0, 0, 0,
                   label + ": nonfinite LU pivot");

  for (const double signed_zero : {0.0, -0.0}) {
    const HostMatrix zero_host(n * n, signed_zero);
    auto zero = DeviceMatrix<Real>::from_host(n, zero_host);
    Ldr<Real> qr_output = sentinel_ldr<Real>(n);
    check_qr_failure(zero, qr_output, NumericalFailure::ZeroDiagonal, 0, 0, 0,
                     label + ": zero/signed-zero QR diagonal");
    DeviceMatrix<Real> lu_output(n);
    poison(lu_output);
    check_lu_failure(zero, lu_output, NumericalFailure::ZeroPivot, 0, 0, 0,
                     label + ": zero/signed-zero LU pivot");
  }

  const HostMatrix later_zero_qr_host = matrix_from_rows({
      {1.0, 1.0},
      {0.0, 0.0},
  });
  auto later_zero_qr = DeviceMatrix<Real>::from_host(2, later_zero_qr_host);
  Ldr<Real> later_qr_output = sentinel_ldr<Real>(2);
  check_qr_failure(later_zero_qr, later_qr_output,
                   NumericalFailure::ZeroDiagonal, 1, 1, 1,
                   label + ": later zero QR diagonal");

  const HostMatrix later_zero_lu_host = matrix_from_rows({
      {1.0, 1.0},
      {1.0, 1.0},
  });
  auto later_zero_lu = DeviceMatrix<Real>::from_host(2, later_zero_lu_host);
  DeviceMatrix<Real> later_lu_output(2);
  poison(later_lu_output);
  check_lu_failure(later_zero_lu, later_lu_output,
                   NumericalFailure::ZeroPivot, 1, 1, 1,
                   label + ": later elimination zero LU pivot");

  const double maximum = std::numeric_limits<double>::max();
  const HostMatrix overflowing_qr_host = matrix_from_rows({
      {maximum, 0.0},
      {maximum, 1.0},
  });
  auto overflowing_qr = DeviceMatrix<Real>::from_host(2, overflowing_qr_host);
  Ldr<Real> overflowing_qr_output = sentinel_ldr<Real>(2);
  check_qr_failure(overflowing_qr, overflowing_qr_output,
                   NumericalFailure::NonFiniteDiagonal, 0, 0, 0,
                   label + ": generated nonfinite QR diagonal");

  const HostMatrix overflowing_lu_host = matrix_from_rows({
      {maximum, maximum},
      {maximum, -maximum},
  });
  auto overflowing_lu = DeviceMatrix<Real>::from_host(2, overflowing_lu_host);
  DeviceMatrix<Real> overflowing_lu_output(2);
  poison(overflowing_lu_output);
  check_lu_failure(overflowing_lu, overflowing_lu_output,
                   NumericalFailure::NonFiniteValue, 0, 1, 1,
                   label + ": generated nonfinite LU Schur value");

  if constexpr (std::is_same_v<Real, DoubleDouble>) {
    std::vector<DoubleDouble> native = native_values<DoubleDouble>(finite_host);
    native[5].lo = nan;
    auto matrix = DeviceMatrix<DoubleDouble>::from_host_native(n, native);
    Ldr<DoubleDouble> qr_output = sentinel_ldr<DoubleDouble>(n);
    check_qr_failure(matrix, qr_output, NumericalFailure::NonFiniteValue, 0, 2,
                     1, label + ": DD low-limb nonpivot QR rejection");
    DeviceMatrix<DoubleDouble> lu_output(n);
    poison(lu_output);
    check_lu_failure(matrix, lu_output, NumericalFailure::NonFiniteValue, 0, 2,
                     1, label + ": DD low-limb nonpivot LU rejection");
  }

  auto valid_matrix = DeviceMatrix<Real>::from_host(n, finite_host);
  Ldr<Real> previous = dqmc::gpu::make_ldr(valid_matrix);
  const HostMatrix zero_host(n * n, 0.0);
  auto zero = DeviceMatrix<Real>::from_host(n, zero_host);
  check_prepend_failure(previous, zero, NumericalFailure::ZeroDiagonal, 0, 0, 0,
                        label + ": zero prepend");
  HostMatrix nan_host = finite_host;
  nan_host[5] = nan;
  auto nan_matrix = DeviceMatrix<Real>::from_host(n, nan_host);
  check_prepend_failure(previous, nan_matrix,
                        NumericalFailure::NonFiniteValue, 0, 2, 1,
                        label + ": nonfinite prepend");

  Ldr<Real> bad_identity = dqmc::gpu::identity_ldr<Real>(n);
  bad_identity.right.copy_from_host_native(
      std::vector<Real>(n * n, dqmc::gpu::real_from_fp64<Real>(0.0)));
  const LdrSnapshot<Real> bad_before = snapshot(bad_identity);
  DeviceMatrix<Real> inverse_output(n);
  poison(inverse_output);
  const std::vector<Real> inverse_before = inverse_output.to_host();
  const ErrorSnapshot identity_error = capture_error(
      [&] { dqmc::gpu::inverse_identity_plus(bad_identity, inverse_output); },
      label + ": identity_right rejection");
  check_error_fields(identity_error, "identity_right",
                     NumericalOperation::CompletePivotLu,
                     NumericalFailure::ZeroPivot, 0, 0, 0,
                     label + ": identity_right");
  check_same(bad_before, snapshot(bad_identity),
             label + ": identity inverse failure preserves LDR");
  check_same_bytes(inverse_before, inverse_output.to_host(),
                   label + ": identity inverse failure preserves output");

  Ldr<Real> u = dqmc::gpu::make_ldr(valid_matrix);
  const LdrSnapshot<Real> u_before = snapshot(u);
  const ErrorSnapshot pair_error = capture_error(
      [&] { dqmc::gpu::inverse_inverse_plus(u, bad_identity, inverse_output); },
      label + ": pair_right rejection");
  check_error_fields(pair_error, "pair_right",
                     NumericalOperation::CompletePivotLu,
                     NumericalFailure::ZeroPivot, 0, 0, 0,
                     label + ": pair_right");
  check_same(u_before, snapshot(u),
             label + ": pair inverse failure preserves U");
  check_same(bad_before, snapshot(bad_identity),
             label + ": pair inverse failure preserves V");
  check_same_bytes(inverse_before, inverse_output.to_host(),
                   label + ": pair inverse failure preserves output");

  auto upper_zero = DeviceMatrix<Real>::from_host(2, HostMatrix(4, 0.0));
  auto rhs = DeviceMatrix<Real>::identity(2);
  DeviceMatrix<Real> triangular_output(2);
  poison(triangular_output);
  const std::vector<Real> triangular_before = triangular_output.to_host();
  const ErrorSnapshot triangular_error = capture_error(
      [&] {
        dqmc::gpu::triangular_solve(upper_zero, rhs, TriangularKind::Upper,
                                    triangular_output);
      },
      label + ": triangular zero diagonal");
  check_error_fields(triangular_error, "triangular_solve",
                     NumericalOperation::TriangularSolve,
                     NumericalFailure::ZeroDiagonal, 0, 0, 0,
                     label + ": triangular zero diagonal");
  check_same_bytes(triangular_before, triangular_output.to_host(),
                   label + ": triangular failure preserves output");

  const HostMatrix tiny_host = diagonal_matrix({1.0, 1.0e-300, 2.0});
  auto tiny = DeviceMatrix<Real>::from_host(n, tiny_host);
  DeviceMatrix<Real> tiny_inverse =
      dqmc::gpu::pivoted_inverse(tiny, LuCallSite::Standalone);
  check(dqmc::gpu::all_finite(tiny_inverse),
        label + ": exact nonzero 1e-300 pivot remains on the full-rank path");
  check_inverse_residuals(tiny, tiny_inverse,
                          label + ": no empirical LU rank threshold");
}

template <typename Real>
void test_type(const std::string& label) {
  test_existing_cases<Real>(label);
  test_qr_and_make_ldr<Real>(label);
  test_lu_and_solves<Real>(label);
  test_native_low_limbs<Real>(label);
  test_failure_atomicity<Real>(label);
}

}  // namespace

int main() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  check(status == cudaSuccess,
        status == cudaSuccess
            ? "CUDA device count"
            : std::string("CUDA device count: ") + cudaGetErrorString(status));
  check(device_count > 0, "a CUDA device is required for LDR tests");

  if (status == cudaSuccess && device_count > 0) {
    try {
      test_type<double>("FP64");
    } catch (const std::exception& error) {
      check(false, std::string("FP64 unexpected exception: ") + error.what());
    }
    try {
      test_type<DoubleDouble>("DD");
    } catch (const std::exception& error) {
      check(false, std::string("DD unexpected exception: ") + error.what());
    }
  }

  if (failures == 0) {
    std::cout << "all GPU QR/LU/LDR tests passed\n";
    return EXIT_SUCCESS;
  }
  std::cout << failures << " GPU QR/LU/LDR tests failed\n";
  return EXIT_FAILURE;
}
