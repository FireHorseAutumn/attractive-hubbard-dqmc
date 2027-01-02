#include "dqmc/gpu_matrix.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using dqmc::gpu::DeviceMatrix;
using dqmc::gpu::DeviceVector;
using dqmc::gpu::DoubleDouble;
using dqmc::gpu::Pivot;

using HostMatrix = std::vector<double>;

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

template <typename Real>
void expect_native_matrix(const std::vector<Real>& actual,
                          const std::vector<Real>& expected,
                          const std::string& name) {
  check(actual.size() == expected.size(), name + ": element count");
  const std::size_t count =
      actual.size() < expected.size() ? actual.size() : expected.size();
  for (std::size_t index = 0; index < count; ++index)
    check_real_bits(actual[index], expected[index],
                    name + ": flat index " + std::to_string(index));
}

template <typename Real>
void expect_matrix(const std::vector<Real>& actual, const HostMatrix& expected,
                   const std::string& name) {
  expect_native_matrix(actual, native_values<Real>(expected), name);
}

HostMatrix matrix_from_rows(const std::vector<std::vector<double>>& rows) {
  const std::size_t n = rows.size();
  HostMatrix result(n * n, 0.0);
  for (std::size_t column = 0; column < n; ++column) {
    check(rows[column].size() == n, "test oracle matrix is square");
    for (std::size_t row = 0; row < n; ++row) {
      if (rows[row].size() == n) result[row + n * column] = rows[row][column];
    }
  }
  return result;
}

HostMatrix diagonal_matrix(const std::vector<double>& diagonal) {
  HostMatrix result(diagonal.size() * diagonal.size(), 0.0);
  for (std::size_t index = 0; index < diagonal.size(); ++index)
    result[index + diagonal.size() * index] = diagonal[index];
  return result;
}

HostMatrix oracle_add(const HostMatrix& a, const HostMatrix& b) {
  HostMatrix result(a.size(), 0.0);
  for (std::size_t index = 0; index < a.size(); ++index) {
    result[index] = static_cast<double>(static_cast<long long>(a[index]) +
                                        static_cast<long long>(b[index]));
  }
  return result;
}

HostMatrix oracle_matmul(const HostMatrix& a, const HostMatrix& b,
                         std::size_t n, bool transpose_left = false) {
  HostMatrix result(n * n, 0.0);
  for (std::size_t column = 0; column < n; ++column) {
    for (std::size_t row = 0; row < n; ++row) {
      long long sum = 0;
      for (std::size_t k = 0; k < n; ++k) {
        const double left = transpose_left ? a[k + n * row] : a[row + n * k];
        sum += static_cast<long long>(left) *
               static_cast<long long>(b[k + n * column]);
      }
      result[row + n * column] = static_cast<double>(sum);
    }
  }
  return result;
}

HostMatrix oracle_scale_rows(const HostMatrix& input,
                             const std::vector<double>& factors,
                             std::size_t n) {
  HostMatrix result(n * n, 0.0);
  for (std::size_t column = 0; column < n; ++column)
    for (std::size_t row = 0; row < n; ++row)
      result[row + n * column] = factors[row] * input[row + n * column];
  return result;
}

HostMatrix oracle_scale_cols(const HostMatrix& input,
                             const std::vector<double>& factors,
                             std::size_t n) {
  HostMatrix result(n * n, 0.0);
  for (std::size_t column = 0; column < n; ++column)
    for (std::size_t row = 0; row < n; ++row)
      result[row + n * column] = input[row + n * column] * factors[column];
  return result;
}

HostMatrix oracle_row_permutation(const HostMatrix& input,
                                  const std::vector<int>& permutation,
                                  std::size_t n) {
  HostMatrix result(n * n, 0.0);
  for (std::size_t column = 0; column < n; ++column)
    for (std::size_t row = 0; row < n; ++row)
      result[row + n * column] =
          input[static_cast<std::size_t>(permutation[row]) + n * column];
  return result;
}

HostMatrix oracle_column_permutation(const HostMatrix& input,
                                     const std::vector<int>& permutation,
                                     std::size_t n) {
  HostMatrix result(n * n, 0.0);
  for (std::size_t column = 0; column < n; ++column)
    for (std::size_t row = 0; row < n; ++row)
      result[row + n * column] =
          input[row + n * static_cast<std::size_t>(permutation[column])];
  return result;
}

HostMatrix oracle_swap_rows(HostMatrix input, std::size_t n,
                            std::size_t first, std::size_t second) {
  for (std::size_t column = 0; column < n; ++column)
    std::swap(input[first + n * column], input[second + n * column]);
  return input;
}

HostMatrix oracle_swap_columns(HostMatrix input, std::size_t n,
                               std::size_t first, std::size_t second) {
  for (std::size_t row = 0; row < n; ++row)
    std::swap(input[row + n * first], input[row + n * second]);
  return input;
}

template <typename Real>
std::vector<Real> sentinel_values(std::size_t n) {
  std::vector<Real> values(n * n);
  for (std::size_t index = 0; index < values.size(); ++index) {
    if constexpr (std::is_same_v<Real, double>) {
      values[index] = 9000.0 + static_cast<double>(index);
    } else {
      values[index] = {9000.0 + static_cast<double>(index),
                       index % 2 == 0 ? 0.25 : -0.25};
    }
  }
  return values;
}

template <typename Real, typename Operation>
std::vector<Real> run_twice_with_sentinel(DeviceMatrix<Real>& output,
                                          Operation&& operation,
                                          const std::string& name) {
  const std::vector<Real> sentinel = sentinel_values<Real>(output.rows());
  output.copy_from_host_native(sentinel);
  operation();
  const std::vector<Real> first = output.to_host();
  output.copy_from_host_native(sentinel);
  operation();
  const std::vector<Real> second = output.to_host();
  check_same_bytes(first, second, name + ": repeated output limb bytes");
  return second;
}

template <typename Real, typename Operation>
std::vector<Real> run_twice_in_place(DeviceMatrix<Real>& matrix,
                                     const std::vector<Real>& original,
                                     Operation&& operation,
                                     const std::string& name) {
  matrix.copy_from_host_native(original);
  operation();
  const std::vector<Real> first = matrix.to_host();
  matrix.copy_from_host_native(original);
  operation();
  const std::vector<Real> second = matrix.to_host();
  check_same_bytes(first, second, name + ": repeated output limb bytes");
  return second;
}

template <typename Real, typename Operation>
Real run_twice_value(Operation&& operation, const std::string& name) {
  const Real first = operation();
  const Real second = operation();
  check_real_bits(first, second, name + ": repeated scalar limb bytes");
  return second;
}

template <typename Real>
Pivot<Real> run_twice_pivot(const DeviceMatrix<Real>& matrix,
                            const std::string& name) {
  const Pivot<Real> first = dqmc::gpu::maximum_absolute_pivot(matrix);
  const Pivot<Real> second = dqmc::gpu::maximum_absolute_pivot(matrix);
  check(first.row == second.row && first.column == second.column &&
            first.flat_index == second.flat_index,
        name + ": repeated pivot indices");
  check_real_bits(first.magnitude, second.magnitude,
                  name + ": repeated pivot magnitude limbs");
  return second;
}

template <typename Real>
void check_pivot(const Pivot<Real>& pivot, std::size_t row,
                 std::size_t column, std::size_t flat_index, double magnitude,
                 const std::string& name) {
  check(pivot.row == row && pivot.column == column &&
            pivot.flat_index == flat_index,
        name + ": lowest-flat-index location");
  check_real_bits(pivot.magnitude, dqmc::gpu::real_from_fp64<Real>(magnitude),
                  name + ": magnitude");
}

template <typename Exception, typename Operation>
void expect_throw(Operation&& operation, const std::string& name) {
  try {
    operation();
    check(false, name + ": expected exception was not thrown");
  } catch (const Exception&) {
  } catch (const std::exception& error) {
    check(false, name + ": wrong exception: " + error.what());
  } catch (...) {
    check(false, name + ": wrong non-standard exception");
  }
}

template <typename Real>
void check_nonfinite_pivot_atomicity(const DeviceMatrix<Real>& matrix,
                                     const std::string& name) {
  check(!dqmc::gpu::all_finite(matrix), name + ": finite check rejects input");
  const std::vector<Real> before = matrix.to_host();
  Pivot<Real> result;
  result.row = 71;
  result.column = 72;
  result.flat_index = 73;
  result.magnitude = sentinel_values<Real>(1).front();
  const Real original_magnitude = result.magnitude;
  expect_throw<dqmc::gpu::NonFinitePivotError>(
      [&] { dqmc::gpu::maximum_absolute_pivot(matrix, result); },
      name + ": pivot rejection");
  check(result.row == 71 && result.column == 72 && result.flat_index == 73,
        name + ": failed pivot preserves result indices");
  check_real_bits(result.magnitude, original_magnitude,
                  name + ": failed pivot preserves result magnitude");
  check_same_bytes(before, matrix.to_host(),
                   name + ": failed pivot preserves input bytes");
}

template <typename Real>
void test_move_only(const HostMatrix& host, std::size_t n,
                    const std::string& label) {
  static_assert(!std::is_copy_constructible_v<DeviceMatrix<Real>>);
  static_assert(!std::is_copy_assignable_v<DeviceMatrix<Real>>);
  static_assert(std::is_move_constructible_v<DeviceMatrix<Real>>);
  static_assert(std::is_move_assignable_v<DeviceMatrix<Real>>);
  static_assert(!std::is_copy_constructible_v<DeviceVector<Real>>);
  static_assert(!std::is_copy_assignable_v<DeviceVector<Real>>);

  auto source = DeviceMatrix<Real>::from_host(n, host);
  const std::vector<Real> expected = source.to_host();
  DeviceMatrix<Real> moved(std::move(source));
  check(source.rows() == 0 && source.columns() == 0 && source.data() == nullptr,
        label + ": move constructor empties source");
  check_same_bytes(moved.to_host(), expected, label + ": move constructor data");
  DeviceMatrix<Real> assigned(1);
  assigned = std::move(moved);
  check(moved.rows() == 0 && moved.columns() == 0 && moved.data() == nullptr,
        label + ": move assignment empties source");
  check_same_bytes(assigned.to_host(), expected, label + ": move assignment data");
}

template <typename Real>
void test_dense_type(const std::string& label) {
  constexpr std::size_t n = 3;
  const HostMatrix a_host = matrix_from_rows({
      {1.0, 2.0, 3.0},
      {0.0, 4.0, 5.0},
      {6.0, 0.0, 7.0},
  });
  const HostMatrix b_host = matrix_from_rows({
      {2.0, 0.0, 1.0},
      {1.0, 3.0, 0.0},
      {0.0, 2.0, 4.0},
  });
  const HostMatrix ab_expected = oracle_matmul(a_host, b_host, n);
  const HostMatrix ba_expected = oracle_matmul(b_host, a_host, n);
  check(ab_expected != ba_expected, label + ": oracle matrices do not commute");
  check(a_host != matrix_from_rows({
                       {1.0, 0.0, 6.0},
                       {2.0, 4.0, 0.0},
                       {3.0, 5.0, 7.0},
                   }),
        label + ": oracle matrix is nonsymmetric");

  auto a = DeviceMatrix<Real>::from_host(n, a_host);
  auto b = DeviceMatrix<Real>::from_host(n, b_host);
  check(a.rows() == n && a.columns() == n && a.size() == n * n &&
            a.data() != nullptr,
        label + ": owning matrix shape and device pointer");
  const std::vector<Real> a_native = a.to_host();
  expect_matrix<Real>(a_native, a_host, label + ": FP64 upload conversion");
  if constexpr (std::is_same_v<Real, DoubleDouble>) {
    for (std::size_t index = 0; index < a_native.size(); ++index) {
      check_real_bits(a_native[index].hi, a_host[index],
                      label + ": DD high limb is the FP64 input");
      check_real_bits(a_native[index].lo, 0.0,
                      label + ": DD low limb is zero after one conversion");
    }
  }
  check(dqmc::gpu::all_finite(a), label + ": finite input accepted");

  const HostMatrix identity_host = diagonal_matrix({1.0, 1.0, 1.0});
  const auto identity = DeviceMatrix<Real>::identity(n);
  expect_matrix<Real>(identity.to_host(), identity_host, label + ": identity");
  DeviceMatrix<Real> scratch(n);
  const std::vector<Real> identity_reused = run_twice_in_place(
      scratch, sentinel_values<Real>(n), [&] { dqmc::gpu::set_identity(scratch); },
      label + ": set_identity");
  expect_matrix<Real>(identity_reused, identity_host, label + ": set_identity");

  const std::vector<Real> added = run_twice_with_sentinel(
      scratch, [&] { dqmc::gpu::add(a, b, scratch); }, label + ": add");
  expect_matrix<Real>(added, oracle_add(a_host, b_host), label + ": add oracle");

  const std::vector<Real> ab = run_twice_with_sentinel(
      scratch, [&] { dqmc::gpu::matmul(a, b, scratch); }, label + ": A*B");
  expect_matrix<Real>(ab, ab_expected, label + ": A*B oracle");
  const std::vector<Real> ba = run_twice_with_sentinel(
      scratch, [&] { dqmc::gpu::matmul(b, a, scratch); }, label + ": B*A");
  expect_matrix<Real>(ba, ba_expected, label + ": B*A oracle");
  const std::vector<Real> transpose_left = run_twice_with_sentinel(
      scratch, [&] { dqmc::gpu::matmul(a, b, scratch, true); },
      label + ": transpose(A)*B");
  expect_matrix<Real>(transpose_left, oracle_matmul(a_host, b_host, n, true),
                      label + ": transpose-left oracle");

  const std::vector<double> diagonal{2.0, 3.0, 5.0};
  const HostMatrix d_host = diagonal_matrix(diagonal);
  const HostMatrix da_expected = oracle_scale_rows(a_host, diagonal, n);
  const HostMatrix ad_expected = oracle_scale_cols(a_host, diagonal, n);
  check(da_expected != ad_expected, label + ": D*A and A*D differ in oracle");
  auto d = DeviceVector<Real>::from_host(diagonal);
  const auto d_matrix = DeviceMatrix<Real>::from_host(n, d_host);

  const std::vector<Real> scaled_rows = run_twice_with_sentinel(
      scratch, [&] { dqmc::gpu::scale_rows(a, d, scratch); },
      label + ": D*A row scaling");
  expect_matrix<Real>(scaled_rows, da_expected, label + ": D*A oracle");
  const std::vector<Real> scaled_cols = run_twice_with_sentinel(
      scratch, [&] { dqmc::gpu::scale_cols(a, d, scratch); },
      label + ": A*D column scaling");
  expect_matrix<Real>(scaled_cols, ad_expected, label + ": A*D oracle");
  const std::vector<Real> explicit_da = run_twice_with_sentinel(
      scratch, [&] { dqmc::gpu::matmul(d_matrix, a, scratch); },
      label + ": explicit D*A");
  expect_matrix<Real>(explicit_da, da_expected, label + ": explicit D*A oracle");
  check_same_bytes(explicit_da, scaled_rows,
                   label + ": row scaling equals explicit D*A");
  const std::vector<Real> explicit_ad = run_twice_with_sentinel(
      scratch, [&] { dqmc::gpu::matmul(a, d_matrix, scratch); },
      label + ": explicit A*D");
  expect_matrix<Real>(explicit_ad, ad_expected, label + ": explicit A*D oracle");
  check_same_bytes(explicit_ad, scaled_cols,
                   label + ": column scaling equals explicit A*D");

  const std::vector<int> row_permutation{1, 2, 0};
  const std::vector<int> column_permutation{2, 0, 1};
  const std::vector<Real> permuted_rows = run_twice_with_sentinel(
      scratch,
      [&] { dqmc::gpu::apply_row_permutation(a, row_permutation, scratch); },
      label + ": row permutation");
  expect_matrix<Real>(permuted_rows,
                      oracle_row_permutation(a_host, row_permutation, n),
                      label + ": row permutation gather oracle");
  const std::vector<Real> permuted_columns = run_twice_with_sentinel(
      scratch,
      [&] {
        dqmc::gpu::apply_column_permutation(a, column_permutation, scratch);
      },
      label + ": column permutation");
  expect_matrix<Real>(
      permuted_columns,
      oracle_column_permutation(a_host, column_permutation, n),
      label + ": column permutation gather oracle");

  DeviceMatrix<Real> swapped(n);
  const std::vector<Real> row_swapped = run_twice_in_place(
      swapped, a_native, [&] { dqmc::gpu::swap_rows(swapped, 0, 2); },
      label + ": row swap");
  expect_matrix<Real>(row_swapped, oracle_swap_rows(a_host, n, 0, 2),
                      label + ": exact row swap");
  const std::vector<Real> column_swapped = run_twice_in_place(
      swapped, a_native, [&] { dqmc::gpu::swap_columns(swapped, 1, 2); },
      label + ": column swap");
  expect_matrix<Real>(column_swapped, oracle_swap_columns(a_host, n, 1, 2),
                      label + ": exact column swap");

  const Real a_sum_squares = run_twice_value<Real>(
      [&] { return dqmc::gpu::sum_of_squares(a); }, label + ": sum of squares");
  check_real_bits(a_sum_squares, dqmc::gpu::real_from_fp64<Real>(140.0),
                  label + ": analytic sum of squares");
  const HostMatrix norm_host = matrix_from_rows({
      {3.0, 0.0, 0.0},
      {4.0, 0.0, 0.0},
      {0.0, 0.0, 0.0},
  });
  const auto norm_matrix = DeviceMatrix<Real>::from_host(n, norm_host);
  const Real norm_sum = run_twice_value<Real>(
      [&] { return dqmc::gpu::sum_of_squares(norm_matrix); },
      label + ": norm-matrix sum");
  check_real_bits(norm_sum, dqmc::gpu::real_from_fp64<Real>(25.0),
                  label + ": norm-matrix analytic sum");
  const Real norm = run_twice_value<Real>(
      [&] { return dqmc::gpu::frobenius_norm(norm_matrix); },
      label + ": Frobenius norm");
  check_real_bits(norm, dqmc::gpu::real_from_fp64<Real>(5.0),
                  label + ": analytic Frobenius norm");

  HostMatrix association_host(n * n, 0.0);
  association_host[0] = 1.0;
  for (std::size_t index = 1; index < association_host.size(); ++index)
    association_host[index] = std::ldexp(1.0, -27);
  const auto association = DeviceMatrix<Real>::from_host(n, association_host);
  const Real associated = run_twice_value<Real>(
      [&] { return dqmc::gpu::sum_of_squares(association); },
      label + ": fixed-association scaled sum");
  const Real associated_expected = [&] {
    if constexpr (std::is_same_v<Real, double>) {
      return 1.0;
    } else {
      return dqmc::gpu::from_fp64(1.0 + std::ldexp(1.0, -51));
    }
  }();
  check_real_bits(associated, associated_expected,
                  label + ": flat-order sum differs from reassociated sum");

  const double two_100 = std::ldexp(1.0, 100);
  HostMatrix cancellation_a(n * n, 0.0);
  cancellation_a[0] = two_100;
  cancellation_a[n] = 1.0;
  cancellation_a[2 * n] = -two_100;
  HostMatrix cancellation_b(n * n, 0.0);
  cancellation_b[0] = 1.0;
  cancellation_b[1] = 1.0;
  cancellation_b[2] = 1.0;
  const auto cancellation_left =
      DeviceMatrix<Real>::from_host(n, cancellation_a);
  const auto cancellation_right =
      DeviceMatrix<Real>::from_host(n, cancellation_b);
  const std::vector<Real> cancelled = run_twice_with_sentinel(
      scratch,
      [&] { dqmc::gpu::matmul(cancellation_left, cancellation_right, scratch); },
      label + ": fixed-order cancellation");
  HostMatrix cancellation_expected(n * n, 0.0);
  if constexpr (std::is_same_v<Real, DoubleDouble>)
    cancellation_expected[0] = 1.0;
  expect_matrix<Real>(cancelled, cancellation_expected,
                      label + ": left-associated cancellation oracle");

  DeviceMatrix<Real> scratch_one(1);
  const auto wide_left = DeviceMatrix<Real>::from_host(1, {two_100});
  const auto wide_right = DeviceMatrix<Real>::from_host(1, {1.0});
  const std::vector<Real> wide_sum = run_twice_with_sentinel(
      scratch_one, [&] { dqmc::gpu::add(wide_left, wide_right, scratch_one); },
      label + ": native-limb addition");
  if constexpr (std::is_same_v<Real, double>) {
    check_real_bits(wide_sum.front(), two_100,
                    label + ": FP64 cancellation discards one");
  } else {
    check_real_bits(wide_sum.front(), DoubleDouble{two_100, 1.0},
                    label + ": DD addition retains the low limb");
  }

  const double next_one = from_bits(0x3ff0000000000001ULL);
  const auto next_one_left = DeviceMatrix<Real>::from_host(1, {next_one});
  const auto next_one_right = DeviceMatrix<Real>::from_host(1, {next_one});
  const std::vector<Real> squared_next_one = run_twice_with_sentinel(
      scratch_one,
      [&] { dqmc::gpu::matmul(next_one_left, next_one_right, scratch_one); },
      label + ": exact nonzero-low-limb product");
  if constexpr (std::is_same_v<Real, double>) {
    check_real_bits(squared_next_one.front(), from_bits(0x3ff0000000000002ULL),
                    label + ": FP64 rounded product");
  } else {
    const DoubleDouble expected{from_bits(0x3ff0000000000002ULL),
                                from_bits(0x3970000000000000ULL)};
    check_real_bits(squared_next_one.front(), expected,
                    label + ": DD product checks both limbs");
  }

  const Pivot<Real> base_pivot = run_twice_pivot(a, label + ": base pivot");
  check_pivot(base_pivot, 2, 2, 8, 7.0, label + ": base pivot");
  HostMatrix tie_host(n * n, 0.0);
  tie_host[2] = 9.0;
  tie_host[3] = -9.0;
  tie_host[7] = 9.0;
  const auto tie_matrix = DeviceMatrix<Real>::from_host(n, tie_host);
  const Pivot<Real> tie_pivot = run_twice_pivot(tie_matrix, label + ": pivot tie");
  check_pivot(tie_pivot, 2, 0, 2, 9.0, label + ": pivot tie");

  const HostMatrix elimination_host = matrix_from_rows({
      {1.0, 1.0, 1.0},
      {2.0, 5.0, 3.0},
      {3.0, 1.0, 6.0},
  });
  HostMatrix elimination_operator = diagonal_matrix({1.0, 1.0, 1.0});
  elimination_operator[1] = -2.0;
  elimination_operator[2] = -3.0;
  const auto elimination_input =
      DeviceMatrix<Real>::from_host(n, elimination_host);
  const Pivot<Real> before_elimination =
      run_twice_pivot(elimination_input, label + ": pre-update pivot");
  check_pivot(before_elimination, 2, 2, 8, 6.0,
              label + ": pre-update unique pivot");
  const auto elimination =
      DeviceMatrix<Real>::from_host(n, elimination_operator);
  const std::vector<Real> updated = run_twice_with_sentinel(
      scratch, [&] { dqmc::gpu::matmul(elimination, elimination_input, scratch); },
      label + ": elimination-like update");
  expect_matrix<Real>(updated,
                      oracle_matmul(elimination_operator, elimination_host, n),
                      label + ": elimination-like update oracle");
  const Pivot<Real> after_elimination =
      run_twice_pivot(scratch, label + ": post-update pivot tie");
  check_pivot(after_elimination, 1, 1, 4, 3.0,
              label + ": post-update lowest flat tie");

  HostMatrix nan_host = a_host;
  nan_host[5] = from_bits(0x7ff8000000000042ULL);
  const auto nan_matrix = DeviceMatrix<Real>::from_host(n, nan_host);
  check_nonfinite_pivot_atomicity(nan_matrix, label + ": NaN");
  HostMatrix inf_host = a_host;
  inf_host[0] = -std::numeric_limits<double>::infinity();
  const auto inf_matrix = DeviceMatrix<Real>::from_host(n, inf_host);
  check_nonfinite_pivot_atomicity(inf_matrix, label + ": infinity");
  if constexpr (std::is_same_v<Real, DoubleDouble>) {
    std::vector<DoubleDouble> malformed = a_native;
    malformed[4].lo = from_bits(0x7ff8000000000084ULL);
    const auto malformed_matrix =
        DeviceMatrix<DoubleDouble>::from_host_native(n, malformed);
    check_nonfinite_pivot_atomicity(malformed_matrix,
                                    label + ": NaN in DD low limb");
  }

  expect_throw<dqmc::gpu::MatrixShapeError>(
      [] { const DeviceMatrix<Real> invalid(0); }, label + ": reject zero size");
  expect_throw<dqmc::gpu::MatrixShapeError>(
      [] { const DeviceMatrix<Real> invalid(2, 3); },
      label + ": reject rectangular shape");
  expect_throw<dqmc::gpu::MatrixShapeError>(
      [&] { const auto invalid = DeviceMatrix<Real>::from_host(n, HostMatrix(8)); },
      label + ": reject host element-count mismatch");

  DeviceMatrix<Real> wrong_shape(n + 1);
  wrong_shape.copy_from_host_native(sentinel_values<Real>(n + 1));
  const std::vector<Real> wrong_shape_before = wrong_shape.to_host();
  expect_throw<dqmc::gpu::MatrixShapeError>(
      [&] { dqmc::gpu::add(a, b, wrong_shape); },
      label + ": reject mismatched output shape");
  check_same_bytes(wrong_shape_before, wrong_shape.to_host(),
                   label + ": invalid-shape failure is output atomic");

  scratch.copy_from_host_native(sentinel_values<Real>(n));
  std::vector<Real> scratch_before = scratch.to_host();
  expect_throw<dqmc::gpu::MatrixShapeError>(
      [&] { scratch.copy_from_host_native(std::vector<Real>(n * n - 1)); },
      label + ": reject invalid native upload shape");
  check_same_bytes(scratch_before, scratch.to_host(),
                   label + ": invalid upload preserves scratch bytes");

  auto short_factors = DeviceVector<Real>::from_host({1.0, 1.0});
  expect_throw<dqmc::gpu::MatrixShapeError>(
      [&] { dqmc::gpu::scale_rows(a, short_factors, scratch); },
      label + ": reject row-factor shape mismatch");
  check_same_bytes(scratch_before, scratch.to_host(),
                   label + ": invalid scaling preserves scratch bytes");
  expect_throw<dqmc::gpu::PermutationError>(
      [&] { dqmc::gpu::apply_row_permutation(a, {0, 0, 1}, scratch); },
      label + ": reject non-bijective permutation");
  check_same_bytes(scratch_before, scratch.to_host(),
                   label + ": invalid permutation preserves scratch bytes");

  const std::vector<Real> a_before_invalid = a.to_host();
  expect_throw<dqmc::gpu::MatrixShapeError>(
      [&] { dqmc::gpu::matmul(a, b, a); }, label + ": reject aliased matmul");
  check_same_bytes(a_before_invalid, a.to_host(),
                   label + ": aliased matmul preserves input bytes");
  expect_throw<dqmc::gpu::MatrixShapeError>(
      [&] { dqmc::gpu::swap_rows(a, 0, n); }, label + ": reject invalid swap");
  check_same_bytes(a_before_invalid, a.to_host(),
                   label + ": invalid swap preserves matrix bytes");

  test_move_only<Real>(a_host, n, label);
}

}  // namespace

int main() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  check(status == cudaSuccess,
        status == cudaSuccess
            ? "CUDA device count"
            : std::string("CUDA device count: ") + cudaGetErrorString(status));
  check(device_count > 0, "a CUDA device is required for matrix tests");

  if (status == cudaSuccess && device_count > 0) {
    try {
      test_dense_type<double>("FP64");
    } catch (const std::exception& error) {
      check(false, std::string("FP64 unexpected exception: ") + error.what());
    }
    try {
      test_dense_type<DoubleDouble>("DD");
    } catch (const std::exception& error) {
      check(false, std::string("DD unexpected exception: ") + error.what());
    }
  }

  if (failures == 0) {
    std::cout << "all GPU dense matrix tests passed\n";
    return EXIT_SUCCESS;
  }
  std::cout << failures << " GPU dense matrix tests failed\n";
  return EXIT_FAILURE;
}
