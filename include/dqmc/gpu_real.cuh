#pragma once

#include <cmath>
#include <limits>
#include <type_traits>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define DQMC_GPU_HD __host__ __device__ inline
#else
#define DQMC_GPU_HD inline
#endif

namespace dqmc::gpu {

struct alignas(16) DoubleDouble {
  double hi;
  double lo;
};

namespace detail {

DQMC_GPU_HD double fp64_add(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dadd_rn(a, b);
#else
  const double result = a + b;
  return result;
#endif
}

DQMC_GPU_HD double fp64_sub(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dsub_rn(a, b);
#else
  const double result = a - b;
  return result;
#endif
}

DQMC_GPU_HD double fp64_mul(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  const double result = a * b;
  return result;
#endif
}

DQMC_GPU_HD double fp64_div(double a, double b) {
#ifdef __CUDA_ARCH__
  return __ddiv_rn(a, b);
#else
  const double result = a / b;
  return result;
#endif
}

DQMC_GPU_HD double fp64_sqrt(double a) {
#ifdef __CUDA_ARCH__
  return __dsqrt_rn(a);
#else
  const double result = std::sqrt(a);
  return result;
#endif
}

DQMC_GPU_HD double fp64_fma(double a, double b, double c) {
#ifdef __CUDA_ARCH__
  return __fma_rn(a, b, c);
#else
  const double result = std::fma(a, b, c);
  return result;
#endif
}

DQMC_GPU_HD double fp64_abs(double a) {
#ifdef __CUDA_ARCH__
  return ::fabs(a);
#else
  const double result = std::fabs(a);
  return result;
#endif
}

DQMC_GPU_HD bool fp64_signbit(double a) {
#ifdef __CUDA_ARCH__
  return ::signbit(a) != 0;
#else
  return std::signbit(a);
#endif
}

DQMC_GPU_HD bool fp64_isnan(double a) {
#ifdef __CUDA_ARCH__
  return ::isnan(a) != 0;
#else
  return std::isnan(a);
#endif
}

DQMC_GPU_HD bool fp64_isinf(double a) {
#ifdef __CUDA_ARCH__
  return ::isinf(a) != 0;
#else
  return std::isinf(a);
#endif
}

DQMC_GPU_HD bool fp64_isfinite(double a) {
#ifdef __CUDA_ARCH__
  return ::isfinite(a) != 0;
#else
  return std::isfinite(a);
#endif
}

DQMC_GPU_HD double fp64_quiet_nan() {
#ifdef __CUDA_ARCH__
  return __longlong_as_double(0x7ff8000000000000LL);
#else
  return std::numeric_limits<double>::quiet_NaN();
#endif
}

DQMC_GPU_HD double fp64_infinity(bool negative) {
#ifdef __CUDA_ARCH__
  return __longlong_as_double(negative ? 0xfff0000000000000LL
                                       : 0x7ff0000000000000LL);
#else
  const double result = std::numeric_limits<double>::infinity();
  return negative ? -result : result;
#endif
}

DQMC_GPU_HD double fp64_max() {
#ifdef __CUDA_ARCH__
  return __longlong_as_double(0x7fefffffffffffffLL);
#else
  return std::numeric_limits<double>::max();
#endif
}

}  // namespace detail

DQMC_GPU_HD bool isnan(double a) { return detail::fp64_isnan(a); }
DQMC_GPU_HD bool isinf(double a) { return detail::fp64_isinf(a); }
DQMC_GPU_HD bool isfinite(double a) { return detail::fp64_isfinite(a); }

DQMC_GPU_HD DoubleDouble canonical_nan() {
  return {detail::fp64_quiet_nan(), 0.0};
}

DQMC_GPU_HD DoubleDouble infinity(bool negative = false) {
  return {detail::fp64_infinity(negative), 0.0};
}

DQMC_GPU_HD DoubleDouble zero(bool negative = false) {
  return {negative ? -0.0 : 0.0, 0.0};
}

DQMC_GPU_HD bool isnan(const DoubleDouble& a) {
  return isnan(a.hi) || isnan(a.lo);
}

DQMC_GPU_HD bool isinf(const DoubleDouble& a) {
  return !isnan(a) && (isinf(a.hi) || isinf(a.lo));
}

DQMC_GPU_HD bool isfinite(const DoubleDouble& a) {
  return isfinite(a.hi) && isfinite(a.lo);
}

namespace detail {

DQMC_GPU_HD DoubleDouble nonfinite_pair(double a) {
  if (isnan(a)) return canonical_nan();
  return infinity(fp64_signbit(a));
}

DQMC_GPU_HD DoubleDouble error_pair(double hi, double lo) {
  if (hi == 0.0 && lo != 0.0) return {lo, 0.0};
  if (lo == 0.0) return {hi, 0.0};
  return {hi, lo};
}

DQMC_GPU_HD bool is_zero(const DoubleDouble& a) {
  return a.hi == 0.0 && a.lo == 0.0;
}

DQMC_GPU_HD bool is_negative(const DoubleDouble& a) {
  return fp64_signbit(a.hi) ||
         (a.hi == 0.0 && fp64_signbit(a.lo));
}

}  // namespace detail

DQMC_GPU_HD DoubleDouble TwoSum(double a, double b) {
  const double s = detail::fp64_add(a, b);
  if (!isfinite(s)) return detail::nonfinite_pair(s);
  const double bb = detail::fp64_sub(s, a);
  const double a_err = detail::fp64_sub(a, detail::fp64_sub(s, bb));
  const double b_err = detail::fp64_sub(b, bb);
  const double e = detail::fp64_add(a_err, b_err);
  return detail::error_pair(s, e);
}

DQMC_GPU_HD DoubleDouble QuickTwoSum(double a, double b) {
  const double s = detail::fp64_add(a, b);
  if (!isfinite(s)) return detail::nonfinite_pair(s);
  const double e = detail::fp64_sub(b, detail::fp64_sub(s, a));
  return detail::error_pair(s, e);
}

DQMC_GPU_HD DoubleDouble TwoProd(double a, double b) {
  const double p = detail::fp64_mul(a, b);
  if (!isfinite(p)) return detail::nonfinite_pair(p);
  const double e = detail::fp64_fma(a, b, -p);
  return detail::error_pair(p, e);
}

DQMC_GPU_HD DoubleDouble from_fp64(double a) {
  if (!isfinite(a)) return detail::nonfinite_pair(a);
  return {a, 0.0};
}

DQMC_GPU_HD DoubleDouble make_double_double(double hi, double lo) {
  return TwoSum(hi, lo);
}

DQMC_GPU_HD double to_fp64(double a) { return a; }
DQMC_GPU_HD double to_fp64(const DoubleDouble& a) { return a.hi; }

template <typename Real>
DQMC_GPU_HD Real real_from_fp64(double a) {
  static_assert(std::is_same_v<Real, double> ||
                std::is_same_v<Real, DoubleDouble>);
  if constexpr (std::is_same_v<Real, double>) {
    return a;
  } else {
    return from_fp64(a);
  }
}

DQMC_GPU_HD double real_add(double a, double b) {
  return detail::fp64_add(a, b);
}

DQMC_GPU_HD double real_sub(double a, double b) {
  return detail::fp64_sub(a, b);
}

DQMC_GPU_HD double real_mul(double a, double b) {
  return detail::fp64_mul(a, b);
}

DQMC_GPU_HD double real_div(double a, double b) {
  return detail::fp64_div(a, b);
}

DQMC_GPU_HD double real_sqrt(double a) { return detail::fp64_sqrt(a); }

DQMC_GPU_HD double real_fma(double a, double b, double c) {
  return detail::fp64_fma(a, b, c);
}

DQMC_GPU_HD double real_abs(double a) { return detail::fp64_abs(a); }
DQMC_GPU_HD double real_neg(double a) { return -a; }

DQMC_GPU_HD DoubleDouble real_neg(const DoubleDouble& a) {
  if (isnan(a)) return canonical_nan();
  if (isinf(a)) return infinity(!detail::is_negative(a));
  if (detail::is_zero(a)) return zero(!detail::fp64_signbit(a.hi));
  return {-a.hi, a.lo == 0.0 ? 0.0 : -a.lo};
}

DQMC_GPU_HD DoubleDouble real_abs(const DoubleDouble& a) {
  if (isnan(a)) return canonical_nan();
  if (detail::is_zero(a)) return zero();
  if (detail::is_negative(a)) return real_neg(a);
  if (isinf(a)) return infinity();
  return {a.hi, a.lo == 0.0 ? 0.0 : a.lo};
}

namespace detail {

DQMC_GPU_HD DoubleDouble add_finite_core(const DoubleDouble& a,
                                         const DoubleDouble& b) {
  DoubleDouble s = TwoSum(a.hi, b.hi);
  const DoubleDouble t = TwoSum(a.lo, b.lo);
  s.lo = fp64_add(s.lo, t.hi);
  s = QuickTwoSum(s.hi, s.lo);
  s.lo = fp64_add(s.lo, t.lo);
  return QuickTwoSum(s.hi, s.lo);
}

DQMC_GPU_HD DoubleDouble halve_finite(const DoubleDouble& a) {
  return {fp64_mul(a.hi, 0.5), fp64_mul(a.lo, 0.5)};
}

DQMC_GPU_HD DoubleDouble double_finite(const DoubleDouble& a) {
  const double hi = fp64_mul(a.hi, 2.0);
  if (isfinite(hi)) {
    const double lo = fp64_mul(a.lo, 2.0);
    return TwoSum(hi, lo);
  }

  const double capped = fp64_signbit(a.hi) ? -fp64_max() : fp64_max();
  const double capped_half = fp64_mul(capped, 0.5);
  DoubleDouble residual =
      add_finite_core(a, from_fp64(-capped_half));
  residual.hi = fp64_mul(residual.hi, 2.0);
  residual.lo = fp64_mul(residual.lo, 2.0);
  return add_finite_core(from_fp64(capped), residual);
}

DQMC_GPU_HD DoubleDouble multiply_finite_core(const DoubleDouble& a,
                                              const DoubleDouble& b) {
  DoubleDouble product = TwoProd(a.hi, b.hi);
  const double cross_a = fp64_mul(a.hi, b.lo);
  const double cross_b = fp64_mul(a.lo, b.hi);
  const double cross = fp64_add(cross_a, cross_b);
  const double residual = fp64_add(product.lo, cross);
  return QuickTwoSum(product.hi, residual);
}

}  // namespace detail

DQMC_GPU_HD DoubleDouble real_add(const DoubleDouble& a,
                                  const DoubleDouble& b) {
  if (isnan(a) || isnan(b)) return canonical_nan();
  if (isinf(a) || isinf(b)) {
    if (isinf(a) && isinf(b) &&
        detail::is_negative(a) != detail::is_negative(b)) {
      return canonical_nan();
    }
    return infinity(detail::is_negative(isinf(a) ? a : b));
  }
  if (detail::is_zero(a) && detail::is_zero(b)) {
    return zero(detail::fp64_signbit(a.hi) &&
                detail::fp64_signbit(b.hi));
  }
  if (detail::is_zero(a)) return b;
  if (detail::is_zero(b)) return a;

  const DoubleDouble sum = detail::add_finite_core(a, b);
  if (isfinite(sum)) return sum;
  const DoubleDouble half = detail::add_finite_core(
      detail::halve_finite(a), detail::halve_finite(b));
  if (!isfinite(half)) return half;
  return detail::double_finite(half);
}

DQMC_GPU_HD DoubleDouble real_sub(const DoubleDouble& a,
                                  const DoubleDouble& b) {
  return real_add(a, real_neg(b));
}

DQMC_GPU_HD DoubleDouble real_mul(const DoubleDouble& a,
                                  const DoubleDouble& b) {
  if (isnan(a) || isnan(b)) return canonical_nan();
  const bool negative =
      detail::is_negative(a) != detail::is_negative(b);
  if (isinf(a) || isinf(b)) {
    if ((isinf(a) && detail::is_zero(b)) ||
        (isinf(b) && detail::is_zero(a))) {
      return canonical_nan();
    }
    return infinity(negative);
  }
  if (detail::is_zero(a) || detail::is_zero(b)) return zero(negative);

  DoubleDouble product = detail::multiply_finite_core(a, b);
  if (!isfinite(product)) {
    product = detail::multiply_finite_core(detail::halve_finite(a),
                                           detail::halve_finite(b));
    if (isnan(product)) return canonical_nan();
    if (isinf(product)) return infinity(negative);
    product = detail::double_finite(product);
    if (isnan(product)) return canonical_nan();
    if (isinf(product)) return infinity(negative);
    product = detail::double_finite(product);
    if (isnan(product)) return canonical_nan();
    if (isinf(product)) return infinity(negative);
  }
  if (detail::is_zero(product)) return zero(negative);
  return product;
}

DQMC_GPU_HD DoubleDouble mul_dd_fp64(const DoubleDouble& a, double b) {
  if (!isfinite(a) || !isfinite(b) || detail::is_zero(a) || b == 0.0) {
    return real_mul(a, from_fp64(b));
  }
  DoubleDouble product = TwoProd(a.hi, b);
  if (isinf(product)) return real_mul(a, from_fp64(b));
  const double cross = detail::fp64_mul(a.lo, b);
  const double residual = detail::fp64_add(product.lo, cross);
  product = QuickTwoSum(product.hi, residual);
  if (!isfinite(product)) return real_mul(a, from_fp64(b));
  const bool negative = detail::is_negative(a) != detail::fp64_signbit(b);
  if (detail::is_zero(product)) return zero(negative);
  return product;
}

DQMC_GPU_HD DoubleDouble real_div(const DoubleDouble& a,
                                  const DoubleDouble& b) {
  if (isnan(a) || isnan(b)) return canonical_nan();
  const bool negative =
      detail::is_negative(a) != detail::is_negative(b);
  if (isinf(a) && isinf(b)) return canonical_nan();
  if (isinf(a)) return infinity(negative);
  if (isinf(b)) return zero(negative);
  if (detail::is_zero(b)) {
    if (detail::is_zero(a)) return canonical_nan();
    return infinity(negative);
  }
  if (detail::is_zero(a)) return zero(negative);

  const double q1 = detail::fp64_div(a.hi, b.hi);
  if (!isfinite(q1)) return detail::nonfinite_pair(q1);
  DoubleDouble r = real_sub(a, mul_dd_fp64(b, q1));
  const double q2 = detail::fp64_div(r.hi, b.hi);
  if (!isfinite(q2)) return detail::nonfinite_pair(q2);
  r = real_sub(r, mul_dd_fp64(b, q2));
  const double q3 = detail::fp64_div(r.hi, b.hi);
  if (!isfinite(q3)) return detail::nonfinite_pair(q3);
  const DoubleDouble quotient = real_add(QuickTwoSum(q1, q2), from_fp64(q3));
  if (detail::is_zero(quotient)) return zero(negative);
  return quotient;
}

DQMC_GPU_HD DoubleDouble real_sqrt(const DoubleDouble& a) {
  if (isnan(a)) return canonical_nan();
  if (detail::is_zero(a)) return zero(detail::fp64_signbit(a.hi));
  if (detail::is_negative(a)) return canonical_nan();
  if (isinf(a)) return infinity();

  const double root = detail::fp64_sqrt(a.hi);
  const double x = detail::fp64_div(1.0, root);
  const double ax = detail::fp64_mul(a.hi, x);
  const DoubleDouble ax_dd = from_fp64(ax);
  const DoubleDouble square = real_mul(ax_dd, ax_dd);
  const DoubleDouble r = real_sub(a, square);
  const double half_x = detail::fp64_mul(x, 0.5);
  const double correction = detail::fp64_mul(r.hi, half_x);
  return TwoSum(ax, correction);
}

DQMC_GPU_HD DoubleDouble real_fma(const DoubleDouble& a,
                                  const DoubleDouble& b,
                                  const DoubleDouble& c) {
  const DoubleDouble product = real_mul(a, b);
  return real_add(product, c);
}

DQMC_GPU_HD bool real_eq(double a, double b) { return a == b; }
DQMC_GPU_HD bool real_ne(double a, double b) { return a != b; }
DQMC_GPU_HD bool real_lt(double a, double b) { return a < b; }
DQMC_GPU_HD bool real_le(double a, double b) { return a <= b; }
DQMC_GPU_HD bool real_gt(double a, double b) { return a > b; }
DQMC_GPU_HD bool real_ge(double a, double b) { return a >= b; }

DQMC_GPU_HD bool real_eq(const DoubleDouble& a, const DoubleDouble& b) {
  if (isnan(a) || isnan(b)) return false;
  return a.hi == b.hi && a.lo == b.lo;
}

DQMC_GPU_HD bool real_ne(const DoubleDouble& a, const DoubleDouble& b) {
  return !real_eq(a, b);
}

DQMC_GPU_HD bool real_lt(const DoubleDouble& a, const DoubleDouble& b) {
  if (isnan(a) || isnan(b)) return false;
  return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

DQMC_GPU_HD bool real_le(const DoubleDouble& a, const DoubleDouble& b) {
  if (isnan(a) || isnan(b)) return false;
  return a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo);
}

DQMC_GPU_HD bool real_gt(const DoubleDouble& a, const DoubleDouble& b) {
  if (isnan(a) || isnan(b)) return false;
  return a.hi > b.hi || (a.hi == b.hi && a.lo > b.lo);
}

DQMC_GPU_HD bool real_ge(const DoubleDouble& a, const DoubleDouble& b) {
  if (isnan(a) || isnan(b)) return false;
  return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
}

}  // namespace dqmc::gpu

#undef DQMC_GPU_HD
