#include "dqmc/gpu_real.cuh"

#include <cuda_runtime.h>

#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using dqmc::gpu::DoubleDouble;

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

std::string hex_bits(double value) {
  std::ostringstream out;
  out << "0x" << std::hex << std::setw(16) << std::setfill('0') << bits(value);
  return out.str();
}

std::string hex_bits(const DoubleDouble& value) {
  return "{" + hex_bits(value.hi) + "," + hex_bits(value.lo) + "}";
}

void check_dd_bits(const DoubleDouble& actual, std::uint64_t hi,
                   std::uint64_t lo, const std::string& name) {
  check(bits(actual.hi) == hi && bits(actual.lo) == lo,
        name + ": actual=" + hex_bits(actual) + " expected={" +
            hex_bits(from_bits(hi)) + "," + hex_bits(from_bits(lo)) + "}");
}

struct Case {
  double x;
  double y;
  double z;
  DoubleDouble a;
  DoubleDouble b;
  DoubleDouble c;
};

struct Output {
  DoubleDouble constructed;
  DoubleDouble two_sum;
  DoubleDouble quick_two_sum;
  DoubleDouble two_prod;
  DoubleDouble add;
  DoubleDouble sub;
  DoubleDouble mul;
  DoubleDouble mixed_mul;
  DoubleDouble div;
  DoubleDouble sqrt;
  DoubleDouble fma;
  DoubleDouble abs;
  DoubleDouble neg;
  DoubleDouble from_fp64;
  DoubleDouble template_from_fp64;

  double fp_add;
  double fp_sub;
  double fp_mul;
  double fp_div;
  double fp_sqrt;
  double fp_fma;
  double fp_abs;
  double fp_neg;
  double to_fp64;
  double fp64_template_from_fp64;

  std::uint64_t classifications;
  std::uint64_t dd_comparisons;
  std::uint64_t fp_comparisons;
  std::uint64_t reserved;
};

enum class ExpectedOperation : std::uint32_t {
  TwoSum,
  QuickTwoSum,
  TwoProd,
  MakeDoubleDouble,
  Add,
  Multiply,
  MixedMultiply,
  Divide,
  SquareRoot,
};

struct ExpectedCase {
  double x;
  double y;
  DoubleDouble a;
  DoubleDouble b;
  DoubleDouble expected;
  std::uint64_t tolerance_units;
  ExpectedOperation operation;
  int quantum_exponent;
};

ExpectedCase primitive_expected(ExpectedOperation operation, double x, double y,
                                const DoubleDouble& expected) {
  ExpectedCase input{};
  input.x = x;
  input.y = y;
  input.expected = expected;
  input.operation = operation;
  return input;
}

ExpectedCase dd_expected(ExpectedOperation operation, const DoubleDouble& a,
                         const DoubleDouble& b,
                         const DoubleDouble& expected) {
  ExpectedCase input{};
  input.a = a;
  input.b = b;
  input.expected = expected;
  input.operation = operation;
  return input;
}

__host__ __device__ DoubleDouble ordered_quick_two_sum(double a, double b) {
  if (dqmc::gpu::real_abs(a) < dqmc::gpu::real_abs(b)) {
    const double temporary = a;
    a = b;
    b = temporary;
  }
  return dqmc::gpu::QuickTwoSum(a, b);
}

template <typename Real>
__host__ __device__ std::uint64_t comparison_flags(Real a, Real b) {
  return (static_cast<std::uint64_t>(dqmc::gpu::real_eq(a, b)) << 0) |
         (static_cast<std::uint64_t>(dqmc::gpu::real_ne(a, b)) << 1) |
         (static_cast<std::uint64_t>(dqmc::gpu::real_lt(a, b)) << 2) |
         (static_cast<std::uint64_t>(dqmc::gpu::real_le(a, b)) << 3) |
         (static_cast<std::uint64_t>(dqmc::gpu::real_gt(a, b)) << 4) |
         (static_cast<std::uint64_t>(dqmc::gpu::real_ge(a, b)) << 5);
}

__host__ __device__ std::uint64_t classification_flags(const Case& input) {
  return (static_cast<std::uint64_t>(dqmc::gpu::isfinite(input.a)) << 0) |
         (static_cast<std::uint64_t>(dqmc::gpu::isnan(input.a)) << 1) |
         (static_cast<std::uint64_t>(dqmc::gpu::isinf(input.a)) << 2) |
         (static_cast<std::uint64_t>(dqmc::gpu::isfinite(input.b)) << 3) |
         (static_cast<std::uint64_t>(dqmc::gpu::isnan(input.b)) << 4) |
         (static_cast<std::uint64_t>(dqmc::gpu::isinf(input.b)) << 5) |
         (static_cast<std::uint64_t>(dqmc::gpu::isfinite(input.c)) << 6) |
         (static_cast<std::uint64_t>(dqmc::gpu::isnan(input.c)) << 7) |
         (static_cast<std::uint64_t>(dqmc::gpu::isinf(input.c)) << 8) |
         (static_cast<std::uint64_t>(dqmc::gpu::isfinite(input.x)) << 9) |
         (static_cast<std::uint64_t>(dqmc::gpu::isnan(input.x)) << 10) |
         (static_cast<std::uint64_t>(dqmc::gpu::isinf(input.x)) << 11) |
         (static_cast<std::uint64_t>(dqmc::gpu::isfinite(input.y)) << 12) |
         (static_cast<std::uint64_t>(dqmc::gpu::isnan(input.y)) << 13) |
         (static_cast<std::uint64_t>(dqmc::gpu::isinf(input.y)) << 14);
}

__host__ __device__ Output evaluate(const Case& input) {
  Output output{};
  output.constructed = dqmc::gpu::make_double_double(input.x, input.y);
  output.two_sum = dqmc::gpu::TwoSum(input.x, input.y);
  output.quick_two_sum = ordered_quick_two_sum(input.x, input.y);
  output.two_prod = dqmc::gpu::TwoProd(input.x, input.y);
  output.add = dqmc::gpu::real_add(input.a, input.b);
  output.sub = dqmc::gpu::real_sub(input.a, input.b);
  output.mul = dqmc::gpu::real_mul(input.a, input.b);
  output.mixed_mul = dqmc::gpu::mul_dd_fp64(input.a, input.y);
  output.div = dqmc::gpu::real_div(input.a, input.b);
  output.sqrt = dqmc::gpu::real_sqrt(input.a);
  output.fma = dqmc::gpu::real_fma(input.a, input.b, input.c);
  output.abs = dqmc::gpu::real_abs(input.a);
  output.neg = dqmc::gpu::real_neg(input.a);
  output.from_fp64 = dqmc::gpu::from_fp64(input.x);
  output.template_from_fp64 =
      dqmc::gpu::real_from_fp64<DoubleDouble>(input.z);

  output.fp_add = dqmc::gpu::real_add(input.x, input.y);
  output.fp_sub = dqmc::gpu::real_sub(input.x, input.y);
  output.fp_mul = dqmc::gpu::real_mul(input.x, input.y);
  output.fp_div = dqmc::gpu::real_div(input.x, input.y);
  output.fp_sqrt = dqmc::gpu::real_sqrt(input.x);
  output.fp_fma = dqmc::gpu::real_fma(input.x, input.y, input.z);
  output.fp_abs = dqmc::gpu::real_abs(input.x);
  output.fp_neg = dqmc::gpu::real_neg(input.x);
  output.to_fp64 = dqmc::gpu::to_fp64(input.a);
  output.fp64_template_from_fp64 = dqmc::gpu::real_from_fp64<double>(input.z);

  output.classifications = classification_flags(input);
  output.dd_comparisons = comparison_flags(input.a, input.b);
  output.fp_comparisons = comparison_flags(input.x, input.y);
  output.reserved = 0;
  return output;
}

__host__ __device__ DoubleDouble evaluate_expected(const ExpectedCase& input) {
  switch (input.operation) {
    case ExpectedOperation::TwoSum:
      return dqmc::gpu::TwoSum(input.x, input.y);
    case ExpectedOperation::QuickTwoSum:
      return dqmc::gpu::QuickTwoSum(input.x, input.y);
    case ExpectedOperation::TwoProd:
      return dqmc::gpu::TwoProd(input.x, input.y);
    case ExpectedOperation::MakeDoubleDouble:
      return dqmc::gpu::make_double_double(input.x, input.y);
    case ExpectedOperation::Add:
      return dqmc::gpu::real_add(input.a, input.b);
    case ExpectedOperation::Multiply:
      return dqmc::gpu::real_mul(input.a, input.b);
    case ExpectedOperation::MixedMultiply:
      return dqmc::gpu::mul_dd_fp64(input.a, input.y);
    case ExpectedOperation::Divide:
      return dqmc::gpu::real_div(input.a, input.b);
    case ExpectedOperation::SquareRoot:
      return dqmc::gpu::real_sqrt(input.a);
  }
  return dqmc::gpu::canonical_nan();
}

__global__ void expected_kernel(const ExpectedCase* inputs,
                                DoubleDouble* outputs, std::size_t count) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) outputs[index] = evaluate_expected(inputs[index]);
}

__global__ void evaluate_kernel(const Case* inputs, Output* outputs,
                                std::size_t count) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) outputs[index] = evaluate(inputs[index]);
}

using DdMember = DoubleDouble Output::*;
using FpMember = double Output::*;

struct DdField {
  const char* name;
  DdMember member;
};

constexpr std::array<DdField, 15> dd_fields{{
    {"constructed", &Output::constructed},
    {"TwoSum", &Output::two_sum},
    {"QuickTwoSum", &Output::quick_two_sum},
    {"TwoProd", &Output::two_prod},
    {"DD add", &Output::add},
    {"DD sub", &Output::sub},
    {"DD mul", &Output::mul},
    {"DD mixed mul", &Output::mixed_mul},
    {"DD div", &Output::div},
    {"DD sqrt", &Output::sqrt},
    {"DD fma", &Output::fma},
    {"DD abs", &Output::abs},
    {"DD neg", &Output::neg},
    {"from_fp64", &Output::from_fp64},
    {"real_from_fp64<DD>", &Output::template_from_fp64},
}};

constexpr std::array<FpMember, 10> fp_fields{{
    &Output::fp_add,
    &Output::fp_sub,
    &Output::fp_mul,
    &Output::fp_div,
    &Output::fp_sqrt,
    &Output::fp_fma,
    &Output::fp_abs,
    &Output::fp_neg,
    &Output::to_fp64,
    &Output::fp64_template_from_fp64,
}};

constexpr std::array<const char*, 10> fp_names{{
    "FP64 add",
    "FP64 sub",
    "FP64 mul",
    "FP64 div",
    "FP64 sqrt",
    "FP64 fma",
    "FP64 abs",
    "FP64 neg",
    "to_fp64",
    "real_from_fp64<double>",
}};

bool canonical_nan(const DoubleDouble& value) {
  return dqmc::gpu::isnan(value.hi) &&
         (bits(value.hi) & 0x0008000000000000ULL) != 0 &&
         bits(value.lo) == 0;
}

bool canonical_infinity(const DoubleDouble& value) {
  const std::uint64_t hi = bits(value.hi);
  return (hi == 0x7ff0000000000000ULL || hi == 0xfff0000000000000ULL) &&
         bits(value.lo) == 0;
}

bool normalized_finite(const DoubleDouble& value) {
  if (!dqmc::gpu::isfinite(value)) return false;
  if (value.hi == 0.0) return bits(value.lo) == 0;
  if (value.lo == 0.0) return bits(value.lo) == 0;
  volatile double hi = value.hi;
  volatile double lo = value.lo;
  const double rounded = hi + lo;
  return bits(rounded) == bits(value.hi);
}

void compare_dd(const DoubleDouble& host, const DoubleDouble& device,
                std::size_t index, const std::string& operation) {
  const std::string label = operation + " case=" + std::to_string(index);
  if (dqmc::gpu::isnan(host) || dqmc::gpu::isnan(device)) {
    check(dqmc::gpu::isnan(host) && dqmc::gpu::isnan(device),
          label + ": NaN class mismatch host=" + hex_bits(host) +
              " device=" + hex_bits(device));
    if (dqmc::gpu::isnan(host))
      check(canonical_nan(host), label + ": host canonical NaN");
    if (dqmc::gpu::isnan(device))
      check(canonical_nan(device), label + ": device canonical NaN");
    return;
  }

  check(same_bits(host, device),
        label + ": limb bits host=" + hex_bits(host) +
            " device=" + hex_bits(device));
  if (dqmc::gpu::isfinite(host))
    check(normalized_finite(host), label + ": host normalization");
  if (dqmc::gpu::isfinite(device))
    check(normalized_finite(device), label + ": device normalization");
  if (dqmc::gpu::isinf(host))
    check(canonical_infinity(host), label + ": host canonical infinity");
  if (dqmc::gpu::isinf(device))
    check(canonical_infinity(device), label + ": device canonical infinity");
}

void compare_fp(double host, double device, std::size_t index,
                const std::string& operation) {
  const std::string label = operation + " case=" + std::to_string(index);
  if (std::isnan(host) || std::isnan(device)) {
    check(std::isnan(host) && std::isnan(device),
          label + ": NaN class mismatch");
  } else {
    check(same_bits(host, device),
          label + ": bits host=" + hex_bits(host) +
              " device=" + hex_bits(device));
  }
}

void compare_outputs(const std::vector<Output>& host,
                     const std::vector<Output>& device) {
  check(host.size() == device.size(), "host/device output counts");
  const std::size_t count = host.size() < device.size() ? host.size()
                                                         : device.size();
  for (std::size_t index = 0; index < count; ++index) {
    for (const DdField& field : dd_fields) {
      compare_dd(host[index].*(field.member), device[index].*(field.member),
                 index, field.name);
    }
    for (std::size_t field = 0; field < fp_fields.size(); ++field) {
      compare_fp(host[index].*(fp_fields[field]),
                 device[index].*(fp_fields[field]), index, fp_names[field]);
    }
    check(host[index].classifications == device[index].classifications,
          "classification flags case=" + std::to_string(index));
    check(host[index].dd_comparisons == device[index].dd_comparisons,
          "DD comparison flags case=" + std::to_string(index));
    check(host[index].fp_comparisons == device[index].fp_comparisons,
          "FP64 comparison flags case=" + std::to_string(index));
  }
}

bool cuda_check(cudaError_t status, const std::string& name) {
  const bool ok = status == cudaSuccess;
  check(ok, name + (ok ? "" : ": " + std::string(cudaGetErrorString(status))));
  return ok;
}

bool run_device_twice(const std::vector<Case>& inputs,
                      std::vector<Output>& first,
                      std::vector<Output>& second) {
  int device_count = 0;
  if (!cuda_check(cudaGetDeviceCount(&device_count), "CUDA device count") ||
      device_count == 0) {
    check(device_count > 0, "a CUDA device is required for device execution");
    return false;
  }

  Case* device_inputs = nullptr;
  Output* device_first = nullptr;
  Output* device_second = nullptr;
  const std::size_t input_bytes = inputs.size() * sizeof(Case);
  const std::size_t output_bytes = inputs.size() * sizeof(Output);
  bool ok = cuda_check(cudaMalloc(&device_inputs, input_bytes),
                       "allocate device input table");
  ok = cuda_check(cudaMalloc(&device_first, output_bytes),
                  "allocate first device output") &&
       ok;
  ok = cuda_check(cudaMalloc(&device_second, output_bytes),
                  "allocate second device output") &&
       ok;
  if (ok) {
    ok = cuda_check(cudaMemcpy(device_inputs, inputs.data(), input_bytes,
                               cudaMemcpyHostToDevice),
                    "upload shared input table");
  }

  const unsigned int threads = 128;
  const unsigned int blocks =
      static_cast<unsigned int>((inputs.size() + threads - 1) / threads);
  if (ok) {
    evaluate_kernel<<<blocks, threads>>>(device_inputs, device_first,
                                         inputs.size());
    ok = cuda_check(cudaGetLastError(), "first scalar kernel launch");
    ok = cuda_check(cudaDeviceSynchronize(), "first scalar kernel execution") &&
         ok;
  }
  if (ok) {
    evaluate_kernel<<<blocks, threads>>>(device_inputs, device_second,
                                         inputs.size());
    ok = cuda_check(cudaGetLastError(), "second scalar kernel launch");
    ok = cuda_check(cudaDeviceSynchronize(), "second scalar kernel execution") &&
         ok;
  }

  first.resize(inputs.size());
  second.resize(inputs.size());
  if (ok) {
    ok = cuda_check(cudaMemcpy(first.data(), device_first, output_bytes,
                               cudaMemcpyDeviceToHost),
                    "download first device output");
    ok = cuda_check(cudaMemcpy(second.data(), device_second, output_bytes,
                               cudaMemcpyDeviceToHost),
                    "download second device output") &&
         ok;
  }

  cuda_check(cudaFree(device_inputs), "free device input table");
  cuda_check(cudaFree(device_first), "free first device output");
  cuda_check(cudaFree(device_second), "free second device output");
  if (ok) {
    check(std::memcmp(first.data(), second.data(), output_bytes) == 0,
          "two device executions are byte-identical");
  }
  return ok;
}

struct WideUnsigned {
  std::uint64_t hi;
  std::uint64_t lo;
};

struct WideSigned {
  bool negative;
  WideUnsigned magnitude;
};

int compare_wide(const WideUnsigned& a, const WideUnsigned& b) {
  if (a.hi != b.hi) return a.hi < b.hi ? -1 : 1;
  if (a.lo != b.lo) return a.lo < b.lo ? -1 : 1;
  return 0;
}

WideUnsigned add_wide(const WideUnsigned& a, const WideUnsigned& b) {
  const std::uint64_t lo = a.lo + b.lo;
  const std::uint64_t carry = lo < a.lo ? 1 : 0;
  return {a.hi + b.hi + carry, lo};
}

WideUnsigned subtract_wide(const WideUnsigned& a, const WideUnsigned& b) {
  const std::uint64_t borrow = a.lo < b.lo ? 1 : 0;
  return {a.hi - b.hi - borrow, a.lo - b.lo};
}

WideSigned negate_wide(WideSigned value) {
  if (value.magnitude.hi != 0 || value.magnitude.lo != 0)
    value.negative = !value.negative;
  return value;
}

WideSigned add_wide(WideSigned a, WideSigned b) {
  if (a.negative == b.negative) {
    return {a.negative, add_wide(a.magnitude, b.magnitude)};
  }
  const int ordering = compare_wide(a.magnitude, b.magnitude);
  if (ordering == 0) return {false, {0, 0}};
  if (ordering > 0)
    return {a.negative, subtract_wide(a.magnitude, b.magnitude)};
  return {b.negative, subtract_wide(b.magnitude, a.magnitude)};
}

WideSigned scaled_double(double value, int quantum_exponent, bool& valid) {
  const std::uint64_t raw = bits(value);
  const std::uint64_t fraction = raw & 0x000fffffffffffffULL;
  const int exponent_field = static_cast<int>((raw >> 52) & 0x7ffU);
  if (exponent_field == 0x7ff) {
    valid = false;
    return {};
  }

  std::uint64_t mantissa;
  int exponent;
  if (exponent_field == 0) {
    mantissa = fraction;
    exponent = -1074;
  } else {
    mantissa = (1ULL << 52) | fraction;
    exponent = exponent_field - 1023 - 52;
  }
  if (mantissa == 0) return {false, {0, 0}};

  int width = 0;
  for (std::uint64_t remaining = mantissa; remaining != 0; remaining >>= 1)
    ++width;
  const int shift = exponent - quantum_exponent;
  if (shift < 0 || shift >= 128 || width + shift > 128) {
    valid = false;
    return {};
  }

  WideUnsigned magnitude{0, 0};
  if (shift == 0) {
    magnitude.lo = mantissa;
  } else if (shift < 64) {
    magnitude.hi = mantissa >> (64 - shift);
    magnitude.lo = mantissa << shift;
  } else {
    magnitude.hi = mantissa << (shift - 64);
  }
  return {std::signbit(value), magnitude};
}

WideSigned scaled_dd(const DoubleDouble& value, int quantum_exponent,
                     bool& valid) {
  const WideSigned hi = scaled_double(value.hi, quantum_exponent, valid);
  const WideSigned lo = scaled_double(value.lo, quantum_exponent, valid);
  return add_wide(hi, lo);
}

bool within_fixed_point_bound(const DoubleDouble& actual,
                              const DoubleDouble& expected,
                              int quantum_exponent,
                              std::uint64_t tolerance_units) {
  bool valid = true;
  const WideSigned actual_scaled =
      scaled_dd(actual, quantum_exponent, valid);
  const WideSigned expected_scaled =
      scaled_dd(expected, quantum_exponent, valid);
  const WideSigned difference =
      add_wide(actual_scaled, negate_wide(expected_scaled));
  return valid && compare_wide(difference.magnitude, {0, tolerance_units}) <= 0;
}

const char* expected_operation_name(ExpectedOperation operation) {
  switch (operation) {
    case ExpectedOperation::TwoSum: return "expected TwoSum";
    case ExpectedOperation::QuickTwoSum: return "expected QuickTwoSum";
    case ExpectedOperation::TwoProd: return "expected TwoProd";
    case ExpectedOperation::MakeDoubleDouble: return "expected make_double_double";
    case ExpectedOperation::Add: return "expected DD add";
    case ExpectedOperation::Multiply: return "expected DD mul";
    case ExpectedOperation::MixedMultiply: return "expected DD mixed mul";
    case ExpectedOperation::Divide: return "expected DD div";
    case ExpectedOperation::SquareRoot: return "expected DD sqrt";
  }
  return "expected unknown operation";
}

void check_expected(const DoubleDouble& actual, const ExpectedCase& input,
                    std::size_t index) {
  const std::string label = std::string(expected_operation_name(input.operation)) +
                            " case=" + std::to_string(index);
  if (dqmc::gpu::isnan(actual) || dqmc::gpu::isnan(input.expected)) {
    check(dqmc::gpu::isnan(actual) && dqmc::gpu::isnan(input.expected),
          label + ": NaN class mismatch");
    if (dqmc::gpu::isnan(actual))
      check(canonical_nan(actual), label + ": canonical NaN");
    return;
  }

  if (input.tolerance_units == 0) {
    check(same_bits(actual, input.expected),
          label + ": actual=" + hex_bits(actual) +
              " expected=" + hex_bits(input.expected));
  } else {
    check(within_fixed_point_bound(actual, input.expected,
                                   input.quantum_exponent,
                                   input.tolerance_units),
          label + ": independent fixed-point DD-ulp bound actual=" +
              hex_bits(actual) + " exact=" + hex_bits(input.expected));
  }
  if (dqmc::gpu::isfinite(actual))
    check(normalized_finite(actual), label + ": normalization");
  if (dqmc::gpu::isinf(actual))
    check(canonical_infinity(actual), label + ": canonical infinity");
}

void check_host_expected(const std::vector<ExpectedCase>& inputs) {
  for (std::size_t index = 0; index < inputs.size(); ++index)
    check_expected(evaluate_expected(inputs[index]), inputs[index], index);
}

bool run_expected_device(const std::vector<ExpectedCase>& inputs) {
  ExpectedCase* device_inputs = nullptr;
  DoubleDouble* device_outputs = nullptr;
  const std::size_t input_bytes = inputs.size() * sizeof(ExpectedCase);
  const std::size_t output_bytes = inputs.size() * sizeof(DoubleDouble);
  bool ok = cuda_check(cudaMalloc(&device_inputs, input_bytes),
                       "allocate expected-output device inputs");
  ok = cuda_check(cudaMalloc(&device_outputs, output_bytes),
                  "allocate expected-output device results") &&
       ok;
  if (ok) {
    ok = cuda_check(cudaMemcpy(device_inputs, inputs.data(), input_bytes,
                               cudaMemcpyHostToDevice),
                    "upload expected-output inputs");
  }
  const unsigned int threads = 128;
  const unsigned int blocks =
      static_cast<unsigned int>((inputs.size() + threads - 1) / threads);
  if (ok) {
    expected_kernel<<<blocks, threads>>>(device_inputs, device_outputs,
                                         inputs.size());
    ok = cuda_check(cudaGetLastError(), "first expected-output kernel launch");
    ok = cuda_check(cudaDeviceSynchronize(),
                    "first expected-output kernel execution") &&
         ok;
  }

  std::vector<DoubleDouble> outputs(inputs.size());
  std::vector<DoubleDouble> repeated_outputs(inputs.size());
  if (ok) {
    ok = cuda_check(cudaMemcpy(outputs.data(), device_outputs, output_bytes,
                               cudaMemcpyDeviceToHost),
                    "download first expected-output device results");
  }
  if (ok) {
    expected_kernel<<<blocks, threads>>>(device_inputs, device_outputs,
                                         inputs.size());
    ok = cuda_check(cudaGetLastError(), "second expected-output kernel launch");
    ok = cuda_check(cudaDeviceSynchronize(),
                    "second expected-output kernel execution") &&
         ok;
  }
  if (ok) {
    ok = cuda_check(cudaMemcpy(repeated_outputs.data(), device_outputs,
                               output_bytes, cudaMemcpyDeviceToHost),
                    "download second expected-output device results");
  }
  cuda_check(cudaFree(device_inputs), "free expected-output device inputs");
  cuda_check(cudaFree(device_outputs), "free expected-output device results");
  if (ok) {
    const bool identical =
        std::memcmp(outputs.data(), repeated_outputs.data(), output_bytes) == 0;
    check(identical, "two expected-output device executions are byte-identical");
    ok = identical;
  }
  if (ok) {
    for (std::size_t index = 0; index < inputs.size(); ++index)
      check_expected(outputs[index], inputs[index], index);
  }
  return ok;
}

Case fp_case(double x, double y, double z) {
  return {x,
          y,
          z,
          dqmc::gpu::from_fp64(x),
          dqmc::gpu::from_fp64(y),
          dqmc::gpu::from_fp64(z)};
}

double random_normal(std::mt19937_64& rng, int exponent) {
  const std::uint64_t mantissa = rng() & 0x000fffffffffffffULL;
  const std::uint64_t sign = (rng() & 1ULL) << 63;
  const std::uint64_t biased = static_cast<std::uint64_t>(exponent + 1023);
  return from_bits(sign | (biased << 52) | mantissa);
}

int random_exponent(std::mt19937_64& rng, int low, int span) {
  return low + static_cast<int>(rng() % static_cast<std::uint64_t>(span));
}

DoubleDouble random_dd(std::mt19937_64& rng) {
  const int exponent = random_exponent(rng, -400, 801);
  const double hi = random_normal(rng, exponent);
  const int low_exponent = exponent - 55 - random_exponent(rng, 0, 4);
  const double lo = random_normal(rng, low_exponent);
  return dqmc::gpu::make_double_double(hi, lo);
}

struct ReversedPair {
  std::size_t forward;
  std::size_t reversed;
};

std::vector<Case> make_cases(std::vector<ReversedPair>& reversed_pairs) {
  const double positive_zero = from_bits(0x0000000000000000ULL);
  const double negative_zero = from_bits(0x8000000000000000ULL);
  const double one = from_bits(0x3ff0000000000000ULL);
  const double three = from_bits(0x4008000000000000ULL);
  const double two_100 = from_bits(0x4630000000000000ULL);
  const double two_minus_53 = from_bits(0x3ca0000000000000ULL);
  const double nan = from_bits(0x7ff8000000000001ULL);
  const double inf = from_bits(0x7ff0000000000000ULL);

  std::vector<Case> cases;
  cases.push_back({one + std::ldexp(1.0, -52),
                   one + std::ldexp(1.0, -52),
                   one,
                   dqmc::gpu::make_double_double(two_100, one),
                   dqmc::gpu::make_double_double(three, -two_minus_53),
                   dqmc::gpu::from_fp64(one)});
  cases.push_back(fp_case(two_100, one, two_minus_53));

  constexpr std::array<std::uint64_t, 19> special_bits{{
      0x0000000000000000ULL, 0x8000000000000000ULL,
      0x3ff0000000000000ULL, 0xbff0000000000000ULL,
      0x4000000000000000ULL, 0xc000000000000000ULL,
      0x3fe0000000000000ULL, 0xbfe0000000000000ULL,
      0x7fefffffffffffffULL, 0xffefffffffffffffULL,
      0x7ff0000000000000ULL, 0xfff0000000000000ULL,
      0x7ff8000000000001ULL, 0xfff8000000000001ULL,
      0x0010000000000000ULL, 0x8010000000000000ULL,
      0x0000000000000001ULL, 0x8000000000000001ULL,
      0x0008000000000000ULL,
  }};
  for (std::uint64_t x : special_bits) {
    for (std::uint64_t y : special_bits) {
      cases.push_back(fp_case(from_bits(x), from_bits(y), one));
    }
  }

  cases.push_back({nan, inf, nan, {one, nan}, {one, inf}, {nan, inf}});
  cases.push_back({inf, inf, nan, {inf, one}, {-inf, positive_zero},
                   {one, -inf}});
  cases.push_back(fp_case(negative_zero, negative_zero, negative_zero));

  std::mt19937_64 rng(0x4750555f47414c31ULL);
  constexpr int random_pairs = 4096;
  reversed_pairs.reserve(random_pairs);
  for (int index = 0; index < random_pairs; ++index) {
    const double x = random_normal(rng, random_exponent(rng, -400, 801));
    const double y = random_normal(rng, random_exponent(rng, -400, 801));
    const double z = random_normal(rng, random_exponent(rng, -400, 801));
    const DoubleDouble a = random_dd(rng);
    const DoubleDouble b = random_dd(rng);
    const DoubleDouble c = random_dd(rng);
    const std::size_t forward = cases.size();
    cases.push_back({x, y, z, a, b, c});
    const std::size_t reversed = cases.size();
    cases.push_back({y, x, z, b, a, c});
    reversed_pairs.push_back({forward, reversed});
  }
  std::cout << "shared_cases=" << cases.size()
            << " fixed_seed_normalized_pairs=" << random_pairs
            << " operand_reversed_pairs=" << random_pairs << '\n';
  return cases;
}

std::vector<ExpectedCase> make_expected_cases() {
  std::vector<ExpectedCase> inputs;
  auto primitive = [&](ExpectedOperation operation, double x, double y,
                       std::uint64_t hi, std::uint64_t lo) {
    inputs.push_back(primitive_expected(
        operation, x, y, {from_bits(hi), from_bits(lo)}));
  };
  auto dd = [&](ExpectedOperation operation, const DoubleDouble& a,
                const DoubleDouble& b, std::uint64_t hi, std::uint64_t lo) {
    check(normalized_finite(a), "expected DD left input is normalized");
    check(normalized_finite(b), "expected DD right input is normalized");
    inputs.push_back(dd_expected(operation, a, b,
                                 {from_bits(hi), from_bits(lo)}));
  };

  const double zero = from_bits(0);
  const double negative_zero = from_bits(0x8000000000000000ULL);
  const double one = from_bits(0x3ff0000000000000ULL);
  const double negative_one = from_bits(0xbff0000000000000ULL);
  const double half = from_bits(0x3fe0000000000000ULL);
  const double two_100 = from_bits(0x4630000000000000ULL);
  const double two_minus_53 = from_bits(0x3ca0000000000000ULL);
  const double next_one = from_bits(0x3ff0000000000001ULL);
  const double min_normal = from_bits(0x0010000000000000ULL);
  const double denorm_min = from_bits(0x0000000000000001ULL);
  const double maximum = from_bits(0x7fefffffffffffffULL);
  const double u = from_bits(0x7c80000000000000ULL);
  const double v = from_bits(0x7c90000000000000ULL);
  const double two_55 = from_bits(0x4360000000000000ULL);

  primitive(ExpectedOperation::TwoSum, two_100, one, bits(two_100), bits(one));
  primitive(ExpectedOperation::TwoSum, one, two_minus_53, bits(one),
            bits(two_minus_53));
  primitive(ExpectedOperation::TwoProd, next_one, next_one,
            0x3ff0000000000002ULL, 0x3970000000000000ULL);
  primitive(ExpectedOperation::TwoProd, min_normal, next_one,
            0x0010000000000001ULL, 0);

  primitive(ExpectedOperation::TwoSum, negative_zero, negative_zero,
            0x8000000000000000ULL, 0);
  primitive(ExpectedOperation::TwoSum, zero, negative_zero, 0, 0);
  primitive(ExpectedOperation::QuickTwoSum, negative_zero, negative_zero,
            0x8000000000000000ULL, 0);
  primitive(ExpectedOperation::QuickTwoSum, zero, negative_zero, 0, 0);
  primitive(ExpectedOperation::TwoProd, negative_zero, one,
            0x8000000000000000ULL, 0);
  primitive(ExpectedOperation::TwoProd, zero, negative_one,
            0x8000000000000000ULL, 0);
  primitive(ExpectedOperation::TwoProd, -denorm_min, half,
            0x8000000000000000ULL, 0);
  primitive(ExpectedOperation::MakeDoubleDouble, negative_zero, negative_zero,
            0x8000000000000000ULL, 0);
  primitive(ExpectedOperation::MakeDoubleDouble, negative_zero, zero, 0, 0);

  dd(ExpectedOperation::Add, {maximum, -u}, {v, zero}, bits(maximum), bits(u));
  dd(ExpectedOperation::Add, {-maximum, u}, {-v, zero},
     bits(-maximum), bits(-u));
  dd(ExpectedOperation::Add, {maximum, zero}, {maximum, zero},
     0x7ff0000000000000ULL, 0);
  dd(ExpectedOperation::Add, {-maximum, zero}, {-maximum, zero},
     0xfff0000000000000ULL, 0);
  dd(ExpectedOperation::Multiply, {maximum, -u}, {two_55, 2.0},
     0x7ff0000000000000ULL, 0);
  dd(ExpectedOperation::Multiply, {-maximum, u}, {two_55, 2.0},
     0xfff0000000000000ULL, 0);

  const double tie_a = std::ldexp(134217727.0, 996);
  const double tie_b = std::ldexp(134217729.0, -26);
  const double result_residual = from_bits(0x7ae0000000000000ULL);
  dd(ExpectedOperation::Multiply, {tie_a, -u}, {tie_b, zero},
     bits(maximum), bits(-result_residual));

  ExpectedCase mixed = dd_expected(ExpectedOperation::MixedMultiply,
                                   {maximum, -u}, {},
                                   {from_bits(0x7ff0000000000000ULL), zero});
  mixed.y = two_55;
  inputs.push_back(mixed);
  ExpectedCase tie_mixed = dd_expected(
      ExpectedOperation::MixedMultiply, {tie_a, -u}, {},
      {maximum, -result_residual});
  tie_mixed.y = tie_b;
  inputs.push_back(tie_mixed);

  const DoubleDouble dd_one = dqmc::gpu::from_fp64(one);
  const DoubleDouble dd_three = dqmc::gpu::from_fp64(3.0);
  dd(ExpectedOperation::Divide, dd_one, dd_three,
     0x3fd5555555555555ULL, 0x3c75555555555555ULL);
  const DoubleDouble wide = dqmc::gpu::make_double_double(two_100, one);
  dd(ExpectedOperation::Divide, wide, wide, bits(one), 0);
  dd(ExpectedOperation::Divide, {4.0, from_bits(0x3cc0000000000000ULL)},
     {2.0, from_bits(0x3cb0000000000000ULL)}, 0x4000000000000000ULL, 0);
  dd(ExpectedOperation::Divide, {one, two_minus_53},
     {2.0, from_bits(0x3cb0000000000000ULL)}, bits(half), 0);

  dd(ExpectedOperation::SquareRoot, {4.0, zero}, {},
     0x4000000000000000ULL, 0);
  dd(ExpectedOperation::SquareRoot, {denorm_min, zero}, {},
     0x1e60000000000000ULL, 0);
  ExpectedCase refined_sqrt = dd_expected(
      ExpectedOperation::SquareRoot,
      {next_one, from_bits(0x3950000000000000ULL)}, {},
      {one, two_minus_53});
  // Here r.hi=-(2^-52+2^-104), so the established correction undershoots the
  // exact root by 2^-105: two 2^-106 low-limb ulps, or 32 units of 2^-110.
  refined_sqrt.quantum_exponent = -110;
  refined_sqrt.tolerance_units = 32;
  inputs.push_back(refined_sqrt);
  return inputs;
}

void test_exact_primitives(std::vector<ExpectedCase>& expected_inputs) {
  const double one = from_bits(0x3ff0000000000000ULL);
  const double two_100 = from_bits(0x4630000000000000ULL);
  const double two_minus_53 = from_bits(0x3ca0000000000000ULL);
  check_dd_bits(dqmc::gpu::TwoSum(two_100, one), bits(two_100), bits(one),
                "TwoSum preserves 2^100+1");
  check_dd_bits(dqmc::gpu::TwoSum(one, two_minus_53), bits(one),
                bits(two_minus_53), "TwoSum captures one-half ulp residual");

  const double a = from_bits(0x3ff0000000000001ULL);
  const DoubleDouble product = dqmc::gpu::TwoProd(a, a);
  check_dd_bits(product, 0x3ff0000000000002ULL, 0x3970000000000000ULL,
                "TwoProd single-rounding FMA identity");

  if (std::numeric_limits<long double>::digits >= 64) {
    std::mt19937_64 rng(0x4c4f4e47444f5542ULL);
    for (int index = 0; index < 512; ++index) {
      const int ix = static_cast<int>(rng() % 4096ULL) - 2048;
      const int iy = static_cast<int>(rng() % 4096ULL) - 2048;
      const double x = std::ldexp(static_cast<double>(ix), -6);
      const double y = std::ldexp(static_cast<double>(iy), -48);
      const long double exact_sum = static_cast<long double>(x) + y;
      const DoubleDouble sum = dqmc::gpu::TwoSum(x, y);
      const long double sum_limbs =
          static_cast<long double>(sum.hi) + sum.lo;
      check(sum_limbs == exact_sum,
            "long-double certified TwoSum identity index=" +
                std::to_string(index));
      check(same_bits(sum, dqmc::gpu::real_add(dqmc::gpu::from_fp64(x),
                                               dqmc::gpu::from_fp64(y))),
            "DD addition matches certified TwoSum index=" +
                std::to_string(index));
      expected_inputs.push_back(
          primitive_expected(ExpectedOperation::TwoSum, x, y, sum));
      expected_inputs.push_back(dd_expected(
          ExpectedOperation::Add, dqmc::gpu::from_fp64(x),
          dqmc::gpu::from_fp64(y), sum));

      const std::int64_t px =
          static_cast<std::int64_t>(rng() % 1073741824ULL) - 536870912LL;
      const std::int64_t py =
          static_cast<std::int64_t>(rng() % 1073741824ULL) - 536870912LL;
      const double mx = std::ldexp(static_cast<double>(px), -16);
      const double my = std::ldexp(static_cast<double>(py), -18);
      const long double exact_product = static_cast<long double>(mx) * my;
      const DoubleDouble dd_product = dqmc::gpu::TwoProd(mx, my);
      const long double product_limbs =
          static_cast<long double>(dd_product.hi) + dd_product.lo;
      check(product_limbs == exact_product,
            "long-double certified TwoProd identity index=" +
                std::to_string(index));
      check(same_bits(dd_product,
                      dqmc::gpu::real_mul(dqmc::gpu::from_fp64(mx),
                                          dqmc::gpu::from_fp64(my))),
            "DD multiplication matches certified TwoProd index=" +
                std::to_string(index));
      expected_inputs.push_back(
          primitive_expected(ExpectedOperation::TwoProd, mx, my, dd_product));
      expected_inputs.push_back(dd_expected(
          ExpectedOperation::Multiply, dqmc::gpu::from_fp64(mx),
          dqmc::gpu::from_fp64(my), dd_product));
    }
  }
}

void test_cancellation_and_reversal(
    const std::vector<Case>& cases,
    const std::vector<ReversedPair>& reversed_pairs) {
  const double one = from_bits(0x3ff0000000000000ULL);
  const double two_100 = from_bits(0x4630000000000000ULL);
  const DoubleDouble wide = dqmc::gpu::make_double_double(two_100, one);
  const DoubleDouble cancelled =
      dqmc::gpu::real_sub(wide, dqmc::gpu::from_fp64(two_100));
  check_dd_bits(cancelled, bits(one), 0,
                "2^100+1 cancellation retains information beyond long double");

  for (const ReversedPair& pair : reversed_pairs) {
    const Case& forward = cases[pair.forward];
    const Case& reversed = cases[pair.reversed];
    check(same_bits(dqmc::gpu::real_add(forward.a, forward.b),
                    dqmc::gpu::real_add(reversed.a, reversed.b)),
          "DD addition operand reversal case=" +
              std::to_string(pair.forward));
    check(same_bits(dqmc::gpu::real_mul(forward.a, forward.b),
                    dqmc::gpu::real_mul(reversed.a, reversed.b)),
          "DD multiplication operand reversal case=" +
              std::to_string(pair.forward));
    const DoubleDouble difference =
        dqmc::gpu::real_sub(forward.a, forward.b);
    if (!dqmc::gpu::real_eq(difference, dqmc::gpu::zero())) {
      check(same_bits(difference,
                      dqmc::gpu::real_neg(
                          dqmc::gpu::real_sub(reversed.a, reversed.b))),
            "DD subtraction reversal case=" + std::to_string(pair.forward));
    }
    check(dqmc::gpu::real_lt(forward.a, forward.b) ==
              dqmc::gpu::real_gt(reversed.a, reversed.b) &&
              dqmc::gpu::real_le(forward.a, forward.b) ==
                  dqmc::gpu::real_ge(reversed.a, reversed.b),
          "DD comparison reversal case=" + std::to_string(pair.forward));
  }
}

void test_division_and_sqrt() {
  const DoubleDouble one =
      dqmc::gpu::from_fp64(from_bits(0x3ff0000000000000ULL));
  const DoubleDouble three =
      dqmc::gpu::from_fp64(from_bits(0x4008000000000000ULL));
  check_dd_bits(dqmc::gpu::real_div(one, three), 0x3fd5555555555555ULL,
                0x3c75555555555555ULL, "three-step division refinement for 1/3");

  const double two_100 = from_bits(0x4630000000000000ULL);
  const DoubleDouble wide = dqmc::gpu::make_double_double(two_100, 1.0);
  check_dd_bits(dqmc::gpu::real_div(wide, wide), bits(1.0), 0,
                "division refinement for a/a");

  const DoubleDouble four = dqmc::gpu::from_fp64(4.0);
  check_dd_bits(dqmc::gpu::real_sqrt(four), bits(2.0), 0,
                "exact square root of four");
  const DoubleDouble root =
      dqmc::gpu::real_sqrt(dqmc::gpu::from_fp64(2.0));
  check(bits(root.hi) == bits(std::sqrt(2.0)) && root.lo != 0.0,
        "square root of two has a nonzero residual limb");
  const DoubleDouble residual = dqmc::gpu::real_sub(
      dqmc::gpu::from_fp64(2.0), dqmc::gpu::real_mul(root, root));
  check(std::abs(residual.hi) <= std::ldexp(1.0, -100),
        "square root of two squared residual");
  if (std::numeric_limits<long double>::digits >= 64) {
    const long double approximate =
        static_cast<long double>(root.hi) + root.lo;
    const long double expected = std::sqrt(static_cast<long double>(2.0));
    check(std::abs(approximate - expected) <=
              4 * std::numeric_limits<long double>::epsilon(),
          "conservative long-double square-root oracle");
  }
}

void check_canonical_nan(const DoubleDouble& value, const std::string& name) {
  check(canonical_nan(value), name + ": " + hex_bits(value));
}

void check_canonical_infinity(const DoubleDouble& value, bool negative,
                              const std::string& name) {
  check(canonical_infinity(value) &&
            std::signbit(value.hi) == negative,
        name + ": " + hex_bits(value));
}

void test_special_values() {
  const DoubleDouble positive_zero = dqmc::gpu::zero();
  const DoubleDouble negative_zero = dqmc::gpu::zero(true);
  const DoubleDouble one = dqmc::gpu::from_fp64(1.0);
  const DoubleDouble negative_one = dqmc::gpu::from_fp64(-1.0);
  const DoubleDouble inf = dqmc::gpu::infinity();
  const DoubleDouble negative_inf = dqmc::gpu::infinity(true);
  const DoubleDouble nan = dqmc::gpu::canonical_nan();

  check(std::signbit(dqmc::gpu::real_add(negative_zero, negative_zero).hi),
        "negative zero plus negative zero");
  check(!std::signbit(dqmc::gpu::real_add(positive_zero, negative_zero).hi),
        "oppositely signed zeros add to positive zero");
  check(std::signbit(dqmc::gpu::real_sub(negative_zero, positive_zero).hi),
        "negative zero minus positive zero");
  check(std::signbit(dqmc::gpu::real_neg(positive_zero).hi) &&
            !std::signbit(dqmc::gpu::real_neg(negative_zero).hi),
        "DD negation toggles zero signs");
  check(!std::signbit(dqmc::gpu::real_abs(negative_zero).hi),
        "absolute value clears the negative zero sign");
  check(std::signbit(dqmc::gpu::real_sqrt(negative_zero).hi),
        "square root preserves negative zero");
  check(std::signbit(dqmc::gpu::real_mul(negative_zero, one).hi) &&
            std::signbit(dqmc::gpu::real_div(negative_zero, one).hi),
        "multiplication and division preserve negative zero signs");

  check_canonical_nan(dqmc::gpu::real_add(inf, negative_inf),
                      "infinity minus infinity");
  check_canonical_nan(dqmc::gpu::real_mul(positive_zero, inf),
                      "zero times infinity");
  check_canonical_nan(dqmc::gpu::real_div(positive_zero, positive_zero),
                      "zero divided by zero");
  check_canonical_nan(dqmc::gpu::real_div(inf, negative_inf),
                      "infinity divided by infinity");
  check_canonical_nan(dqmc::gpu::real_sqrt(negative_one),
                      "square root of negative one");
  check_canonical_nan(dqmc::gpu::real_sqrt(negative_inf),
                      "square root of negative infinity");
  check_canonical_infinity(dqmc::gpu::real_div(one, positive_zero), false,
                           "finite positive division by zero");
  check_canonical_infinity(dqmc::gpu::real_div(one, negative_zero), true,
                           "finite negative division by zero");
  check_canonical_infinity(dqmc::gpu::real_abs(negative_inf), false,
                           "absolute value of negative infinity");
  check_dd_bits(dqmc::gpu::real_div(one, inf), 0, 0,
                "finite divided by infinity is positive zero");
  check_dd_bits(dqmc::gpu::real_div(one, negative_inf),
                0x8000000000000000ULL, 0,
                "finite divided by negative infinity is negative zero");

  const DoubleDouble maximum =
      dqmc::gpu::from_fp64(from_bits(0x7fefffffffffffffULL));
  const DoubleDouble two = dqmc::gpu::from_fp64(2.0);
  const DoubleDouble half = dqmc::gpu::from_fp64(0.5);
  check_canonical_infinity(dqmc::gpu::real_add(maximum, maximum), false,
                           "addition overflow");
  check_canonical_infinity(dqmc::gpu::real_mul(maximum, two), false,
                           "multiplication overflow");
  check_canonical_infinity(dqmc::gpu::real_div(maximum, half), false,
                           "division overflow");
  check_canonical_infinity(
      dqmc::gpu::real_add(dqmc::gpu::real_neg(maximum),
                          dqmc::gpu::real_neg(maximum)),
      true, "negative addition overflow");

  check(dqmc::gpu::real_eq(positive_zero, negative_zero) &&
            !dqmc::gpu::real_ne(positive_zero, negative_zero) &&
            dqmc::gpu::real_le(positive_zero, negative_zero) &&
            dqmc::gpu::real_ge(positive_zero, negative_zero) &&
            !dqmc::gpu::real_lt(positive_zero, negative_zero) &&
            !dqmc::gpu::real_gt(positive_zero, negative_zero),
        "signed zeros compare equal");
  check(!dqmc::gpu::real_eq(nan, one) && dqmc::gpu::real_ne(nan, one) &&
            !dqmc::gpu::real_lt(nan, one) &&
            !dqmc::gpu::real_le(nan, one) &&
            !dqmc::gpu::real_gt(nan, one) &&
            !dqmc::gpu::real_ge(nan, one),
        "DD NaN comparison rules");
  check(!dqmc::gpu::real_eq(std::numeric_limits<double>::quiet_NaN(), 1.0) &&
            dqmc::gpu::real_ne(std::numeric_limits<double>::quiet_NaN(), 1.0) &&
            !dqmc::gpu::real_lt(std::numeric_limits<double>::quiet_NaN(), 1.0) &&
            !dqmc::gpu::real_le(std::numeric_limits<double>::quiet_NaN(), 1.0) &&
            !dqmc::gpu::real_gt(std::numeric_limits<double>::quiet_NaN(), 1.0) &&
            !dqmc::gpu::real_ge(std::numeric_limits<double>::quiet_NaN(), 1.0),
        "FP64 NaN comparison rules");

  const double nonfinite = std::numeric_limits<double>::infinity();
  const double quiet_nan = std::numeric_limits<double>::quiet_NaN();
  check(dqmc::gpu::isnan(DoubleDouble{1.0, quiet_nan}) &&
            !dqmc::gpu::isfinite(DoubleDouble{1.0, quiet_nan}) &&
            !dqmc::gpu::isinf(DoubleDouble{1.0, quiet_nan}),
        "malformed pair with NaN low limb");
  check(dqmc::gpu::isinf(DoubleDouble{1.0, nonfinite}) &&
            !dqmc::gpu::isfinite(DoubleDouble{1.0, nonfinite}) &&
            !dqmc::gpu::isnan(DoubleDouble{1.0, nonfinite}),
        "malformed pair with infinite low limb");
  check(dqmc::gpu::isnan(DoubleDouble{nonfinite, quiet_nan}) &&
            !dqmc::gpu::isinf(DoubleDouble{nonfinite, quiet_nan}),
        "isinf excludes a pair containing NaN");
  check(dqmc::gpu::isfinite(DoubleDouble{1.0, 2.0}),
        "classification does not require normalized input limbs");
  check_canonical_nan(dqmc::gpu::from_fp64(quiet_nan),
                      "FP64 NaN conversion is canonical");
}

void test_gradual_underflow() {
  const DoubleDouble denorm_min =
      dqmc::gpu::from_fp64(from_bits(0x0000000000000001ULL));
  const DoubleDouble negative_denorm_min =
      dqmc::gpu::from_fp64(from_bits(0x8000000000000001ULL));
  const DoubleDouble min_normal =
      dqmc::gpu::from_fp64(from_bits(0x0010000000000000ULL));
  const DoubleDouble two = dqmc::gpu::from_fp64(2.0);
  const DoubleDouble half = dqmc::gpu::from_fp64(0.5);

  check_dd_bits(dqmc::gpu::TwoProd(from_bits(0x0000000000000001ULL), 0.5),
                0, 0, "TwoProd denorm_min times one-half");
  check_dd_bits(dqmc::gpu::real_mul(denorm_min, half), 0, 0,
                "DD denorm_min times one-half");
  check_dd_bits(dqmc::gpu::real_mul(negative_denorm_min, half),
                0x8000000000000000ULL, 0,
                "DD negative underflow sign");
  check_dd_bits(dqmc::gpu::real_mul(min_normal, half),
                0x0008000000000000ULL, 0,
                "DD min_normal times one-half is subnormal");
  check_dd_bits(dqmc::gpu::real_div(min_normal, two),
                0x0008000000000000ULL, 0,
                "DD min_normal divided by two is subnormal");
  check_dd_bits(dqmc::gpu::real_div(denorm_min, two), 0, 0,
                "DD denorm_min divided by two underflows");

  volatile double host_denorm_min = from_bits(0x0000000000000001ULL);
  volatile double host_min_normal = from_bits(0x0010000000000000ULL);
  volatile double host_half = 0.5;
  const double underflow = host_denorm_min * host_half;
  const double subnormal = host_min_normal * host_half;
  check(underflow == 0.0 && !std::signbit(underflow),
        "host round-to-nearest underflow to zero");
  check(bits(subnormal) == 0x0008000000000000ULL &&
            std::fpclassify(subnormal) == FP_SUBNORMAL,
        "host deterministic gradual underflow");
}

}  // namespace

static_assert(alignof(DoubleDouble) == 16);
static_assert(sizeof(DoubleDouble) == 16);
static_assert(sizeof(Output) == 352);

int main() {
  check(std::fesetround(FE_TONEAREST) == 0, "set FE_TONEAREST");
  check(std::fegetround() == FE_TONEAREST, "require FE_TONEAREST");
  std::cout << "long_double_digits="
            << std::numeric_limits<long double>::digits << '\n';
  check(std::numeric_limits<long double>::digits >= 64,
        "required 64-digit long-double oracle is unavailable");

  std::vector<ReversedPair> reversed_pairs;
  const std::vector<Case> inputs = make_cases(reversed_pairs);
  std::vector<ExpectedCase> expected_inputs = make_expected_cases();
  test_exact_primitives(expected_inputs);
  test_cancellation_and_reversal(inputs, reversed_pairs);
  test_division_and_sqrt();
  test_special_values();
  test_gradual_underflow();
  check_host_expected(expected_inputs);
  std::cout << "independent_expected_cases=" << expected_inputs.size() << '\n';

  std::vector<Output> host(inputs.size());
  for (std::size_t index = 0; index < inputs.size(); ++index)
    host[index] = evaluate(inputs[index]);

  std::vector<Output> device_first;
  std::vector<Output> device_second;
  if (run_device_twice(inputs, device_first, device_second)) {
    compare_outputs(host, device_first);
    compare_outputs(host, device_second);
    run_expected_device(expected_inputs);
  }

  if (failures == 0) {
    std::cout << "all GPU real scalar tests passed\n";
    return EXIT_SUCCESS;
  }
  std::cout << failures << " GPU real scalar tests failed\n";
  return EXIT_FAILURE;
}
