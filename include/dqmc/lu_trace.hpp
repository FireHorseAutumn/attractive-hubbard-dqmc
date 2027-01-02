#pragma once

#include "dqmc/dqmc.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

namespace dqmc::detail {

struct LuTraceContext {
  const char* phase = "checkpoint_load";
  std::uint64_t sweep = 0;
  int slice = -1;
};

inline LuTraceContext lu_trace_context;
inline std::uint64_t lu_trace_sequence = 0;

class LuTraceScope {
 public:
  LuTraceScope(const char* phase, std::uint64_t sweep)
      : previous_(lu_trace_context) {
    lu_trace_context.phase = phase;
    lu_trace_context.sweep = sweep;
    lu_trace_context.slice = -1;
  }

  explicit LuTraceScope(int slice) : previous_(lu_trace_context) {
    lu_trace_context.slice = slice;
  }

  LuTraceScope(const LuTraceScope&) = delete;
  LuTraceScope& operator=(const LuTraceScope&) = delete;

  ~LuTraceScope() { lu_trace_context = previous_; }

 private:
  LuTraceContext previous_;
};

inline void set_lu_trace_path(const std::string& path) {
  if (path.empty()) throw std::invalid_argument("empty LU trace path");
  if (std::filesystem::exists(path))
    throw std::runtime_error("refusing to overwrite LU trace output");
  if (std::getenv("DQMC_LU_TRACE_PATH") != nullptr)
    throw std::runtime_error("LU trace path was set twice");
  if (::setenv("DQMC_LU_TRACE_PATH", path.c_str(), 1) != 0)
    throw std::runtime_error("cannot set LU trace path");
}

inline std::ofstream& lu_trace_stream() {
  static std::ofstream stream;
  static bool opened = false;
  if (!opened) {
    const char* path = std::getenv("DQMC_LU_TRACE_PATH");
    if (path == nullptr || *path == '\0')
      throw std::runtime_error("DQMC_LU_TRACE_PATH is required for LU tracing");
    stream.open(path);
    if (!stream) throw std::runtime_error("cannot open LU trace output");
    stream << std::setprecision(std::numeric_limits<long double>::max_digits10);
    opened = true;
  }
  return stream;
}

inline void write_lu_number(std::ofstream& out, long double value) {
  if (std::isfinite(value))
    out << value;
  else
    out << "null";
}

inline void trace_lu_inverse(const WideMatrix& input,
                             const Eigen::FullPivLU<WideMatrix>& lu,
                             const WideMatrix& inverse,
                             const char* call_site) {
  const int n = static_cast<int>(input.rows());
  const int rank = static_cast<int>(lu.rank());
  const int nonzero_pivots = static_cast<int>(lu.nonzeroPivots());
  const long double max_pivot = lu.maxPivot();
  long double min_ratio = 0.0L;
  long double max_ratio = 0.0L;
  if (nonzero_pivots > 0 && max_pivot > 0.0L) {
    min_ratio = std::numeric_limits<long double>::infinity();
    for (int i = 0; i < nonzero_pivots; ++i) {
      const long double ratio = std::abs(lu.matrixLU()(i, i)) / max_pivot;
      min_ratio = std::min(min_ratio, ratio);
      max_ratio = std::max(max_ratio, ratio);
    }
  } else {
    min_ratio = std::numeric_limits<long double>::quiet_NaN();
    max_ratio = std::numeric_limits<long double>::quiet_NaN();
  }

  const char* solve_kind =
      rank == 0 ? "zero" : (rank < n ? "partial" : "full");
  std::ofstream& out = lu_trace_stream();
  out << "{\"sequence\":" << lu_trace_sequence++
      << ",\"phase\":\"" << lu_trace_context.phase
      << "\",\"sweep\":" << lu_trace_context.sweep
      << ",\"slice\":" << lu_trace_context.slice
      << ",\"call_site\":\"" << call_site
      << "\",\"dimension\":" << n << ",\"rank\":" << rank
      << ",\"nonzero_pivots\":" << nonzero_pivots
      << ",\"exact_zero_tail\":" << n - nonzero_pivots
      << ",\"threshold\":";
  write_lu_number(out, lu.threshold());
  out << ",\"max_pivot\":";
  write_lu_number(out, max_pivot);
  out << ",\"min_nonzero_pivot_over_max\":";
  write_lu_number(out, min_ratio);
  out << ",\"max_nonzero_pivot_over_max\":";
  write_lu_number(out, max_ratio);
  out << ",\"solve_kind\":\"" << solve_kind
      << "\",\"input_finite\":" << (input.allFinite() ? "true" : "false")
      << ",\"factor_finite\":" << (lu.matrixLU().allFinite() ? "true" : "false")
      << ",\"inverse_finite\":" << (inverse.allFinite() ? "true" : "false")
      << "}\n";
  out.flush();
  if (!out) throw std::runtime_error("LU trace write failed");
}

}  // namespace dqmc::detail
