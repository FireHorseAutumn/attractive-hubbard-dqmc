#include "dqmc/gpu_solver.cuh"
#include "../src/checkpoint_internal.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

struct Options {
  std::string resume;
  std::string out;
  std::string checkpoint;
  int sweeps = 0;
  std::string precision;
};

std::string usage(const char* argv0) {
  return std::string("usage: ") + argv0 +
         " --resume FILE --out FILE --checkpoint FILE --sweeps N"
         " --precision fp64|dd";
}

int positive_int(const std::string& text) {
  int value = 0;
  const char* const end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end || value <= 0)
    throw std::invalid_argument("--sweeps requires a positive integer");
  return value;
}

Options parse(int argc, char** argv) {
  Options opt;
  bool resume_seen = false;
  bool out_seen = false;
  bool checkpoint_seen = false;
  bool sweeps_seen = false;
  bool precision_seen = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    auto next = [&]() -> std::string {
      if (index + 1 >= argc)
        throw std::invalid_argument("missing value after " + argument);
      return argv[++index];
    };
    if (argument == "--resume") {
      if (resume_seen) throw std::invalid_argument("duplicate --resume");
      opt.resume = next();
      resume_seen = true;
    } else if (argument == "--out") {
      if (out_seen) throw std::invalid_argument("duplicate --out");
      opt.out = next();
      out_seen = true;
    } else if (argument == "--checkpoint") {
      if (checkpoint_seen) throw std::invalid_argument("duplicate --checkpoint");
      opt.checkpoint = next();
      checkpoint_seen = true;
    } else if (argument == "--sweeps") {
      if (sweeps_seen) throw std::invalid_argument("duplicate --sweeps");
      opt.sweeps = positive_int(next());
      sweeps_seen = true;
    } else if (argument == "--precision") {
      if (precision_seen) throw std::invalid_argument("duplicate --precision");
      opt.precision = next();
      precision_seen = true;
    } else {
      throw std::invalid_argument("unknown argument: " + argument);
    }
  }
  if (!resume_seen || !out_seen || !checkpoint_seen || !sweeps_seen ||
      !precision_seen || opt.resume.empty() || opt.out.empty() ||
      opt.checkpoint.empty())
    throw std::invalid_argument("all replay options are required");
  if (opt.precision != "fp64" && opt.precision != "dd")
    throw std::invalid_argument("--precision must be fp64 or dd");
  return opt;
}

void validate_paths(const Options& opt) {
  const std::filesystem::path resume =
      std::filesystem::weakly_canonical(opt.resume);
  const std::vector<std::filesystem::path> outputs = {
      std::filesystem::weakly_canonical(opt.out),
      std::filesystem::weakly_canonical(opt.checkpoint),
      std::filesystem::weakly_canonical(opt.checkpoint + ".tmp"),
  };
  for (const auto& path : outputs) {
    if (std::filesystem::exists(path))
      throw std::runtime_error("refusing to overwrite " + path.string());
    if (path == resume)
      throw std::runtime_error("replay outputs must not replace the input checkpoint");
  }
  for (std::size_t first = 0; first < outputs.size(); ++first)
    for (std::size_t second = first + 1; second < outputs.size(); ++second)
      if (outputs[first] == outputs[second])
        throw std::runtime_error("replay output paths must be distinct");
}

void write_metric(std::ostream& out, double value, bool finite) {
  if (finite && std::isfinite(value))
    out << value;
  else
    out << "null";
}

void check_output(const std::ofstream& out, const std::string& location) {
  if (!out) throw std::runtime_error("diagnostic output write failed at " + location);
}

void write_header(std::ofstream& out, const dqmc::Parameters& params,
                  const std::string& precision, std::uint64_t start_sweep,
                  double bound) {
  out << "{\"header\":{\"backend\":\"gpu\",\"precision\":\"" << precision
      << "\",\"lx\":" << params.lx << ",\"ly\":" << params.ly
      << ",\"slices\":" << params.slices << ",\"dtau\":" << params.dtau
      << ",\"U\":" << params.abs_u << ",\"mu\":" << params.mu
      << ",\"seed\":" << params.seed << ",\"green_rebuild_interval\":"
      << params.green_rebuild_interval << ",\"recompute_after_sweep\":"
      << params.recompute_after_sweep << ",\"start_sweep\":" << start_sweep
      << ",\"bound\":" << bound << "}}\n";
  out.flush();
  check_output(out, "header");
}

void write_record(std::ofstream& out, const dqmc::gpu::SweepRecord& record,
                  const dqmc::Parameters& params, const std::string& precision) {
  out << "{\"sweep\":" << record.sweep_tag
      << ",\"backend\":\"gpu\",\"precision\":\"" << precision
      << "\",\"green_rebuild_interval\":" << params.green_rebuild_interval
      << ",\"accepted\":" << record.accepted
      << ",\"attempted\":" << record.attempted
      << ",\"green_rebuilds\":" << record.green_rebuilds
      << ",\"raw_max_green_frobenius_drift_per_site\":";
  write_metric(out, record.raw_drift.frobenius_per_site, record.raw_drift.finite);
  out << ",\"raw_max_green_diagonal_drift\":";
  write_metric(out, record.raw_drift.diagonal, record.raw_drift.finite);
  out << ",\"cumulative_max_green_frobenius_drift_per_site\":";
  write_metric(out, record.cumulative_drift.frobenius_per_site,
               record.cumulative_drift.finite);
  out << ",\"cumulative_max_green_diagonal_drift\":";
  write_metric(out, record.cumulative_drift.diagonal,
               record.cumulative_drift.finite);
  out << ",\"raw_green_drift_finite\":"
      << (record.raw_drift.finite && std::isfinite(record.raw_drift.frobenius_per_site) &&
                  std::isfinite(record.raw_drift.diagonal)
              ? "true"
              : "false")
      << ",\"green_drift_finite\":"
      << (record.cumulative_drift.finite &&
                  std::isfinite(record.cumulative_drift.frobenius_per_site) &&
                  std::isfinite(record.cumulative_drift.diagonal)
              ? "true"
              : "false")
      << "}\n";
  out.flush();
  check_output(out, "sweep " + std::to_string(record.sweep_tag));
}

void write_status(std::ofstream& out, int completed,
                  std::uint64_t final_sweep, const char* outcome) {
  out << "{\"status\":{\"completed_sweeps\":" << completed
      << ",\"final_sweep\":" << final_sweep << ",\"outcome\":\"" << outcome
      << "\"}}\n";
}

template <typename Real>
int run(const Options& opt, const std::string& precision) {
  constexpr double bound = 2e-8;
  std::ofstream out;
  std::uint64_t start_sweep = 0;
  int completed = 0;
  bool header_written = false;
  try {
    dqmc::detail::CheckpointState state = dqmc::detail::read_checkpoint(opt.resume);
    dqmc::gpu::GpuSolver<Real> solver(state);
    solver.set_green_rebuild_interval(1);
    start_sweep = solver.sweep_tag();
    if (static_cast<std::uint64_t>(opt.sweeps) >
        std::numeric_limits<std::uint64_t>::max() - start_sweep)
      throw std::overflow_error("requested replay sweep tag overflows uint64");
    const dqmc::Parameters& params = solver.params();

    out.open(opt.out, std::ios::out | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open diagnostic output: " + opt.out);
    out << std::setprecision(17);
    write_header(out, params, precision, start_sweep, bound);
    header_written = true;

    bool exceeded = false;
    for (int index = 0; index < opt.sweeps; ++index) {
      const dqmc::gpu::SweepRecord record = solver.sweep();
      const std::uint64_t expected_sweep =
          start_sweep + static_cast<std::uint64_t>(index) + 1;
      if (record.sweep_tag != expected_sweep)
        throw std::runtime_error("sweep-tag gate failed at sweep " +
                                 std::to_string(expected_sweep));
      ++completed;
      write_record(out, record, params, precision);
      try {
        solver.save_checkpoint(opt.checkpoint);
      } catch (const std::exception& error) {
        throw std::runtime_error("checkpoint failure at sweep " +
                                 std::to_string(record.sweep_tag) + ": " +
                                 error.what());
      }

      const bool finite =
          record.raw_drift.finite && record.cumulative_drift.finite &&
          std::isfinite(record.raw_drift.frobenius_per_site) &&
          std::isfinite(record.raw_drift.diagonal) &&
          std::isfinite(record.cumulative_drift.frobenius_per_site) &&
          std::isfinite(record.cumulative_drift.diagonal);
      exceeded = !finite ||
                 record.cumulative_drift.frobenius_per_site > bound ||
                 record.cumulative_drift.diagonal > bound;
      if (exceeded) break;
    }

    const std::uint64_t final_sweep = start_sweep + completed;
    write_status(out, completed, final_sweep,
                 exceeded ? "drift_exceeded" : "completed");
    out.flush();
    check_output(out, "status");
    std::cerr << (exceeded ? "drift exceeded or became non-finite"
                           : "replay completed")
              << " after " << completed << " sweeps at sweep " << final_sweep
              << '\n';
    return exceeded ? 3 : 0;
  } catch (...) {
    if (header_written) {
      write_status(out, completed, start_sweep + completed, "error");
      out.flush();
    }
    throw;
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    validate_paths(opt);
    if (opt.precision == "fp64") return run<double>(opt, opt.precision);
    return run<dqmc::gpu::DoubleDouble>(opt, opt.precision);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    if (argc > 0) std::cerr << usage(argv[0]) << '\n';
    return 1;
  }
}
