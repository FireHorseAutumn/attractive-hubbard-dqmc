#include "dqmc/dqmc.hpp"
#include "dqmc/lu_trace.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string resume;
  std::string out;
  std::string trace;
  std::string checkpoint;
  int sweeps = 40;
};

[[noreturn]] void usage(const char* argv0) {
  std::cerr << "usage: " << argv0
            << " --resume FILE --out FILE --trace FILE [--checkpoint FILE]"
               " [--sweeps 40]\n";
  std::exit(2);
}

int positive_int(const std::string& text, const char* argv0) {
  int value = 0;
  const char* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end || value <= 0) usage(argv0);
  return value;
}

Options parse(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage(argv[0]);
      return argv[++i];
    };
    if (arg == "--resume") opt.resume = next();
    else if (arg == "--out") opt.out = next();
    else if (arg == "--trace") opt.trace = next();
    else if (arg == "--checkpoint") opt.checkpoint = next();
    else if (arg == "--sweeps") opt.sweeps = positive_int(next(), argv[0]);
    else usage(argv[0]);
  }
  if (opt.resume.empty() || opt.out.empty() || opt.trace.empty() || opt.sweeps <= 0)
    usage(argv[0]);
  return opt;
}

}  // namespace

int main(int argc, char** argv) {
  constexpr double bound = 2e-8;
  constexpr std::uint64_t expected_start_sweep = 100;
  try {
    const Options opt = parse(argc, argv);
    std::vector<std::filesystem::path> outputs = {
        std::filesystem::weakly_canonical(opt.out),
        std::filesystem::weakly_canonical(opt.trace),
    };
    if (!opt.checkpoint.empty()) {
      const std::filesystem::path checkpoint =
          std::filesystem::weakly_canonical(opt.checkpoint);
      outputs.push_back(checkpoint);
      outputs.push_back(checkpoint.string() + ".tmp");
    }
    for (const auto& path : outputs)
      if (std::filesystem::exists(path))
        throw std::runtime_error("refusing to overwrite a diagnostic artifact");
    for (std::size_t i = 0; i < outputs.size(); ++i)
      for (std::size_t j = i + 1; j < outputs.size(); ++j)
        if (outputs[i] == outputs[j])
          throw std::runtime_error("diagnostic output paths must be distinct");
    dqmc::detail::set_lu_trace_path(opt.trace);
    dqmc::detail::LuTraceScope checkpoint_scope("checkpoint_load",
                                                 expected_start_sweep);
    dqmc::Solver solver = dqmc::Solver::load_checkpoint(opt.resume);
    if (solver.sweep_tag() != expected_start_sweep)
      throw std::runtime_error("unexpected checkpoint sweep tag");
    solver.set_green_rebuild_interval(1);
    const dqmc::Parameters& params = solver.params();
    const std::uint64_t start_sweep = solver.sweep_tag();
    std::ofstream out(opt.out);
    if (!out) throw std::runtime_error("cannot open diagnostic output");
    out << std::setprecision(17);
    out << "{\"header\":{\"lx\":" << params.lx << ",\"ly\":" << params.ly
        << ",\"slices\":" << params.slices << ",\"dtau\":" << params.dtau
        << ",\"U\":" << params.abs_u << ",\"mu\":" << params.mu
        << ",\"seed\":" << params.seed << ",\"green_rebuild_interval\":"
        << params.green_rebuild_interval << ",\"start_sweep\":" << start_sweep
        << ",\"bound\":" << bound << "}}\n";

    bool exceeded = false;
    int completed = 0;
    for (int i = 0; i < opt.sweeps; ++i) {
      const std::uint64_t sweep = start_sweep + static_cast<std::uint64_t>(i) + 1;
      {
        dqmc::detail::LuTraceScope sweep_scope("replay", sweep);
        solver.sweep();
      }
      completed = i + 1;
      if (solver.green_rebuilds() !=
          static_cast<std::uint64_t>(completed) * params.slices)
        throw std::runtime_error("unexpected Green rebuild count");
      const double per_site =
          solver.max_green_frobenius_drift() / (params.lx * params.ly);
      const double diagonal = solver.max_green_diagonal_drift();
      const bool finite = solver.green_drift_finite() && std::isfinite(per_site) &&
                          std::isfinite(diagonal);
      out << "{\"sweep\":" << sweep << ",\"accepted\":" << solver.accepted()
          << ",\"attempted\":" << solver.attempted()
          << ",\"green_rebuilds\":" << solver.green_rebuilds()
          << ",\"cumulative_max_green_frobenius_drift_per_site\":";
      if (std::isfinite(per_site)) out << per_site;
      else out << "null";
      out << ",\"cumulative_max_green_diagonal_drift\":";
      if (std::isfinite(diagonal)) out << diagonal;
      else out << "null";
      out << ",\"green_drift_finite\":" << finite << "}\n";
      out.flush();
      exceeded = !finite || per_site > bound || diagonal > bound;
      if (exceeded) break;
    }

    const std::uint64_t final_sweep = start_sweep + completed;
    if (!opt.checkpoint.empty()) solver.save_checkpoint(opt.checkpoint, final_sweep);
    out << "{\"status\":{\"completed_sweeps\":" << completed
        << ",\"final_sweep\":" << final_sweep << ",\"outcome\":\""
        << (exceeded ? "drift_exceeded" : "completed") << "\"}}\n";
    std::cerr << (exceeded ? "drift exceeded" : "replay completed") << " after "
              << completed << " sweeps at sweep " << final_sweep << '\n';
    return exceeded ? 3 : 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
