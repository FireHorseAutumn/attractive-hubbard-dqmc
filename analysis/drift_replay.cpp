#include "dqmc/dqmc.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct Options {
  std::string resume;
  std::string out;
  std::string checkpoint;
  int sweeps = 100;
};

[[noreturn]] void usage(const char* argv0) {
  std::cerr << "usage: " << argv0
            << " --resume FILE --out FILE [--checkpoint FILE] [--sweeps 100]\n";
  std::exit(2);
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
    else if (arg == "--checkpoint") opt.checkpoint = next();
    else if (arg == "--sweeps") opt.sweeps = std::stoi(next());
    else usage(argv[0]);
  }
  if (opt.resume.empty() || opt.out.empty() || opt.sweeps <= 0) usage(argv[0]);
  return opt;
}

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse(argc, argv);
  constexpr double bound = 2e-8;
  try {
    if (std::filesystem::exists(opt.out) ||
        (!opt.checkpoint.empty() && std::filesystem::exists(opt.checkpoint)))
      throw std::runtime_error("refusing to overwrite a diagnostic artifact");
    dqmc::Solver solver = dqmc::Solver::load_checkpoint(opt.resume);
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
      solver.sweep();
      completed = i + 1;
      const std::uint64_t sweep = start_sweep + static_cast<std::uint64_t>(i) + 1;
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
