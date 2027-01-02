#include "dqmc/dqmc.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& name) {
  if (condition) {
    std::cout << "PASS " << name << "\n";
  } else {
    std::cout << "FAIL " << name << "\n";
    ++failures;
  }
}

dqmc::Parameters test_params() {
  dqmc::Parameters params;
  params.lx = 4;
  params.ly = 4;
  params.slices = 24;
  params.dtau = 0.1;
  params.abs_u = 2.0;
  params.mu = 0.3;
  params.seed = 999;
  return params;
}

struct Sample {
  double density;
  double energy;
  double double_occupancy;
  double pair_structure;
  double minus_kinetic_x;
};

Sample sample(const dqmc::Solver& solver) {
  return {solver.density(), solver.energy(), solver.double_occupancy(),
          solver.pair_structure(), solver.minus_kinetic_x()};
}

bool same_sample(const Sample& a, const Sample& b) {
  return a.density == b.density && a.energy == b.energy &&
         a.double_occupancy == b.double_occupancy &&
         a.pair_structure == b.pair_structure &&
         a.minus_kinetic_x == b.minus_kinetic_x;
}

bool same_matrix_bits(const dqmc::Matrix& a, const dqmc::Matrix& b) {
  return a.rows() == b.rows() && a.cols() == b.cols() &&
         std::memcmp(a.data(), b.data(), sizeof(double) * a.size()) == 0;
}

bool same_parameters(const dqmc::Parameters& a, const dqmc::Parameters& b) {
  return a.lx == b.lx && a.ly == b.ly && a.slices == b.slices &&
         a.t == b.t && a.abs_u == b.abs_u && a.mu == b.mu &&
         a.dtau == b.dtau && a.seed == b.seed &&
         a.green_rebuild_interval == b.green_rebuild_interval &&
         a.recompute_after_sweep == b.recompute_after_sweep;
}

std::string read_bytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const std::streamsize size = in.tellg();
  in.seekg(0);
  std::string bytes(static_cast<size_t>(size), '\0');
  in.read(bytes.data(), size);
  return bytes;
}

void bitwise_trajectory(const std::string& path, int interval,
                        bool recompute_after_sweep, const std::string& name) {
  const int total = 30;
  const int split = 12;
  dqmc::Parameters params = test_params();
  params.green_rebuild_interval = interval;
  params.recompute_after_sweep = recompute_after_sweep;

  dqmc::Solver uninterrupted(params);
  std::vector<Sample> reference;
  for (int i = 0; i < total; ++i) {
    uninterrupted.sweep();
    reference.push_back(sample(uninterrupted));
  }

  dqmc::Solver first(params);
  for (int i = 0; i < split; ++i) first.sweep();
  first.save_checkpoint(path, split);

  dqmc::Solver resumed = dqmc::Solver::load_checkpoint(path);
  check(same_matrix_bits(resumed.green(), first.green()),
        name + ": boundary Green is bitwise identical after loading");
  check(resumed.params().green_rebuild_interval == interval &&
            resumed.params().recompute_after_sweep == recompute_after_sweep,
        name + ": Green cadence survives the round trip");
  check(resumed.accepted() == first.accepted() &&
            resumed.attempted() == first.attempted(),
        name + ": counters survive the round trip");
  check(resumed.sweep_tag() == static_cast<std::uint64_t>(split),
        name + ": sweep tag survives the round trip");

  bool identical = true;
  for (int i = split; i < total; ++i) {
    resumed.sweep();
    if (!same_sample(sample(resumed), reference[static_cast<size_t>(i)]))
      identical = false;
  }
  check(identical, name + ": resumed trajectory is bitwise identical");

  check(resumed.accepted() == uninterrupted.accepted() &&
            resumed.attempted() == uninterrupted.attempted(),
        name + ": final counters match the uninterrupted run");
}

void version_one_readability(const std::string& fixture_dir,
                             const std::string& resaved_path) {
  const std::string v1_path = fixture_dir + "/checkpoint_v1.bin";
  const std::string v2_path = fixture_dir + "/checkpoint.bin";
  dqmc::Solver v1 = dqmc::Solver::load_checkpoint(v1_path);
  dqmc::Solver v2 = dqmc::Solver::load_checkpoint(v2_path);

  check(same_parameters(v1.params(), v2.params()),
        "version-1 loading preserves parameters and cadence");
  check(v1.accepted() == v2.accepted() &&
            v1.attempted() == v2.attempted() &&
            v1.sweep_tag() == v2.sweep_tag(),
        "version-1 loading preserves counters and sweep tag");
  check(same_matrix_bits(v1.green(), v2.green()) &&
            same_matrix_bits(v1.green(), v1.green_at_slice(0)),
        "version-1 loading reproduces the immediate Green bits");
  check(v1.green_rebuilds() == 0 && v2.green_rebuilds() == 0 &&
            v1.max_green_frobenius_drift() == 0.0 &&
            v2.max_green_frobenius_drift() == 0.0 &&
            v1.max_green_diagonal_drift() == 0.0 &&
            v2.max_green_diagonal_drift() == 0.0 &&
            v1.green_drift_finite() && v2.green_drift_finite(),
        "checkpoint loading leaves rebuild and drift diagnostics fresh");

  v1.save_checkpoint(resaved_path, v1.sweep_tag());
  check(read_bytes(resaved_path) == read_bytes(v2_path),
        "version-1 checkpoint re-saves to the committed version-2 bytes");
}

void tamper_rejection(const std::string& path) {
  dqmc::Solver solver(test_params());
  for (int i = 0; i < 3; ++i) solver.sweep();
  solver.save_checkpoint(path, 3);

  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const std::streamsize size = in.tellg();
  in.seekg(0);
  std::string bytes(static_cast<size_t>(size), '\0');
  in.read(bytes.data(), size);
  in.close();

  bytes[static_cast<size_t>(size) / 2] ^= 0x01;
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), size);
  }
  bool threw = false;
  try {
    dqmc::Solver::load_checkpoint(path);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "flipped payload byte is rejected");

  bytes[0] = 'X';
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), size);
  }
  threw = false;
  try {
    dqmc::Solver::load_checkpoint(path);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "bad magic is rejected");
}

void save_guard(const std::string& path) {
  dqmc::Parameters params = test_params();
  params.green_rebuild_interval = 5;
  params.recompute_after_sweep = false;
  dqmc::Solver solver(params);
  bool threw = false;
  try {
    solver.save_checkpoint(path, 0);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "save without a boundary Green rebuild is refused");
}

}  // namespace

int main() {
  const std::string path = "test_checkpoint.bin";
  bitwise_trajectory(path, 1, true, "interval one");
  bitwise_trajectory(path, 5, true, "nondivisor interval with boundary rebuild");
  bitwise_trajectory(path, test_params().slices, false,
                     "per-sweep interval without a duplicate rebuild");
  tamper_rejection(path);
  save_guard(path);
  version_one_readability(DQMC_TEST_FIXTURE_DIR, path);
  std::remove(path.c_str());
  std::remove((path + ".tmp").c_str());
  if (failures == 0) {
    std::cout << "all checkpoint tests passed\n";
    return 0;
  }
  std::cout << failures << " checkpoint tests failed\n";
  return 1;
}
