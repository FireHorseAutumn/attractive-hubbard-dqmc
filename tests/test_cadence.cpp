#include "dqmc/dqmc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
  if (!condition) {
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
  }
}

bool same_matrix_bits(const dqmc::Matrix& a, const dqmc::Matrix& b) {
  return a.rows() == b.rows() && a.cols() == b.cols() &&
         std::memcmp(a.data(), b.data(), sizeof(double) * a.size()) == 0;
}

void test_invalid_intervals() {
  for (int interval : {0, -1}) {
    dqmc::Parameters params;
    params.green_rebuild_interval = interval;
    bool threw = false;
    try {
      dqmc::Solver solver(params);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "invalid Green rebuild interval is rejected");
  }
}

void test_interval_setter() {
  dqmc::Parameters params;
  params.lx = 2;
  params.ly = 2;
  params.slices = 4;
  dqmc::Solver solver(params);
  const dqmc::Matrix before = solver.green();
  solver.set_green_rebuild_interval(3);
  check(solver.params().green_rebuild_interval == 3 &&
            same_matrix_bits(solver.green(), before),
        "cadence setter preserves the current Green matrix");
  for (int interval : {0, -1}) {
    bool threw = false;
    try {
      solver.set_green_rebuild_interval(interval);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw && solver.params().green_rebuild_interval == 3,
          "cadence setter rejects an invalid interval without changing state");
  }
}

bool test_interval_case(int interval, int lx, int ly, int slices, double dtau,
                        std::uint64_t seed) {
  dqmc::Parameters params;
  params.lx = lx;
  params.ly = ly;
  params.slices = slices;
  params.dtau = dtau;
  params.abs_u = 5.0;
  params.mu = -0.692232;
  params.seed = seed;
  params.green_rebuild_interval = interval;
  params.recompute_after_sweep = true;
  dqmc::Solver solver(params);
  constexpr int sweeps = 4;
  for (int i = 0; i < sweeps; ++i) solver.sweep();

  const int rebuilds_per_sweep =
      slices / interval + (slices % interval == 0 ? 0 : 1);
  const std::uint64_t expected_rebuilds =
      static_cast<std::uint64_t>(sweeps * rebuilds_per_sweep);
  const dqmc::Matrix reference = solver.green_at_slice(0);
  const double frobenius = solver.max_green_frobenius_drift();
  const double per_site_frobenius = frobenius / (lx * ly);
  const double diagonal = solver.max_green_diagonal_drift();
  const std::string label = "interval=" + std::to_string(interval) +
                            " L=" + std::to_string(lx) +
                            " M=" + std::to_string(slices) +
                            " seed=" + std::to_string(seed);
  const bool structure_passes =
      solver.green_drift_finite() && solver.green().allFinite() &&
      reference.allFinite() && solver.green_rebuilds() == expected_rebuilds &&
      same_matrix_bits(solver.green(), reference);
  check(structure_passes, label + ": rebuild count and boundary Green");
  const bool drift_passes = std::isfinite(per_site_frobenius) &&
                            std::isfinite(diagonal) &&
                            per_site_frobenius <= 2e-8 && diagonal <= 2e-8;
  std::cout << std::setprecision(17) << label
            << ": rebuilds=" << solver.green_rebuilds()
            << " frobenius_drift=" << frobenius
            << " per_site_frobenius_drift=" << per_site_frobenius
            << " max_diagonal_drift=" << diagonal
            << " status=" << (structure_passes && drift_passes ? "pass" : "reject")
            << '\n';
  return structure_passes && drift_passes;
}

}  // namespace

int main() {
  test_invalid_intervals();
  test_interval_setter();
  int selected_interval = 0;
  for (int interval : {1, 2, 4, 8, 16, 32}) {
    bool interval_passes = true;
    for (std::uint64_t seed : {20261231ULL, 20261232ULL, 20261233ULL}) {
      interval_passes &= test_interval_case(interval, 2, 2, 160, 0.05, seed);
      interval_passes &= test_interval_case(interval, 14, 14, 67, 0.1, seed);
    }
    if (interval_passes) selected_interval = interval;
  }
  check(selected_interval > 0, "at least the default interval passes the drift scan");
  std::cout << "selected_interval=" << selected_interval << '\n';
  if (failures == 0) {
    std::cout << "Green rebuild-cadence drift scan completed.\n";
    return EXIT_SUCCESS;
  }
  std::cout << failures << " Green rebuild-cadence structural checks failed.\n";
  return EXIT_FAILURE;
}
