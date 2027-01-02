#pragma once

#include "dqmc/dqmc.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace dqmc::detail {

struct CheckpointState {
  Parameters params;
  std::uint64_t accepted = 0;
  std::uint64_t attempted = 0;
  std::uint64_t sweep_tag = 0;
  std::vector<std::int8_t> fields;
  std::vector<Matrix> bmat;
  std::mt19937_64 rng;
};

CheckpointState read_checkpoint(const std::string& path);
void write_checkpoint(const std::string& path, const CheckpointState& state);

}  // namespace dqmc::detail
