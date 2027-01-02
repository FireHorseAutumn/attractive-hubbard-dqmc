#include "checkpoint_internal.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace dqmc {
namespace {

const char kMagic[8] = {'D', 'Q', 'M', 'C', 'C', 'K', 'P', 'T'};

std::uint64_t fnv1a_update(std::uint64_t hash, const void* data,
                           std::size_t size) {
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

template <typename T>
void put(std::string& buffer, std::uint64_t& hash, const T& value) {
  buffer.append(reinterpret_cast<const char*>(&value), sizeof(T));
  hash = fnv1a_update(hash, &value, sizeof(T));
}

void put_blob(std::string& buffer, std::uint64_t& hash, const void* data,
              std::uint64_t size) {
  buffer.append(static_cast<const char*>(data), size);
  hash = fnv1a_update(hash, data, size);
}

class Reader {
 public:
  Reader(const char* data, std::size_t size) : data_(data), size_(size) {}

  template <typename T>
  T get() {
    T value;
    if (offset_ + sizeof(T) > size_)
      throw std::runtime_error("checkpoint truncated");
    std::memcpy(&value, data_ + offset_, sizeof(T));
    hash_ = fnv1a_update(hash_, &value, sizeof(T));
    offset_ += sizeof(T);
    return value;
  }

  void get_blob(void* dest, std::uint64_t size) {
    if (offset_ + size > size_) throw std::runtime_error("checkpoint truncated");
    std::memcpy(dest, data_ + offset_, size);
    hash_ = fnv1a_update(hash_, dest, size);
    offset_ += size;
  }

  std::uint64_t hash() const { return hash_; }
  std::size_t offset() const { return offset_; }

 private:
  const char* data_;
  std::size_t size_;
  std::size_t offset_ = 0;
  std::uint64_t hash_ = 14695981039346656037ULL;
};

}  // namespace

namespace detail {

void write_checkpoint(const std::string& path, const CheckpointState& state) {
  const Parameters& params = state.params;
  if (params.slices % params.green_rebuild_interval != 0 &&
      !params.recompute_after_sweep)
    throw std::runtime_error(
        "checkpointing requires a boundary Green rebuild");

  std::string buffer;
  std::uint64_t hash = 14695981039346656037ULL;
  put_blob(buffer, hash, kMagic, sizeof(kMagic));
  put(buffer, hash, Solver::checkpoint_version);
  put(buffer, hash, params.lx);
  put(buffer, hash, params.ly);
  put(buffer, hash, params.slices);
  put(buffer, hash, params.t);
  put(buffer, hash, params.abs_u);
  put(buffer, hash, params.mu);
  put(buffer, hash, params.dtau);
  put(buffer, hash, params.seed);
  const std::uint32_t interval =
      static_cast<std::uint32_t>(params.green_rebuild_interval);
  const std::uint8_t after_sweep = params.recompute_after_sweep ? 1 : 0;
  put(buffer, hash, interval);
  put(buffer, hash, after_sweep);
  put(buffer, hash, state.accepted);
  put(buffer, hash, state.attempted);
  put(buffer, hash, state.sweep_tag);

  const std::uint64_t field_count = state.fields.size();
  put(buffer, hash, field_count);
  put_blob(buffer, hash, state.fields.data(), field_count);

  for (const Matrix& b : state.bmat)
    put_blob(buffer, hash, b.data(), sizeof(double) * b.size());

  std::ostringstream rng_stream;
  rng_stream << state.rng;
  const std::string rng_text = rng_stream.str();
  const std::uint64_t rng_size = rng_text.size();
  put(buffer, hash, rng_size);
  put_blob(buffer, hash, rng_text.data(), rng_size);

  buffer.append(reinterpret_cast<const char*>(&hash), sizeof(hash));

  const std::string tmp_path = path + ".tmp";
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open checkpoint for writing");
    out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    if (!out) throw std::runtime_error("checkpoint write failed");
  }
  if (std::rename(tmp_path.c_str(), path.c_str()) != 0)
    throw std::runtime_error("checkpoint rename failed");
}

CheckpointState read_checkpoint(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open checkpoint");
  const std::streamsize size = in.tellg();
  in.seekg(0);
  std::string buffer(static_cast<std::size_t>(size), '\0');
  in.read(buffer.data(), size);
  if (!in) throw std::runtime_error("checkpoint read failed");

  if (buffer.size() < sizeof(kMagic) + sizeof(std::uint64_t))
    throw std::runtime_error("checkpoint too small");
  Reader reader(buffer.data(), buffer.size());

  char magic[8];
  reader.get_blob(magic, sizeof(magic));
  if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0)
    throw std::runtime_error("not a DQMC checkpoint");
  const std::uint32_t version = reader.get<std::uint32_t>();
  if (version != 1 && version != Solver::checkpoint_version)
    throw std::runtime_error("unsupported checkpoint version");

  CheckpointState state;
  Parameters& params = state.params;
  params.lx = reader.get<int>();
  params.ly = reader.get<int>();
  params.slices = reader.get<int>();
  params.t = reader.get<double>();
  params.abs_u = reader.get<double>();
  params.mu = reader.get<double>();
  params.dtau = reader.get<double>();
  params.seed = reader.get<std::uint64_t>();
  if (version == 1) {
    const std::uint8_t flags = reader.get<std::uint8_t>();
    if ((flags & 0xfc) != 0)
      throw std::runtime_error("unknown version-1 checkpoint flags");
    params.green_rebuild_interval =
        (flags & 1) != 0 ? 1 : params.slices + 1;
    params.recompute_after_sweep = (flags & 2) != 0;
  } else {
    const std::uint32_t interval = reader.get<std::uint32_t>();
    if (interval == 0 ||
        interval > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error("invalid checkpoint Green rebuild interval");
    params.green_rebuild_interval = static_cast<int>(interval);
    const std::uint8_t after_sweep = reader.get<std::uint8_t>();
    if (after_sweep > 1)
      throw std::runtime_error("invalid checkpoint after-sweep flag");
    params.recompute_after_sweep = after_sweep != 0;
  }

  if (params.lx <= 0 || params.ly <= 0 || params.slices <= 0 ||
      params.dtau <= 0.0 || params.green_rebuild_interval <= 0)
    throw std::runtime_error("invalid DQMC checkpoint parameters");

  state.accepted = reader.get<std::uint64_t>();
  state.attempted = reader.get<std::uint64_t>();
  state.sweep_tag = reader.get<std::uint64_t>();

  const int nsites = params.lx * params.ly;
  const std::uint64_t field_count = reader.get<std::uint64_t>();
  if (field_count !=
      static_cast<std::uint64_t>(nsites) * params.slices)
    throw std::runtime_error("checkpoint field count mismatch");
  state.fields.resize(field_count);
  reader.get_blob(state.fields.data(), field_count);
  for (const auto field : state.fields)
    if (field != -1 && field != 1)
      throw std::runtime_error("checkpoint field value out of range");

  state.bmat.assign(params.slices, Matrix(nsites, nsites));
  for (Matrix& b : state.bmat)
    reader.get_blob(b.data(), sizeof(double) * b.size());

  const std::uint64_t rng_size = reader.get<std::uint64_t>();
  std::string rng_text(rng_size, '\0');
  reader.get_blob(rng_text.data(), rng_size);

  std::uint64_t stored_hash;
  if (reader.offset() + sizeof(stored_hash) != buffer.size())
    throw std::runtime_error("checkpoint size mismatch");
  std::memcpy(&stored_hash, buffer.data() + reader.offset(),
              sizeof(stored_hash));
  if (stored_hash != reader.hash())
    throw std::runtime_error("checkpoint checksum mismatch");

  std::istringstream rng_stream(rng_text);
  rng_stream >> state.rng;
  if (!rng_stream) throw std::runtime_error("checkpoint RNG state unreadable");

  return state;
}

}  // namespace detail

void Solver::save_checkpoint(const std::string& path,
                             std::uint64_t sweep_tag) const {
  const detail::CheckpointState state{params_, accepted_, attempted_, sweep_tag,
                                      fields_, bmat_, rng_};
  detail::write_checkpoint(path, state);
}

Solver Solver::load_checkpoint(const std::string& path) {
  detail::CheckpointState state = detail::read_checkpoint(path);
  Solver solver(state.params, UninitializedTag{});
  solver.accepted_ = state.accepted;
  solver.attempted_ = state.attempted;
  solver.sweep_tag_ = state.sweep_tag;
  solver.fields_ = std::move(state.fields);
  solver.bmat_ = std::move(state.bmat);
  solver.rng_ = std::move(state.rng);
  solver.green_ = solver.green_at_slice_wide(0);
  return solver;
}

}  // namespace dqmc
