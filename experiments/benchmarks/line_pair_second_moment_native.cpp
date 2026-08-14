// Exact bounded native public-moment screen for the second pair-refinement
// round on a line graph.  The mathematical identity and result scope are in
// docs/PAIR354_SECOND_ROUND_DESIGN.md.  This implementation specializes the
// first production channel to p=2^19-1 and moments 1,2,3,4.

#include "line_pair_second_moment_native_api.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ilg_tower::pair_second_moment {
namespace {

constexpr std::uint32_t kModulus = (1U << 19U) - 1U;
constexpr std::uint64_t kMask64 = std::numeric_limits<std::uint64_t>::max();
constexpr std::array<std::uint64_t, 3> kSeeds{
    0x243F6A8885A308D3ULL,
    0x13198A2E03707344ULL,
    0xA4093822299F31D0ULL,
};
constexpr std::uint32_t kNonedge = 2U;

std::uint64_t CheckedAdd(std::uint64_t left, std::uint64_t right,
                         const char* context) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::overflow_error(context);
  }
  return left + right;
}

std::uint64_t CheckedMultiply(std::uint64_t left, std::uint64_t right,
                              const char* context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::overflow_error(context);
  }
  return left * right;
}

std::uint32_t ReduceM19(std::uint64_t value) noexcept {
  value = (value & kModulus) + (value >> 19U);
  value = (value & kModulus) + (value >> 19U);
  value = (value & kModulus) + (value >> 19U);
  value = (value & kModulus) + (value >> 19U);
  const auto folded = static_cast<std::uint32_t>(value);
  return folded >= kModulus ? folded - kModulus : folded;
}

std::uint32_t MultiplyM19(std::uint32_t left, std::uint32_t right) noexcept {
  return ReduceM19(static_cast<std::uint64_t>(left) * right);
}

std::uint64_t SplitMix64(std::uint64_t value) noexcept {
  value = (value + 0x9E3779B97F4A7C15ULL) & kMask64;
  value = ((value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL) & kMask64;
  value = ((value ^ (value >> 27U)) * 0x94D049BB133111EBULL) & kMask64;
  return value ^ (value >> 31U);
}

std::uint32_t ColorToken(const FirstColor& color, std::uint32_t modulus,
                         std::uint32_t channel, std::uint32_t domain) {
  if (modulus < 2 || channel >= kSeeds.size()) {
    throw std::invalid_argument("invalid public token channel or modulus");
  }
  auto state = SplitMix64(kSeeds[channel] ^ SplitMix64(domain));
  std::uint64_t length = 0;
  for (const auto value : color) {
    ++length;
    state = SplitMix64(state ^ SplitMix64(
                                   static_cast<std::uint64_t>(value) ^ (length << 32U)));
  }
  state = SplitMix64(state ^ length);
  return static_cast<std::uint32_t>(state % modulus);
}

bool PlansEqual(const SparsePlan& left, const SparsePlan& right) noexcept {
  return left.ordered_pair_states == right.ordered_pair_states &&
         left.representative_row_states == right.representative_row_states &&
         left.representative_deviation_entries ==
             right.representative_deviation_entries &&
         left.weighted_deviation_entries == right.weighted_deviation_entries &&
         left.nested_deviation_updates == right.nested_deviation_updates &&
         left.weighted_nested_deviation_updates ==
             right.weighted_nested_deviation_updates &&
         left.radius_four_target_evaluations ==
             right.radius_four_target_evaluations &&
         left.weighted_radius_four_targets == right.weighted_radius_four_targets &&
         left.line_degree_classes == right.line_degree_classes &&
         left.max_deviation_support == right.max_deviation_support &&
         left.max_radius_four_ball == right.max_radius_four_ball &&
         left.input_payload_bytes == right.input_payload_bytes &&
         left.shared_working_payload_bytes == right.shared_working_payload_bytes &&
         left.per_worker_payload_bytes == right.per_worker_payload_bytes &&
         left.estimated_peak_payload_bytes == right.estimated_peak_payload_bytes &&
         left.root_vertices == right.root_vertices &&
         left.line_vertices == right.line_vertices &&
         left.point_orbits == right.point_orbits &&
         left.endpoint_sha256 == right.endpoint_sha256 &&
         left.orbit_sha256 == right.orbit_sha256 &&
         left.config_sha256 == right.config_sha256;
}

void ValidateMomentResult(const MomentResult& result) {
  if (result.channels != result.moduli.size() ||
      result.moments_per_channel != result.moment_orders.size() ||
      result.residues.size() !=
          static_cast<std::uint64_t>(result.channels) *
              result.moments_per_channel ||
      result.representative_ids.size() != result.point_orbits ||
      result.representative_residues.size() !=
          static_cast<std::uint64_t>(result.point_orbits) *
              result.moments_per_channel ||
      result.evaluated_representatives != result.point_orbits ||
      result.token_map_version != 1U ||
      std::all_of(result.config_sha256.begin(), result.config_sha256.end(),
                  [](std::uint8_t value) { return value == 0U; })) {
    throw std::invalid_argument("native moment result is incomplete or malformed");
  }
  for (std::uint32_t channel = 0; channel < result.channels; ++channel) {
    if (result.moduli[channel] < 2U) {
      throw std::invalid_argument("native moment result has an invalid modulus");
    }
    for (std::uint32_t moment = 0; moment < result.moments_per_channel; ++moment) {
      if (result.residues[channel * result.moments_per_channel + moment] >=
          result.moduli[channel]) {
        throw std::invalid_argument("native moment result has an unreduced residue");
      }
    }
  }
  auto representatives = result.representative_ids;
  if (std::any_of(representatives.begin(), representatives.end(),
                  [&](std::uint32_t value) {
                    return value >= result.line_vertices;
                  })) {
    throw std::invalid_argument("native moment result has an invalid representative");
  }
  std::sort(representatives.begin(), representatives.end());
  if (std::adjacent_find(representatives.begin(), representatives.end()) !=
      representatives.end()) {
    throw std::invalid_argument("native moment result repeats a representative");
  }
  if (!result.moduli.empty() &&
      std::any_of(result.representative_residues.begin(),
                  result.representative_residues.end(),
                  [&](std::uint32_t value) { return value >= result.moduli[0]; })) {
    throw std::invalid_argument(
        "native representative row moment is unreduced");
  }
}

struct Deviation {
  std::uint32_t target{};
  // The diagonal and adjacent common-neighbour coordinates can be as large
  // as a line-graph degree.  Keep this lane exact for every accepted graph.
  std::uint32_t common{};
  std::uint8_t atomic{};
};
static_assert(sizeof(Deviation) == 12);

class GraphIndex {
 public:
  explicit GraphIndex(EndpointTableView root) : root_(root) {
    if (root_.endpoints.size() % 2U != 0U) {
      throw std::invalid_argument("endpoint payload has odd length");
    }
    const auto edges = line_vertices();
    if (edges > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("native v1 edge identifiers require uint32");
    }
    root_degrees_.assign(root_.root_vertices, 0U);
    std::uint32_t previous_left = 0;
    std::uint32_t previous_right = 0;
    for (std::uint64_t edge = 0; edge < edges; ++edge) {
      const auto left = endpoint(edge, 0);
      const auto right = endpoint(edge, 1);
      if (left >= right || right >= root_.root_vertices) {
        throw std::invalid_argument("endpoints are not normalized simple-graph edges");
      }
      if (edge != 0 &&
          (left < previous_left || (left == previous_left && right <= previous_right))) {
        throw std::invalid_argument("endpoint rows are not strictly lexicographically sorted");
      }
      previous_left = left;
      previous_right = right;
      ++root_degrees_[left];
      ++root_degrees_[right];
    }

    offsets_.resize(static_cast<std::size_t>(root_.root_vertices) + 1U, 0U);
    for (std::uint32_t vertex = 0; vertex < root_.root_vertices; ++vertex) {
      offsets_[vertex + 1U] = offsets_[vertex] + root_degrees_[vertex];
    }
    incident_.resize(static_cast<std::size_t>(2U * edges));
    auto cursors = offsets_;
    for (std::uint64_t edge = 0; edge < edges; ++edge) {
      const auto left = endpoint(edge, 0);
      const auto right = endpoint(edge, 1);
      incident_[cursors[left]++] = static_cast<std::uint32_t>(edge);
      incident_[cursors[right]++] = static_cast<std::uint32_t>(edge);
    }

    line_degrees_.resize(edges);
    degree_values_.reserve(edges);
    std::uint32_t maximum = 0;
    for (std::uint64_t edge = 0; edge < edges; ++edge) {
      const auto degree = static_cast<std::uint64_t>(
                              root_degrees_[endpoint(edge, 0)]) +
                          root_degrees_[endpoint(edge, 1)] - 2U;
      if (degree > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("native v1 line degrees require uint32");
      }
      const auto exact_degree = static_cast<std::uint32_t>(degree);
      line_degrees_[edge] = exact_degree;
      maximum = std::max(maximum, exact_degree);
      degree_values_.push_back(exact_degree);
    }
    max_line_degree_ = maximum;
    std::sort(degree_values_.begin(), degree_values_.end());
    degree_values_.erase(std::unique(degree_values_.begin(), degree_values_.end()),
                         degree_values_.end());
    degree_bins_.resize(edges);
    degree_counts_.assign(degree_values_.size(), 0U);
    for (std::uint64_t edge = 0; edge < edges; ++edge) {
      const auto position = static_cast<std::uint32_t>(std::lower_bound(
          degree_values_.begin(), degree_values_.end(), line_degrees_[edge]) -
                                                       degree_values_.begin());
      degree_bins_[edge] = position;
      ++degree_counts_[position];
    }
  }

  [[nodiscard]] std::uint64_t line_vertices() const noexcept {
    return root_.line_vertices();
  }
  [[nodiscard]] std::uint32_t root_vertices() const noexcept {
    return root_.root_vertices;
  }
  [[nodiscard]] std::uint32_t endpoint(std::uint64_t edge,
                                       std::uint32_t side) const noexcept {
    return root_.endpoints[2U * edge + side];
  }
  [[nodiscard]] std::span<const std::uint32_t> incident(
      std::uint32_t vertex) const noexcept {
    return std::span<const std::uint32_t>(
        incident_.data() + offsets_[vertex],
        static_cast<std::size_t>(offsets_[vertex + 1U] - offsets_[vertex]));
  }
  [[nodiscard]] std::uint32_t other(std::uint32_t edge,
                                    std::uint32_t vertex) const noexcept {
    return endpoint(edge, 0) + endpoint(edge, 1) - vertex;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& root_degrees() const noexcept {
    return root_degrees_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& line_degrees() const noexcept {
    return line_degrees_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& degree_values() const noexcept {
    return degree_values_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& degree_bins() const noexcept {
    return degree_bins_;
  }
  [[nodiscard]] const std::vector<std::uint64_t>& degree_counts() const noexcept {
    return degree_counts_;
  }
  [[nodiscard]] std::uint32_t max_line_degree() const noexcept {
    return max_line_degree_;
  }
  [[nodiscard]] std::uint64_t incidence_payload_bytes() const noexcept {
    return offsets_.size() * sizeof(std::uint64_t) +
           incident_.size() * sizeof(std::uint32_t);
  }

 private:
  EndpointTableView root_;
  std::vector<std::uint32_t> root_degrees_;
  std::vector<std::uint64_t> offsets_;
  std::vector<std::uint32_t> incident_;
  std::vector<std::uint32_t> line_degrees_;
  std::vector<std::uint32_t> degree_values_;
  std::vector<std::uint32_t> degree_bins_;
  std::vector<std::uint64_t> degree_counts_;
  std::uint32_t max_line_degree_{};
};

class SupportBuilder {
 public:
  explicit SupportBuilder(const GraphIndex& graph)
      : graph_(graph), edge_stamps_(graph.line_vertices(), 0U),
        left_stamps_(graph.root_vertices(), 0U),
        right_stamps_(graph.root_vertices(), 0U),
        vertex_stamps_(graph.root_vertices(), 0U) {}

  void Build(std::uint32_t anchor, std::vector<Deviation>& output) {
    if (anchor >= graph_.line_vertices()) {
      throw std::invalid_argument("line-graph anchor lies out of range");
    }
    AdvanceEpoch();
    output.clear();
    relevant_vertices_.clear();
    const auto left = graph_.endpoint(anchor, 0);
    const auto right = graph_.endpoint(anchor, 1);
    relevant_vertices_.push_back(left);
    relevant_vertices_.push_back(right);
    for (const auto edge : graph_.incident(left)) {
      const auto other = graph_.other(edge, left);
      left_stamps_[other] = epoch_;
      relevant_vertices_.push_back(other);
    }
    for (const auto edge : graph_.incident(right)) {
      const auto other = graph_.other(edge, right);
      right_stamps_[other] = epoch_;
      relevant_vertices_.push_back(other);
    }
    std::sort(relevant_vertices_.begin(), relevant_vertices_.end());
    relevant_vertices_.erase(
        std::unique(relevant_vertices_.begin(), relevant_vertices_.end()),
        relevant_vertices_.end());

    for (const auto vertex : relevant_vertices_) {
      for (const auto target : graph_.incident(vertex)) {
        if (edge_stamps_[target] != epoch_) {
          edge_stamps_[target] = epoch_;
          output.push_back(Feature(anchor, target, left, right));
        }
      }
    }
  }

  [[nodiscard]] std::uint64_t BallSize(std::uint32_t anchor,
                                       std::uint32_t radius) {
    if (anchor >= graph_.line_vertices() || radius == 0) {
      return radius == 0 && anchor < graph_.line_vertices() ? 1U : 0U;
    }
    AdvanceEpoch();
    reached_.clear();
    frontier_.clear();
    next_frontier_.clear();
    const auto left = graph_.endpoint(anchor, 0);
    const auto right = graph_.endpoint(anchor, 1);
    vertex_stamps_[left] = epoch_;
    vertex_stamps_[right] = epoch_;
    reached_.push_back(left);
    reached_.push_back(right);
    frontier_ = reached_;
    for (std::uint32_t step = 0; step + 1U < radius; ++step) {
      next_frontier_.clear();
      for (const auto vertex : frontier_) {
        for (const auto edge : graph_.incident(vertex)) {
          const auto first = graph_.endpoint(edge, 0);
          const auto second = graph_.endpoint(edge, 1);
          for (const auto candidate : {first, second}) {
            if (vertex_stamps_[candidate] != epoch_) {
              vertex_stamps_[candidate] = epoch_;
              reached_.push_back(candidate);
              next_frontier_.push_back(candidate);
            }
          }
        }
      }
      frontier_.swap(next_frontier_);
      if (frontier_.empty()) {
        break;
      }
    }
    std::uint64_t count = 0;
    for (const auto vertex : reached_) {
      for (const auto edge : graph_.incident(vertex)) {
        if (edge_stamps_[edge] != epoch_) {
          edge_stamps_[edge] = epoch_;
          ++count;
        }
      }
    }
    return count;
  }

 private:
  void AdvanceEpoch() {
    ++epoch_;
    if (epoch_ == 0U) {
      std::fill(edge_stamps_.begin(), edge_stamps_.end(), 0U);
      std::fill(left_stamps_.begin(), left_stamps_.end(), 0U);
      std::fill(right_stamps_.begin(), right_stamps_.end(), 0U);
      std::fill(vertex_stamps_.begin(), vertex_stamps_.end(), 0U);
      epoch_ = 1U;
    }
  }

  [[nodiscard]] Deviation Feature(std::uint32_t anchor, std::uint32_t target,
                                  std::uint32_t left,
                                  std::uint32_t right) const {
    const auto first = graph_.endpoint(target, 0);
    const auto second = graph_.endpoint(target, 1);
    if (target == anchor) {
      return {target, graph_.line_degrees()[anchor], 0U};
    }
    const bool shares_left = first == left || second == left;
    const bool shares_right = first == right || second == right;
    if (shares_left || shares_right) {
      const auto center = shares_left ? left : right;
      const auto leaf = first + second - center;
      const auto triangle = shares_left ? right_stamps_[leaf] == epoch_
                                        : left_stamps_[leaf] == epoch_;
      const auto common = graph_.root_degrees()[center] - 2U +
                          static_cast<std::uint32_t>(triangle);
      return {target, common, 1U};
    }
    const auto common = static_cast<std::uint32_t>(left_stamps_[first] == epoch_) +
                        static_cast<std::uint32_t>(left_stamps_[second] == epoch_) +
                        static_cast<std::uint32_t>(right_stamps_[first] == epoch_) +
                        static_cast<std::uint32_t>(right_stamps_[second] == epoch_);
    if (common == 0 || common > 4U) {
      throw std::logic_error("radius-two support has invalid common-neighbour count");
    }
    return {target, common, 2U};
  }

  const GraphIndex& graph_;
  std::vector<std::uint32_t> edge_stamps_;
  std::vector<std::uint32_t> left_stamps_;
  std::vector<std::uint32_t> right_stamps_;
  std::vector<std::uint32_t> vertex_stamps_;
  std::vector<std::uint32_t> relevant_vertices_;
  std::vector<std::uint32_t> reached_;
  std::vector<std::uint32_t> frontier_;
  std::vector<std::uint32_t> next_frontier_;
  std::uint32_t epoch_{};
};

class Engine {
 public:
  Engine(EndpointTableView root, PointOrbitView orbits, MomentConfigView config)
      : root_(root), orbits_(orbits), config_(config), graph_(root) {
    ValidateConfiguration();
    ValidateOrbits();
    BuildPreflight();
  }

  [[nodiscard]] const SparsePlan& plan() const noexcept { return plan_; }

  MomentResult Evaluate() {
    BuildPalette();
    BuildBaseTable();
    const auto orbit_count = orbits_.representatives.size();
    const auto orbit_count_u32 = static_cast<std::uint32_t>(orbit_count);
    const auto workers = std::min<std::uint32_t>(
        config_.workers, std::max<std::uint32_t>(1U, orbit_count_u32));
    const auto boundaries = WorkBoundaries(workers);
    std::vector<std::array<std::uint64_t, 4>> partials(workers);
    std::vector<std::uint32_t> representative_rows(orbit_count * 4U, 0U);
    std::vector<std::uint64_t> update_counts(workers, 0U);
    std::vector<std::uint64_t> evaluated_counts(workers, 0U);
    std::vector<std::exception_ptr> failures(workers);
    std::vector<std::thread> pool;
    pool.reserve(workers > 0 ? workers - 1U : 0U);

    const auto run_worker = [&](std::uint32_t worker) {
      try {
        EvaluateRange(boundaries[worker], boundaries[worker + 1U],
                      partials[worker], representative_rows,
                      update_counts[worker], evaluated_counts[worker]);
      } catch (...) {
        failures[worker] = std::current_exception();
      }
    };
    for (std::uint32_t worker = 0; worker + 1U < workers; ++worker) {
      pool.emplace_back(run_worker, worker);
    }
    run_worker(workers - 1U);
    for (auto& thread : pool) {
      thread.join();
    }
    for (const auto& failure : failures) {
      if (failure) {
        std::rethrow_exception(failure);
      }
    }
    const auto observed_updates =
        std::accumulate(update_counts.begin(), update_counts.end(), std::uint64_t{0});
    if (observed_updates != plan_.nested_deviation_updates) {
      throw std::logic_error("native correction count disagrees with exact preflight");
    }
    const auto observed_representatives =
        std::accumulate(evaluated_counts.begin(), evaluated_counts.end(),
                        std::uint64_t{0});
    if (observed_representatives != orbit_count) {
      throw std::logic_error("native representative evaluation is incomplete");
    }

    MomentResult result;
    result.line_vertices = graph_.line_vertices();
    result.moduli.assign(config_.moduli.begin(), config_.moduli.end());
    result.moment_orders.assign(config_.moment_orders.begin(),
                                 config_.moment_orders.end());
    result.token_map_version = config_.token_map_version;
    result.config_sha256 = config_.config_sha256;
    result.channels = 1U;
    result.moments_per_channel = 4U;
    result.point_orbits = orbit_count_u32;
    result.evaluated_representatives =
        static_cast<std::uint32_t>(observed_representatives);
    result.residues.resize(4U, 0U);
    result.representative_ids.assign(orbits_.representatives.begin(),
                                     orbits_.representatives.end());
    result.representative_residues = std::move(representative_rows);
    for (std::uint32_t moment = 0; moment < 4U; ++moment) {
      std::uint64_t total = 0;
      for (std::uint32_t worker = 0; worker < workers; ++worker) {
        total += partials[worker][moment];
      }
      result.residues[moment] = ReduceM19(total);
    }
    return result;
  }

  [[nodiscard]] std::uint32_t palette_size() const noexcept {
    return static_cast<std::uint32_t>(colors_.size());
  }

 private:
  void ValidateConfiguration() const {
    if (config_.workers == 0 || config_.workers > 64U) {
      throw std::invalid_argument("workers must lie in [1,64]");
    }
    if (config_.moduli.size() != 1U || config_.moduli[0] != kModulus ||
        config_.moment_orders.size() != 4U) {
      throw std::invalid_argument("native v1 requires p=524287 and four moments");
    }
    for (std::uint32_t index = 0; index < 4U; ++index) {
      if (config_.moment_orders[index] != index + 1U) {
        throw std::invalid_argument("native v1 moment orders must be 1,2,3,4");
      }
    }
    if (config_.token_map_version != 1U ||
        std::all_of(config_.config_sha256.begin(), config_.config_sha256.end(),
                    [](std::uint8_t value) { return value == 0U; })) {
      throw std::invalid_argument("native token-map version or config binding is invalid");
    }
    constexpr auto kOldColorReserve =
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) *
            (3U * kModulus - 2U) +
        2U * kModulus;
    constexpr auto kSafeDeferredUpdates =
        (std::numeric_limits<std::uint64_t>::max() - kOldColorReserve) /
        (kModulus - 1U);
    if (config_.nested_deviation_update_cap > kSafeDeferredUpdates) {
      throw std::invalid_argument(
          "nested-update cap is unsafe for deferred uint64 modular reduction");
    }
    if (std::all_of(root_.sha256.begin(), root_.sha256.end(),
                    [](std::uint8_t value) { return value == 0U; }) ||
        std::all_of(orbits_.sha256.begin(), orbits_.sha256.end(),
                    [](std::uint8_t value) { return value == 0U; })) {
      throw std::invalid_argument("native endpoint or orbit binding is invalid");
    }
  }

  void ValidateOrbits() const {
    const auto edges = graph_.line_vertices();
    const auto count = orbits_.representatives.size();
    if (count > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("point-orbit count exceeds uint32");
    }
    if (orbits_.labels.size() != edges || orbits_.weights.size() != count ||
        (edges != 0 && count == 0)) {
      throw std::invalid_argument("point-orbit array shapes are inconsistent");
    }
    std::vector<std::uint64_t> observed(count, 0U);
    for (const auto label : orbits_.labels) {
      if (label >= count) {
        throw std::invalid_argument("point-orbit label lies out of range");
      }
      ++observed[label];
    }
    for (std::uint64_t orbit = 0; orbit < count; ++orbit) {
      const auto representative = orbits_.representatives[orbit];
      if (representative >= edges || orbits_.labels[representative] != orbit ||
          orbits_.weights[orbit] != observed[orbit] || observed[orbit] == 0U) {
        throw std::invalid_argument("point-orbit representative or weight is invalid");
      }
    }
  }

  void BuildPreflight() {
    const auto edges = graph_.line_vertices();
    const auto orbit_count = orbits_.representatives.size();
    plan_.root_vertices = graph_.root_vertices();
    plan_.line_vertices = edges;
    plan_.point_orbits = static_cast<std::uint32_t>(orbit_count);
    plan_.endpoint_sha256 = root_.sha256;
    plan_.orbit_sha256 = orbits_.sha256;
    plan_.config_sha256 = config_.config_sha256;
    plan_.ordered_pair_states = CheckedMultiply(edges, edges, "ordered pairs overflow");
    plan_.representative_row_states =
        CheckedMultiply(edges, orbit_count, "representative rows overflow");
    if (plan_.representative_row_states > config_.representative_row_state_cap) {
      throw std::runtime_error("representative-row state cap exceeded");
    }
    plan_.line_degree_classes =
        static_cast<std::uint32_t>(graph_.degree_values().size());
    representative_supports_.resize(orbit_count);
    deviation_sizes_.resize(orbit_count, 0U);
    radius_four_sizes_.resize(orbit_count, 0U);
    nested_by_orbit_.resize(orbit_count, 0U);
    SupportBuilder builder(graph_);
    for (std::uint64_t orbit = 0; orbit < orbit_count; ++orbit) {
      builder.Build(orbits_.representatives[orbit], representative_supports_[orbit]);
      const auto size = representative_supports_[orbit].size();
      deviation_sizes_[orbit] = size;
      radius_four_sizes_[orbit] =
          builder.BallSize(orbits_.representatives[orbit], 4U);
      plan_.representative_deviation_entries = CheckedAdd(
          plan_.representative_deviation_entries, size,
          "representative deviation count overflow");
      plan_.radius_four_target_evaluations = CheckedAdd(
          plan_.radius_four_target_evaluations, radius_four_sizes_[orbit],
          "radius-four target count overflow");
      plan_.max_deviation_support = std::max<std::uint32_t>(
          plan_.max_deviation_support, static_cast<std::uint32_t>(size));
      plan_.max_radius_four_ball = std::max<std::uint32_t>(
          plan_.max_radius_four_ball,
          static_cast<std::uint32_t>(radius_four_sizes_[orbit]));
      if (CheckedMultiply(plan_.representative_deviation_entries,
                          sizeof(Deviation), "support payload overflow") >
          config_.memory_cap_bytes) {
        throw std::runtime_error("representative support payload cap exceeded");
      }
    }
    std::vector<std::uint64_t> expanded_sizes(edges, 0U);
    for (std::uint64_t edge = 0; edge < edges; ++edge) {
      expanded_sizes[edge] = deviation_sizes_[orbits_.labels[edge]];
    }
    for (std::uint64_t orbit = 0; orbit < orbit_count; ++orbit) {
      std::uint64_t nested = 0;
      for (const auto& deviation : representative_supports_[orbit]) {
        nested = CheckedAdd(nested, expanded_sizes[deviation.target],
                            "nested update count overflow");
      }
      nested_by_orbit_[orbit] = nested;
      plan_.nested_deviation_updates = CheckedAdd(
          plan_.nested_deviation_updates, nested,
          "nested deviation count overflow");
      plan_.weighted_deviation_entries = CheckedAdd(
          plan_.weighted_deviation_entries,
          CheckedMultiply(deviation_sizes_[orbit], orbits_.weights[orbit],
                          "weighted deviation count overflow"),
          "weighted deviation count overflow");
      plan_.weighted_nested_deviation_updates = CheckedAdd(
          plan_.weighted_nested_deviation_updates,
          CheckedMultiply(nested, orbits_.weights[orbit],
                          "weighted nested count overflow"),
          "weighted nested count overflow");
      plan_.weighted_radius_four_targets = CheckedAdd(
          plan_.weighted_radius_four_targets,
          CheckedMultiply(radius_four_sizes_[orbit], orbits_.weights[orbit],
                          "weighted radius-four count overflow"),
          "weighted radius-four count overflow");
    }
    if (plan_.nested_deviation_updates > config_.nested_deviation_update_cap) {
      throw std::runtime_error("nested deviation update cap exceeded");
    }
    if (plan_.radius_four_target_evaluations > config_.radius_four_target_cap) {
      throw std::runtime_error("radius-four target cap exceeded");
    }

    const auto degree_span = static_cast<std::uint64_t>(graph_.max_line_degree()) + 1U;
    const auto lookup_cells = CheckedMultiply(
        3U, CheckedMultiply(degree_span,
                            CheckedMultiply(degree_span, degree_span,
                                            "color lookup shape overflow"),
                            "color lookup shape overflow"),
        "color lookup shape overflow");
    const auto palette_upper_bound = CheckedAdd(
        CheckedMultiply(graph_.degree_values().size(),
                        graph_.degree_values().size(),
                        "palette payload overflow"),
        CheckedMultiply(2U, plan_.representative_deviation_entries,
                        "palette payload overflow"),
        "palette payload overflow");
    if (palette_upper_bound > std::numeric_limits<std::uint32_t>::max()) {
      throw std::runtime_error("first-color palette identifiers exceed uint32");
    }
    plan_.input_payload_bytes = root_.endpoints.size() * sizeof(std::uint32_t) +
                                orbits_.labels.size() * sizeof(std::uint32_t) +
                                orbits_.representatives.size() * sizeof(std::uint32_t) +
                                orbits_.weights.size() * sizeof(std::uint64_t);
    // Complete numeric-payload inventory.  In particular this includes the
    // degree-class x point-orbit base table (27 * 1,061 * 4 = 114,588 bytes
    // for the pinned pair), deterministic schedule/output arrays, and every
    // worker's dense degree bins below.  Vector/container/allocator overhead
    // remains covered by the stricter live-RSS watchdog in the process runner.
    const auto base_table_bytes = CheckedMultiply(
        graph_.degree_values().size(),
        CheckedMultiply(orbit_count, sizeof(std::uint32_t),
                        "base-table payload overflow"),
        "base-table payload overflow");
    // At the C-ABI copy boundary, the caller buffers (id + four moments) and
    // returned MomentResult (id + four moments) are live.  Workers fill the
    // result's flat row buffer directly, so no third row copy exists.  Count
    // all ten uint32 lanes per representative.
    const auto representative_output_bytes = CheckedMultiply(
        orbit_count, 10U * sizeof(std::uint32_t),
        "representative output payload overflow");
    const auto schedule_output_bytes = CheckedAdd(
        CheckedMultiply(static_cast<std::uint64_t>(config_.workers) + 1U,
                        sizeof(std::uint64_t), "schedule payload overflow"),
        CheckedAdd(
            CheckedMultiply(config_.workers,
                            6U * sizeof(std::uint64_t),
                            "worker-result payload overflow"),
            CheckedAdd(8U * sizeof(std::uint32_t) +
                           3U * sizeof(std::uint64_t),
                       representative_output_bytes,
                       "representative output payload overflow"),
            "output payload overflow"),
        "schedule/output payload overflow");
    plan_.shared_working_payload_bytes =
        graph_.incidence_payload_bytes() +
        graph_.root_vertices() * sizeof(std::uint32_t) +
        edges * (sizeof(std::uint32_t) * 3U + sizeof(std::uint64_t)) +
        lookup_cells * sizeof(std::uint32_t) +
        palette_upper_bound * (sizeof(FirstColor) + 3U * sizeof(std::uint32_t)) +
        plan_.representative_deviation_entries * sizeof(Deviation) +
        orbit_count * (sizeof(std::uint64_t) * 3U + sizeof(std::uint32_t)) +
        base_table_bytes + schedule_output_bytes;
    plan_.per_worker_payload_bytes =
        edges * (sizeof(std::uint64_t) + sizeof(std::uint32_t)) +
        graph_.root_vertices() * sizeof(std::uint32_t) * 4U +
        static_cast<std::uint64_t>(plan_.max_deviation_support) *
            sizeof(Deviation) * 2U +
        graph_.degree_values().size() * sizeof(std::uint64_t) +
        4U * sizeof(std::uint64_t);
    plan_.estimated_peak_payload_bytes = CheckedAdd(
        plan_.input_payload_bytes,
        CheckedAdd(plan_.shared_working_payload_bytes,
                   CheckedMultiply(plan_.per_worker_payload_bytes, config_.workers,
                                   "worker payload overflow"),
                   "native payload overflow"),
        "native payload overflow");
    if (plan_.estimated_peak_payload_bytes > config_.memory_cap_bytes) {
      throw std::runtime_error("estimated native payload cap exceeded");
    }
  }

  [[nodiscard]] std::uint64_t ColorLookupIndex(const FirstColor& color) const {
    const auto span = static_cast<std::uint64_t>(graph_.max_line_degree()) + 1U;
    if (color[0] > 2U || color[1] >= span || color[2] >= span || color[3] >= span) {
      throw std::logic_error("first color lies outside direct lookup bounds");
    }
    return ((static_cast<std::uint64_t>(color[0]) * span + color[1]) * span +
            color[2]) *
               span +
           color[3];
  }

  void AddColor(const FirstColor& color) {
    const auto lookup = ColorLookupIndex(color);
    if (color_lookup_[lookup] != std::numeric_limits<std::uint32_t>::max()) {
      return;
    }
    const auto identifier = static_cast<std::uint32_t>(colors_.size());
    color_lookup_[lookup] = identifier;
    colors_.push_back(color);
  }

  [[nodiscard]] std::uint32_t ColorId(const FirstColor& color) const {
    const auto identifier = color_lookup_[ColorLookupIndex(color)];
    if (identifier == std::numeric_limits<std::uint32_t>::max()) {
      throw std::logic_error("runtime first color was absent from admitted palette");
    }
    return identifier;
  }

  void BuildPalette() {
    const auto span = static_cast<std::uint64_t>(graph_.max_line_degree()) + 1U;
    const auto cells = 3U * span * span * span;
    color_lookup_.assign(cells, std::numeric_limits<std::uint32_t>::max());
    for (const auto left_degree : graph_.degree_values()) {
      for (const auto right_degree : graph_.degree_values()) {
        AddColor({kNonedge, left_degree, right_degree, 0U});
      }
    }
    for (std::uint64_t orbit = 0; orbit < representative_supports_.size(); ++orbit) {
      const auto anchor = orbits_.representatives[orbit];
      const auto anchor_degree = graph_.line_degrees()[anchor];
      for (const auto& deviation : representative_supports_[orbit]) {
        const auto target_degree = graph_.line_degrees()[deviation.target];
        AddColor({deviation.atomic, anchor_degree, target_degree, deviation.common});
        AddColor({deviation.atomic, target_degree, anchor_degree, deviation.common});
      }
    }
    token_old_.resize(colors_.size());
    token_left_.resize(colors_.size());
    token_right_.resize(colors_.size());
    for (std::uint32_t identifier = 0; identifier < colors_.size(); ++identifier) {
      token_old_[identifier] = ColorToken(colors_[identifier], kModulus, 0U, 1U);
      token_left_[identifier] = ColorToken(colors_[identifier], kModulus, 0U, 2U);
      token_right_[identifier] = ColorToken(colors_[identifier], kModulus, 0U, 3U);
    }
  }

  void BuildBaseTable() {
    const auto classes = graph_.degree_values().size();
    const auto orbit_count = orbits_.representatives.size();
    base_table_.assign(classes * orbit_count, 0U);
    for (std::uint64_t left_bin = 0; left_bin < classes; ++left_bin) {
      const auto left_degree = graph_.degree_values()[left_bin];
      for (std::uint64_t orbit = 0; orbit < orbit_count; ++orbit) {
        const auto target = orbits_.representatives[orbit];
        const auto target_degree = graph_.line_degrees()[target];
        std::uint64_t total = 0;
        for (std::uint64_t middle_bin = 0; middle_bin < classes; ++middle_bin) {
          const auto middle_degree = graph_.degree_values()[middle_bin];
          const auto left_id = ColorId({kNonedge, middle_degree, target_degree, 0U});
          const auto right_id = ColorId({kNonedge, left_degree, middle_degree, 0U});
          total += graph_.degree_counts()[middle_bin] *
                   static_cast<std::uint64_t>(MultiplyM19(token_left_[left_id],
                                                          token_right_[right_id]));
        }
        auto residue = ReduceM19(total);
        for (const auto& deviation : representative_supports_[orbit]) {
          const auto middle_degree = graph_.line_degrees()[deviation.target];
          const auto actual_id =
              ColorId({deviation.atomic, middle_degree, target_degree, deviation.common});
          const auto baseline_id =
              ColorId({kNonedge, middle_degree, target_degree, 0U});
          const auto right_id = ColorId({kNonedge, left_degree, middle_degree, 0U});
          const auto left_delta =
              ReduceM19(static_cast<std::uint64_t>(token_left_[actual_id]) + kModulus -
                        token_left_[baseline_id]);
          residue = ReduceM19(static_cast<std::uint64_t>(residue) +
                              MultiplyM19(left_delta, token_right_[right_id]));
        }
        base_table_[left_bin * orbit_count + orbit] = residue;
      }
    }
  }

  [[nodiscard]] std::vector<std::uint64_t> WorkBoundaries(
      std::uint32_t workers) const {
    const auto orbit_count = orbits_.representatives.size();
    std::vector<std::uint64_t> prefix(orbit_count + 1U, 0U);
    for (std::uint64_t orbit = 0; orbit < orbit_count; ++orbit) {
      prefix[orbit + 1U] = CheckedAdd(
          prefix[orbit],
          CheckedAdd(nested_by_orbit_[orbit],
                     CheckedMultiply(graph_.line_vertices(), 5U,
                                     "worker schedule cost overflow"),
                     "worker schedule cost overflow"),
          "worker schedule prefix overflow");
    }
    std::vector<std::uint64_t> boundaries(workers + 1U, orbit_count);
    boundaries[0] = 0U;
    for (std::uint32_t worker = 1; worker < workers; ++worker) {
      const auto target =
          (prefix.back() / workers) * worker +
          ((prefix.back() % workers) * worker) / workers;
      boundaries[worker] = static_cast<std::uint64_t>(
          std::lower_bound(prefix.begin(), prefix.end(), target) - prefix.begin());
    }
    boundaries[workers] = orbit_count;
    return boundaries;
  }

  void EvaluateRange(std::uint64_t begin, std::uint64_t end,
                     std::array<std::uint64_t, 4>& moments,
                     std::vector<std::uint32_t>& representative_rows,
                     std::uint64_t& update_count,
                     std::uint64_t& evaluated_count) const {
    const auto edges = graph_.line_vertices();
    const auto orbit_count = orbits_.representatives.size();
    const auto classes = graph_.degree_values().size();
    SupportBuilder builder(graph_);
    std::vector<Deviation> representative_support;
    std::vector<Deviation> middle_support;
    std::vector<std::uint64_t> accumulator(edges, 0U);
    std::vector<std::uint64_t> dense(classes, 0U);
    moments.fill(0U);

    for (auto orbit = begin; orbit < end; ++orbit) {
      ++evaluated_count;
      const auto representative = orbits_.representatives[orbit];
      const auto representative_degree = graph_.line_degrees()[representative];
      const auto representative_bin = graph_.degree_bins()[representative];
      builder.Build(representative, representative_support);
      if (representative_support.size() != deviation_sizes_[orbit]) {
        throw std::logic_error("runtime representative support changed after preflight");
      }

      // Dense row initialization: old baseline token plus the precomputed
      // baseline-message value indexed by target point orbit.
      for (std::uint64_t target = 0; target < edges; ++target) {
        const auto target_degree = graph_.line_degrees()[target];
        const auto old_id =
            ColorId({kNonedge, representative_degree, target_degree, 0U});
        accumulator[target] = token_old_[old_id] +
                              base_table_[representative_bin * orbit_count +
                                          orbits_.labels[target]];
      }
      for (const auto& deviation : representative_support) {
        const auto target_degree = graph_.line_degrees()[deviation.target];
        const auto actual = ColorId({deviation.atomic, representative_degree,
                                     target_degree, deviation.common});
        const auto baseline =
            ColorId({kNonedge, representative_degree, target_degree, 0U});
        accumulator[deviation.target] +=
            static_cast<std::uint64_t>(token_old_[actual]) + kModulus -
            token_old_[baseline];
      }

      std::fill(dense.begin(), dense.end(), 0U);
      for (const auto& representative_deviation : representative_support) {
        const auto middle = representative_deviation.target;
        const auto middle_degree = graph_.line_degrees()[middle];
        const auto actual_right =
            ColorId({representative_deviation.atomic, representative_degree,
                     middle_degree, representative_deviation.common});
        const auto baseline_right =
            ColorId({kNonedge, representative_degree, middle_degree, 0U});
        const auto right_delta =
            ReduceM19(static_cast<std::uint64_t>(token_right_[actual_right]) + kModulus -
                      token_right_[baseline_right]);
        for (std::uint64_t target_bin = 0; target_bin < classes; ++target_bin) {
          const auto target_degree = graph_.degree_values()[target_bin];
          const auto baseline_left =
              ColorId({kNonedge, middle_degree, target_degree, 0U});
          dense[target_bin] +=
              MultiplyM19(token_left_[baseline_left], right_delta);
        }
        builder.Build(middle, middle_support);
        update_count += middle_support.size();
        for (const auto& target_deviation : middle_support) {
          const auto target_degree = graph_.line_degrees()[target_deviation.target];
          const auto actual_left =
              ColorId({target_deviation.atomic, middle_degree, target_degree,
                       target_deviation.common});
          const auto baseline_left =
              ColorId({kNonedge, middle_degree, target_degree, 0U});
          const auto left_delta =
              ReduceM19(static_cast<std::uint64_t>(token_left_[actual_left]) + kModulus -
                        token_left_[baseline_left]);
          accumulator[target_deviation.target] += MultiplyM19(left_delta, right_delta);
        }
      }

      std::array<std::uint64_t, 4> row_sums{};
      for (std::uint64_t target = 0; target < edges; ++target) {
        const auto value = ReduceM19(accumulator[target] + dense[graph_.degree_bins()[target]]);
        const auto square = MultiplyM19(value, value);
        const auto cube = MultiplyM19(square, value);
        const auto fourth = MultiplyM19(square, square);
        row_sums[0] += value;
        row_sums[1] += square;
        row_sums[2] += cube;
        row_sums[3] += fourth;
      }
      const auto weight = static_cast<std::uint32_t>(orbits_.weights[orbit] % kModulus);
      const auto row_offset = static_cast<std::size_t>(orbit) * 4U;
      for (std::uint32_t moment = 0; moment < 4U; ++moment) {
        const auto row_residue = ReduceM19(row_sums[moment]);
        representative_rows[row_offset + moment] = row_residue;
        moments[moment] = ReduceM19(
            moments[moment] +
            static_cast<std::uint64_t>(row_residue) * weight);
      }
    }
  }

  EndpointTableView root_;
  PointOrbitView orbits_;
  MomentConfigView config_;
  GraphIndex graph_;
  SparsePlan plan_{};
  std::vector<std::vector<Deviation>> representative_supports_;
  std::vector<std::uint64_t> deviation_sizes_;
  std::vector<std::uint64_t> radius_four_sizes_;
  std::vector<std::uint64_t> nested_by_orbit_;
  std::vector<std::uint32_t> color_lookup_;
  std::vector<FirstColor> colors_;
  std::vector<std::uint32_t> token_old_;
  std::vector<std::uint32_t> token_left_;
  std::vector<std::uint32_t> token_right_;
  std::vector<std::uint32_t> base_table_;
};

}  // namespace

std::uint32_t PublicColorToken(const FirstColor& color, std::uint32_t modulus,
                               std::uint32_t channel, std::uint32_t domain) {
  return ColorToken(color, modulus, channel, domain);
}

SparsePlan PreflightSparseSecondRound(EndpointTableView root,
                                      PointOrbitView point_orbits,
                                      MomentConfigView config) {
  return Engine(root, point_orbits, config).plan();
}

MomentResult EvaluateSparseSecondRoundMoments(EndpointTableView root,
                                              PointOrbitView point_orbits,
                                              MomentConfigView config,
                                              const SparsePlan& admitted_plan) {
  Engine engine(root, point_orbits, config);
  if (!PlansEqual(engine.plan(), admitted_plan)) {
    throw std::invalid_argument("admitted native preflight plan changed");
  }
  return engine.Evaluate();
}

Conclusion CompareMomentResults(const MomentResult& left,
                                const MomentResult& right) {
  if (left.line_vertices != right.line_vertices) {
    return Conclusion::kDistinguished;
  }
  ValidateMomentResult(left);
  ValidateMomentResult(right);
  if (left.moduli != right.moduli || left.moment_orders != right.moment_orders ||
      left.token_map_version != right.token_map_version ||
      left.config_sha256 != right.config_sha256 ||
      left.channels != right.channels ||
      left.moments_per_channel != right.moments_per_channel ||
      left.residues.size() != right.residues.size()) {
    throw std::invalid_argument("native moment result shapes differ");
  }
  return left.residues == right.residues
             ? Conclusion::kEqualPublicMomentsInconclusive
             : Conclusion::kDistinguished;
}

}  // namespace ilg_tower::pair_second_moment

namespace {
thread_local std::string g_last_error;

std::array<std::uint8_t, 32> CopyDigest(const std::uint8_t* source,
                                        const char* name) {
  if (source == nullptr) {
    throw std::invalid_argument(std::string(name) + " digest pointer is null");
  }
  std::array<std::uint8_t, 32> digest{};
  std::copy(source, source + digest.size(), digest.begin());
  return digest;
}

template <class Function>
int Protect(Function function) noexcept {
  try {
    g_last_error.clear();
    function();
    return 0;
  } catch (const std::exception& error) {
    g_last_error = error.what();
    return 1;
  } catch (...) {
    g_last_error = "unknown native exception";
    return 2;
  }
}

ilg_tower::pair_second_moment::MomentConfigView MakeConfig(
    std::uint32_t workers, std::uint64_t memory_cap,
    std::uint64_t row_state_cap, std::uint64_t nested_cap,
    std::uint64_t radius_four_cap, const std::uint8_t* config_sha256) {
  static constexpr std::array<std::uint32_t, 1> moduli{524287U};
  static constexpr std::array<std::uint32_t, 4> orders{1U, 2U, 3U, 4U};
  const auto digest = CopyDigest(config_sha256, "config");
  return {moduli, orders, workers, memory_cap, row_state_cap, nested_cap,
          radius_four_cap, 1U, digest};
}
}  // namespace

extern "C" {

std::uint32_t ilg_pair2_abi_version() { return 1U; }
std::uint32_t ilg_pair2_modulus() { return 524287U; }
const char* ilg_pair2_last_error() { return g_last_error.c_str(); }

std::uint32_t ilg_pair2_public_token(const std::uint32_t* color,
                                     std::uint32_t domain) {
  if (color == nullptr) {
    return 0U;
  }
  const ilg_tower::pair_second_moment::FirstColor value{
      color[0], color[1], color[2], color[3]};
  return ilg_tower::pair_second_moment::PublicColorToken(value, 524287U, 0U,
                                                         domain);
}

int ilg_pair2_preflight(
    std::uint32_t root_vertices, const std::uint32_t* endpoints,
    std::uint64_t line_vertices, const std::uint32_t* labels,
    const std::uint32_t* representatives, const std::uint64_t* weights,
    std::uint32_t orbit_count, std::uint32_t workers,
    std::uint64_t memory_cap, std::uint64_t row_state_cap,
    std::uint64_t nested_cap, std::uint64_t radius_four_cap,
    const std::uint8_t* endpoint_sha256, const std::uint8_t* orbit_sha256,
    const std::uint8_t* config_sha256,
    ilg_tower::pair_second_moment::SparsePlan* output) {
  return Protect([&]() {
    if (output == nullptr || (line_vertices != 0U && (endpoints == nullptr || labels == nullptr)) ||
        (orbit_count != 0U && (representatives == nullptr || weights == nullptr))) {
      throw std::invalid_argument("native preflight received a null required pointer");
    }
    if (line_vertices > std::numeric_limits<std::uint32_t>::max() ||
        line_vertices > std::numeric_limits<std::size_t>::max() / 2U) {
      throw std::invalid_argument("native line-vertex count exceeds exact uint32 indexing");
    }
    const auto line_count = static_cast<std::size_t>(line_vertices);
    const auto root = ilg_tower::pair_second_moment::EndpointTableView{
        root_vertices,
        std::span<const std::uint32_t>(endpoints, 2U * line_count),
        CopyDigest(endpoint_sha256, "endpoint")};
    const auto orbits = ilg_tower::pair_second_moment::PointOrbitView{
        std::span<const std::uint32_t>(labels, line_count),
        std::span<const std::uint32_t>(representatives, orbit_count),
        std::span<const std::uint64_t>(weights, orbit_count),
        CopyDigest(orbit_sha256, "orbit")};
    *output = ilg_tower::pair_second_moment::PreflightSparseSecondRound(
        root, orbits,
        MakeConfig(workers, memory_cap, row_state_cap, nested_cap,
                   radius_four_cap, config_sha256));
  });
}

int ilg_pair2_evaluate(
    std::uint32_t root_vertices, const std::uint32_t* endpoints,
    std::uint64_t line_vertices, const std::uint32_t* labels,
    const std::uint32_t* representatives, const std::uint64_t* weights,
    std::uint32_t orbit_count, std::uint32_t workers,
    std::uint64_t memory_cap, std::uint64_t row_state_cap,
    std::uint64_t nested_cap, std::uint64_t radius_four_cap,
    const std::uint8_t* endpoint_sha256, const std::uint8_t* orbit_sha256,
    const std::uint8_t* config_sha256,
    const ilg_tower::pair_second_moment::SparsePlan* admitted_plan,
    std::uint32_t* moments, std::uint32_t* representative_ids,
    std::uint32_t* representative_moments, std::uint64_t* metrics) {
  return Protect([&]() {
    if (admitted_plan == nullptr || moments == nullptr || metrics == nullptr ||
        (orbit_count != 0U &&
         (representative_ids == nullptr || representative_moments == nullptr)) ||
        (line_vertices != 0U && (endpoints == nullptr || labels == nullptr)) ||
        (orbit_count != 0U && (representatives == nullptr || weights == nullptr))) {
      throw std::invalid_argument("native evaluation received a null required pointer");
    }
    if (line_vertices > std::numeric_limits<std::uint32_t>::max() ||
        line_vertices > std::numeric_limits<std::size_t>::max() / 2U) {
      throw std::invalid_argument("native line-vertex count exceeds exact uint32 indexing");
    }
    const auto line_count = static_cast<std::size_t>(line_vertices);
    const auto root = ilg_tower::pair_second_moment::EndpointTableView{
        root_vertices,
        std::span<const std::uint32_t>(endpoints, 2U * line_count),
        CopyDigest(endpoint_sha256, "endpoint")};
    const auto orbits = ilg_tower::pair_second_moment::PointOrbitView{
        std::span<const std::uint32_t>(labels, line_count),
        std::span<const std::uint32_t>(representatives, orbit_count),
        std::span<const std::uint64_t>(weights, orbit_count),
        CopyDigest(orbit_sha256, "orbit")};
    ilg_tower::pair_second_moment::Engine engine(
        root, orbits,
        MakeConfig(workers, memory_cap, row_state_cap, nested_cap,
                   radius_four_cap, config_sha256));
    if (!ilg_tower::pair_second_moment::PlansEqual(engine.plan(),
                                                    *admitted_plan)) {
      throw std::invalid_argument("admitted native preflight plan changed");
    }
    const auto result = engine.Evaluate();
    std::copy(result.residues.begin(), result.residues.end(), moments);
    std::copy(result.representative_ids.begin(), result.representative_ids.end(),
              representative_ids);
    std::copy(result.representative_residues.begin(),
              result.representative_residues.end(), representative_moments);
    metrics[0] = engine.plan().nested_deviation_updates;
    metrics[1] = result.evaluated_representatives;
    metrics[2] = engine.palette_size();
  });
}

}  // extern "C"
