// Exact bounded native public-fingerprint screens for the second pair-refinement
// round on a line graph.  The mathematical identity and result scope are in
// docs/PAIR354_SECOND_ROUND_DESIGN.md.  This implementation specializes the
// one or all three fixed public channels and moments 1,2,3,4.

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

constexpr std::array<std::uint32_t, 3> kModuli{
    (1U << 19U) - 1U,
    (1U << 17U) - 1U,
    65521U,
};
constexpr std::uint32_t kMaxChannels = kModuli.size();
constexpr std::uint32_t kMoments = 4U;
constexpr std::uint32_t kMaxMomentColumns = kMaxChannels * kMoments;
constexpr std::uint32_t kJointSketchLanes = kMaxChannels;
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

template <std::uint32_t Bits>
std::uint32_t ReduceMersenne(std::uint64_t value) noexcept {
  constexpr auto modulus = (1U << Bits) - 1U;
  value = (value & modulus) + (value >> Bits);
  value = (value & modulus) + (value >> Bits);
  value = (value & modulus) + (value >> Bits);
  value = (value & modulus) + (value >> Bits);
  const auto folded = static_cast<std::uint32_t>(value);
  return folded >= modulus ? folded - modulus : folded;
}

std::uint32_t ReduceChannel(std::uint32_t channel,
                            std::uint64_t value) noexcept {
  switch (channel) {
    case 0U:
      return ReduceMersenne<19U>(value);
    case 1U:
      return ReduceMersenne<17U>(value);
    default:
      return static_cast<std::uint32_t>(value % kModuli[2]);
  }
}

std::uint32_t AddChannel(std::uint32_t channel, std::uint32_t left,
                         std::uint32_t right) noexcept {
  const auto sum = left + right;
  return sum >= kModuli[channel] ? sum - kModuli[channel] : sum;
}

std::uint32_t SubtractChannel(std::uint32_t channel, std::uint32_t left,
                              std::uint32_t right) noexcept {
  return left >= right ? left - right : left + kModuli[channel] - right;
}

std::uint32_t MultiplyChannel(std::uint32_t channel, std::uint32_t left,
                              std::uint32_t right) noexcept {
  return ReduceChannel(channel, static_cast<std::uint64_t>(left) * right);
}

constexpr std::uint64_t SplitMix64(std::uint64_t value) noexcept {
  value = (value + 0x9E3779B97F4A7C15ULL) & kMask64;
  value = ((value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL) & kMask64;
  value = ((value ^ (value >> 27U)) * 0x94D049BB133111EBULL) & kMask64;
  return value ^ (value >> 31U);
}

constexpr std::array<std::uint64_t, kMaxChannels> kThirdTokenSalts{
    SplitMix64(kSeeds[0] ^ SplitMix64(4U) ^ SplitMix64(kMaxChannels)),
    SplitMix64(kSeeds[1] ^ SplitMix64(4U) ^ SplitMix64(kMaxChannels)),
    SplitMix64(kSeeds[2] ^ SplitMix64(4U) ^ SplitMix64(kMaxChannels)),
};

std::uint64_t ThirdJointKey(
    const std::array<std::uint32_t, kMaxChannels>& fingerprint) {
  if (fingerprint[0] >= kModuli[0] ||
      fingerprint[1] >= kModuli[1] || fingerprint[2] >= kModuli[2]) {
    throw std::invalid_argument("invalid public joint fingerprint");
  }
  // Mixed radix is injective on the three residue ranges and fits below 2^52.
  return (static_cast<std::uint64_t>(fingerprint[0]) * kModuli[1] +
          fingerprint[1]) *
             kModuli[2] +
         fingerprint[2];
}

std::uint64_t ThirdFullTokenFromKey(std::uint64_t key,
                                    std::uint32_t channel) {
  if (channel >= kMaxChannels) {
    throw std::invalid_argument("invalid public joint-token channel");
  }
  return SplitMix64(kThirdTokenSalts[channel] ^ key);
}

std::uint32_t ThirdTokenFromFull(std::uint64_t token,
                                std::uint32_t channel) noexcept {
  return static_cast<std::uint32_t>(token % kModuli[channel]);
}

void AccumulateJointSketch(
    const std::array<std::uint64_t, kMaxChannels>& tokens,
    std::uint64_t multiplicity, bool subtract,
    std::uint64_t* sketch) noexcept {
  for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
    const auto term = tokens[channel] * multiplicity;
    sketch[channel] = subtract ? sketch[channel] - term
                               : sketch[channel] + term;
  }
}

template <std::size_t Width>
std::uint32_t ColorToken(const std::array<std::uint32_t, Width>& color,
                         std::uint32_t modulus, std::uint32_t channel,
                         std::uint32_t domain) {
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
              result.channels * result.moments_per_channel ||
      result.first_channel_histogram.size() != kModuli[0] ||
      result.evaluated_representatives != result.point_orbits ||
      result.token_map_version != 1U ||
      std::all_of(result.config_sha256.begin(), result.config_sha256.end(),
                  [](std::uint8_t value) { return value == 0U; })) {
    throw std::invalid_argument("native moment result is incomplete or malformed");
  }
  std::uint64_t histogram_total = 0U;
  for (const auto count : result.first_channel_histogram) {
    histogram_total =
        CheckedAdd(histogram_total, count, "native histogram count overflow");
  }
  if (result.line_vertices > std::numeric_limits<std::uint32_t>::max() ||
      histogram_total != result.line_vertices * result.line_vertices) {
    throw std::invalid_argument("native first-channel histogram is incomplete");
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
  const auto row_width = result.channels * result.moments_per_channel;
  for (std::uint32_t orbit = 0; orbit < result.point_orbits; ++orbit) {
    for (std::uint32_t channel = 0; channel < result.channels; ++channel) {
      for (std::uint32_t moment = 0; moment < result.moments_per_channel;
           ++moment) {
        const auto offset = static_cast<std::uint64_t>(orbit) * row_width +
                            channel * result.moments_per_channel + moment;
        if (result.representative_residues[offset] >=
            result.moduli[channel]) {
          throw std::invalid_argument(
              "native representative row moment is unreduced");
        }
      }
    }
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
      throw std::invalid_argument("native v2 edge identifiers require uint32");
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
        throw std::invalid_argument("native v2 line degrees require uint32");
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
    const auto append_relevant = [&](std::uint32_t vertex) {
      if (vertex_stamps_[vertex] != epoch_) {
        vertex_stamps_[vertex] = epoch_;
        relevant_vertices_.push_back(vertex);
      }
    };
    append_relevant(left);
    append_relevant(right);
    for (const auto edge : graph_.incident(left)) {
      const auto other = graph_.other(edge, left);
      left_stamps_[other] = epoch_;
      append_relevant(other);
    }
    for (const auto edge : graph_.incident(right)) {
      const auto other = graph_.other(edge, right);
      right_stamps_[other] = epoch_;
      append_relevant(other);
    }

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

  MomentResult Evaluate(std::uint32_t* third_orbit_blocks = nullptr,
                        std::uint64_t third_orbit_block_values = 0U,
                        std::span<const std::uint32_t> selected_targets = {},
                        std::uint32_t* selected_fingerprints = nullptr,
                        std::uint64_t selected_fingerprint_values = 0U) {
    const auto orbit_count = orbits_.representatives.size();
    const auto orbit_count_u32 = static_cast<std::uint32_t>(orbit_count);
    const auto channels = static_cast<std::uint32_t>(config_.moduli.size());
    const auto row_width = channels * kMoments;
    const auto expected_third_values = CheckedMultiply(
        CheckedMultiply(orbit_count, orbit_count,
                        "third-screen orbit-block shape overflow"),
        kMaxChannels * kMoments,
        "third-screen orbit-block shape overflow");
    if (third_orbit_blocks == nullptr && third_orbit_block_values != 0U) {
      throw std::invalid_argument(
          "third-screen orbit-block pointer and size disagree");
    }
    if (third_orbit_blocks != nullptr &&
        (channels != kMaxChannels ||
         third_orbit_block_values != expected_third_values)) {
      throw std::invalid_argument(
          "third-screen orbit blocks require all channels and the exact shape");
    }
    const auto expected_selected_values = CheckedMultiply(
        CheckedMultiply(orbit_count, selected_targets.size(),
                        "selected-fingerprint shape overflow"),
        kMaxChannels, "selected-fingerprint shape overflow");
    if ((selected_fingerprints == nullptr) != selected_targets.empty() ||
        (selected_fingerprints == nullptr) !=
            (selected_fingerprint_values == 0U)) {
      throw std::invalid_argument(
          "selected targets, output pointer, and size disagree");
    }
    if (selected_fingerprints != nullptr &&
        (channels != kMaxChannels ||
         selected_fingerprint_values != expected_selected_values)) {
      throw std::invalid_argument(
          "selected fingerprints require all channels and the exact shape");
    }
    for (std::size_t index = 0; index < selected_targets.size(); ++index) {
      if (selected_targets[index] >= graph_.line_vertices() ||
          (index != 0U &&
           selected_targets[index] <= selected_targets[index - 1U])) {
        throw std::invalid_argument(
            "selected targets must be strictly increasing carrier indices");
      }
    }
    // Reject malformed opt-in outputs before constructing the palette and
    // dense orbit-baseline table.  This matters for pair-sized calls where a
    // bad selected-target list should fail in O(selected targets), not after
    // the dominant setup work.
    BuildPalette();
    BuildBaseTable();
    const auto workers = std::min<std::uint32_t>(
        config_.workers, std::max<std::uint32_t>(1U, orbit_count_u32));
    const auto boundaries = WorkBoundaries(workers);
    std::vector<std::uint64_t> partials(
        static_cast<std::size_t>(workers) * row_width, 0U);
    std::vector<std::uint64_t> worker_histograms(
        static_cast<std::size_t>(workers) * kModuli[0], 0U);
    std::vector<std::uint32_t> representative_rows(orbit_count * row_width,
                                                   0U);
    std::vector<std::uint64_t> update_counts(workers, 0U);
    std::vector<std::uint64_t> evaluated_counts(workers, 0U);
    std::vector<std::uint64_t> replacement_counts(workers, 0U);
    std::vector<std::uint64_t> worker_joint_sketches(
        third_orbit_blocks == nullptr
            ? 0U
            : static_cast<std::size_t>(workers) * kJointSketchLanes,
        0U);
    std::vector<std::exception_ptr> failures(workers);
    std::vector<std::thread> pool;
    pool.reserve(workers > 0 ? workers - 1U : 0U);

    const auto run_worker = [&](std::uint32_t worker) {
      try {
        EvaluateRange(boundaries[worker], boundaries[worker + 1U],
                      partials.data() +
                          static_cast<std::size_t>(worker) * row_width,
                      worker_histograms.data() +
                          static_cast<std::size_t>(worker) * kModuli[0],
                      representative_rows, third_orbit_blocks,
                      third_orbit_blocks == nullptr
                          ? nullptr
                          : worker_joint_sketches.data() +
                                static_cast<std::size_t>(worker) *
                                    kJointSketchLanes,
                      selected_targets, selected_fingerprints,
                      update_counts[worker],
                      evaluated_counts[worker], replacement_counts[worker]);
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
    const auto observed_replacements =
        std::accumulate(replacement_counts.begin(), replacement_counts.end(),
                        std::uint64_t{0});
    if (observed_replacements > plan_.radius_four_target_evaluations) {
      throw std::logic_error("native touched-target count exceeds radius-four bound");
    }

    MomentResult result;
    result.line_vertices = graph_.line_vertices();
    result.moduli.assign(config_.moduli.begin(), config_.moduli.end());
    result.moment_orders.assign(config_.moment_orders.begin(),
                                 config_.moment_orders.end());
    result.token_map_version = config_.token_map_version;
    result.config_sha256 = config_.config_sha256;
    result.channels = channels;
    result.moments_per_channel = kMoments;
    result.point_orbits = orbit_count_u32;
    result.evaluated_representatives =
        static_cast<std::uint32_t>(observed_representatives);
    result.evaluated_target_replacements = observed_replacements;
    result.residues.resize(row_width, 0U);
    result.first_channel_histogram.assign(kModuli[0], 0U);
    result.representative_ids.assign(orbits_.representatives.begin(),
                                     orbits_.representatives.end());
    result.representative_residues = std::move(representative_rows);
    if (third_orbit_blocks != nullptr) {
      for (std::uint32_t lane = 0; lane < kJointSketchLanes; ++lane) {
        for (std::uint32_t worker = 0; worker < workers; ++worker) {
          result.joint_histogram_sketch[lane] +=
              worker_joint_sketches[static_cast<std::size_t>(worker) *
                                        kJointSketchLanes +
                                    lane];
        }
      }
    }
    for (std::uint32_t channel = 0; channel < channels; ++channel) {
      for (std::uint32_t moment = 0; moment < kMoments; ++moment) {
        const auto column = channel * kMoments + moment;
        std::uint64_t total = 0;
        for (std::uint32_t worker = 0; worker < workers; ++worker) {
          total += partials[static_cast<std::size_t>(worker) * row_width +
                            column];
        }
        result.residues[column] = ReduceChannel(channel, total);
      }
    }
    for (std::uint32_t fingerprint = 0; fingerprint < kModuli[0];
         ++fingerprint) {
      std::uint64_t total = 0U;
      for (std::uint32_t worker = 0; worker < workers; ++worker) {
        total = CheckedAdd(
            total,
            worker_histograms[static_cast<std::size_t>(worker) * kModuli[0] +
                              fingerprint],
            "native histogram reduction overflow");
      }
      result.first_channel_histogram[fingerprint] = total;
    }
    const auto histogram_total = std::accumulate(
        result.first_channel_histogram.begin(),
        result.first_channel_histogram.end(), std::uint64_t{0});
    if (histogram_total != plan_.ordered_pair_states) {
      throw std::logic_error("native histogram total differs from ordered-pair count");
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
    if ((config_.moduli.size() != 1U &&
         config_.moduli.size() != kMaxChannels) ||
        config_.moment_orders.size() != kMoments ||
        !std::equal(config_.moduli.begin(), config_.moduli.end(),
                    kModuli.begin())) {
      throw std::invalid_argument(
          "native v2 requires the first channel or all three fixed channels");
    }
    for (std::uint32_t index = 0; index < kMoments; ++index) {
      if (config_.moment_orders[index] != index + 1U) {
        throw std::invalid_argument("native v2 moment orders must be 1,2,3,4");
      }
    }
    if (config_.token_map_version != 1U ||
        std::all_of(config_.config_sha256.begin(), config_.config_sha256.end(),
                    [](std::uint8_t value) { return value == 0U; })) {
      throw std::invalid_argument("native token-map version or config binding is invalid");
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
    const auto channels = static_cast<std::uint64_t>(config_.moduli.size());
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
    // Each target receives at most one nested term per representative-support
    // middle, plus one old-color delta.  This admits exact raw uint64
    // accumulation with one modular reduction when the touched target is
    // finalized, eliminating billions of reductions on pair 354.
    for (const auto modulus : config_.moduli) {
      const auto maximum_delta = static_cast<std::uint64_t>(modulus) - 1U;
      const auto product = CheckedMultiply(
          maximum_delta, maximum_delta,
          "raw correction product exceeds uint64");
      (void)CheckedAdd(
          CheckedMultiply(plan_.max_deviation_support, product,
                          "raw correction accumulator exceeds uint64"),
          maximum_delta,
          "raw correction accumulator exceeds uint64");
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
    // channel x degree-class x point-orbit base table, deterministic
    // schedule/output arrays, sparse touched-target state, and every worker's
    // dense degree bins below. Vector/container/allocator overhead remains
    // covered by the stricter live-RSS watchdog in the process runner.
    const auto base_table_bytes = CheckedMultiply(
        channels,
        CheckedMultiply(
            graph_.degree_values().size(),
            CheckedMultiply(orbit_count, sizeof(std::uint32_t),
                            "base-table payload overflow"),
            "base-table payload overflow"),
        "base-table payload overflow");
    // At the C-ABI copy boundary, caller and result each retain one ID and
    // four residues per channel. Workers fill the result's flat row buffer
    // directly, so no third row copy exists.
    const auto representative_output_bytes = CheckedMultiply(
        orbit_count,
        CheckedMultiply(2U + 8U * channels, sizeof(std::uint32_t),
                        "representative output payload overflow"),
        "representative output payload overflow");
    const auto schedule_output_bytes_without_histogram = CheckedAdd(
        CheckedMultiply(static_cast<std::uint64_t>(config_.workers) + 1U,
                        sizeof(std::uint64_t), "schedule payload overflow"),
        CheckedAdd(
            CheckedMultiply(config_.workers,
                            (4U * channels + 3U) * sizeof(std::uint64_t),
                            "worker-result payload overflow"),
            CheckedAdd(8U * channels * sizeof(std::uint32_t) +
                           4U * sizeof(std::uint64_t),
                       representative_output_bytes,
                       "representative output payload overflow"),
            "output payload overflow"),
        "schedule/output payload overflow");
    const auto histogram_output_bytes = CheckedMultiply(
        2U * kModuli[0], sizeof(std::uint64_t),
        "histogram output payload overflow");
    const auto schedule_output_bytes = CheckedAdd(
        schedule_output_bytes_without_histogram, histogram_output_bytes,
        "schedule/output payload overflow");
    plan_.shared_working_payload_bytes =
        graph_.incidence_payload_bytes() +
        graph_.root_vertices() * sizeof(std::uint32_t) +
        edges * (sizeof(std::uint32_t) * 3U + sizeof(std::uint64_t)) +
        lookup_cells * sizeof(std::uint32_t) +
        palette_upper_bound *
            (sizeof(FirstColor) + channels * 3U * sizeof(std::uint32_t)) +
        plan_.representative_deviation_entries * sizeof(Deviation) +
        orbit_count * (sizeof(std::uint64_t) * 3U + sizeof(std::uint32_t)) +
        base_table_bytes + schedule_output_bytes;
    plan_.per_worker_payload_bytes =
        // One raw uint64 correction lane per channel, one correction stamp,
        // and the independent radius-two SupportBuilder edge stamp.
        edges * (channels * sizeof(std::uint64_t) +
                 2U * sizeof(std::uint32_t)) +
        static_cast<std::uint64_t>(plan_.max_radius_four_ball) *
            sizeof(std::uint32_t) +
        graph_.root_vertices() * sizeof(std::uint32_t) * 4U +
        static_cast<std::uint64_t>(plan_.max_deviation_support) *
            sizeof(Deviation) * 2U +
        graph_.degree_values().size() * channels *
            (sizeof(std::uint64_t) + 2U * sizeof(std::uint32_t)) +
        kMaxMomentColumns * sizeof(std::uint64_t) +
        kModuli[0] * sizeof(std::uint64_t);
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

  [[nodiscard]] std::uint32_t TokenAt(
      const std::vector<std::uint32_t>& tokens, std::uint32_t channel,
      std::uint32_t identifier) const noexcept {
    return tokens[static_cast<std::size_t>(channel) * colors_.size() +
                  identifier];
  }

  [[nodiscard]] std::size_t BaseIndex(std::uint32_t channel,
                                      std::uint64_t left_bin,
                                      std::uint64_t orbit) const noexcept {
    const auto classes = graph_.degree_values().size();
    const auto orbit_count = orbits_.representatives.size();
    return (static_cast<std::size_t>(channel) * classes + left_bin) *
               orbit_count +
           orbit;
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
    const auto channels = static_cast<std::uint32_t>(config_.moduli.size());
    token_old_.resize(colors_.size() * channels);
    token_left_.resize(colors_.size() * channels);
    token_right_.resize(colors_.size() * channels);
    for (std::uint32_t channel = 0; channel < channels; ++channel) {
      for (std::uint32_t identifier = 0; identifier < colors_.size();
           ++identifier) {
        const auto offset = static_cast<std::size_t>(channel) * colors_.size() +
                            identifier;
        token_old_[offset] =
            ColorToken(colors_[identifier], config_.moduli[channel], channel, 1U);
        token_left_[offset] =
            ColorToken(colors_[identifier], config_.moduli[channel], channel, 2U);
        token_right_[offset] =
            ColorToken(colors_[identifier], config_.moduli[channel], channel, 3U);
      }
    }
  }

  void BuildBaseTable() {
    const auto classes = graph_.degree_values().size();
    const auto orbit_count = orbits_.representatives.size();
    const auto channels = static_cast<std::uint32_t>(config_.moduli.size());
    base_table_.assign(channels * classes * orbit_count, 0U);
    for (std::uint64_t left_bin = 0; left_bin < classes; ++left_bin) {
      const auto left_degree = graph_.degree_values()[left_bin];
      for (std::uint64_t orbit = 0; orbit < orbit_count; ++orbit) {
        const auto target = orbits_.representatives[orbit];
        const auto target_degree = graph_.line_degrees()[target];
        for (std::uint32_t channel = 0; channel < channels; ++channel) {
          std::uint64_t total = 0;
          for (std::uint64_t middle_bin = 0; middle_bin < classes;
               ++middle_bin) {
            const auto middle_degree = graph_.degree_values()[middle_bin];
            const auto left_id =
                ColorId({kNonedge, middle_degree, target_degree, 0U});
            const auto right_id =
                ColorId({kNonedge, left_degree, middle_degree, 0U});
            total += graph_.degree_counts()[middle_bin] *
                     static_cast<std::uint64_t>(MultiplyChannel(
                         channel, TokenAt(token_left_, channel, left_id),
                         TokenAt(token_right_, channel, right_id)));
          }
          auto residue = ReduceChannel(channel, total);
          for (const auto& deviation : representative_supports_[orbit]) {
            const auto middle_degree = graph_.line_degrees()[deviation.target];
            const auto actual_id = ColorId(
                {deviation.atomic, middle_degree, target_degree, deviation.common});
            const auto baseline_id =
                ColorId({kNonedge, middle_degree, target_degree, 0U});
            const auto right_id =
                ColorId({kNonedge, left_degree, middle_degree, 0U});
            const auto left_delta = SubtractChannel(
                channel, TokenAt(token_left_, channel, actual_id),
                TokenAt(token_left_, channel, baseline_id));
            residue = AddChannel(
                channel, residue,
                MultiplyChannel(channel, left_delta,
                                TokenAt(token_right_, channel, right_id)));
          }
          base_table_[BaseIndex(channel, left_bin, orbit)] = residue;
        }
      }
    }
  }

  [[nodiscard]] std::vector<std::uint64_t> WorkBoundaries(
      std::uint32_t workers) const {
    const auto orbit_count = orbits_.representatives.size();
    const auto channels = config_.moduli.size();
    std::vector<std::uint64_t> prefix(orbit_count + 1U, 0U);
    for (std::uint64_t orbit = 0; orbit < orbit_count; ++orbit) {
      const auto nested_cost = CheckedMultiply(
          nested_by_orbit_[orbit], channels, "worker schedule cost overflow");
      const auto replacement_cost = CheckedMultiply(
          radius_four_sizes_[orbit], 5U * channels,
          "worker schedule cost overflow");
      const auto orbit_baseline_cost = CheckedMultiply(
          orbit_count, 5U * channels, "worker schedule cost overflow");
      const auto dense_cost = CheckedMultiply(
          deviation_sizes_[orbit], graph_.degree_values().size() * channels,
          "worker schedule cost overflow");
      prefix[orbit + 1U] = CheckedAdd(
          prefix[orbit],
          CheckedAdd(CheckedAdd(nested_cost, replacement_cost,
                                "worker schedule cost overflow"),
                     CheckedAdd(orbit_baseline_cost, dense_cost,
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
                     std::uint64_t* moments,
                     std::uint64_t* first_channel_histogram,
                     std::vector<std::uint32_t>& representative_rows,
                     std::uint32_t* third_orbit_blocks,
                     std::uint64_t* joint_histogram_sketch,
                     std::span<const std::uint32_t> selected_targets,
                     std::uint32_t* selected_fingerprints,
                     std::uint64_t& update_count,
                     std::uint64_t& evaluated_count,
                     std::uint64_t& replacement_count) const {
    const auto edges = graph_.line_vertices();
    const auto orbit_count = orbits_.representatives.size();
    const auto classes = graph_.degree_values().size();
    const auto channels = static_cast<std::uint32_t>(config_.moduli.size());
    const auto row_width = channels * kMoments;
    SupportBuilder builder(graph_);
    std::vector<Deviation> representative_support;
    std::vector<Deviation> middle_support;
    std::vector<std::uint64_t> corrections(edges * channels, 0U);
    std::vector<std::uint32_t> correction_stamps(edges, 0U);
    std::vector<std::uint32_t> touched;
    touched.reserve(plan_.max_radius_four_ball);
    std::vector<std::uint64_t> dense(classes * channels, 0U);
    std::vector<std::uint32_t> dense_residues(classes * channels, 0U);
    std::vector<std::uint32_t> old_baselines(classes * channels, 0U);
    // Only the opt-in contracted third-round path uses these row-local arrays.
    // Baseline powers are computed once per target orbit. Signed raw deltas
    // gather all physical replacements in an orbit and are reduced in one
    // sequential pass, avoiding random mmap writes and per-target reductions.
    std::vector<std::uint32_t> third_baseline_powers(
        third_orbit_blocks == nullptr
            ? 0U
            : orbit_count * kMaxChannels * kMoments,
        0U);
    std::vector<std::int64_t> third_power_deltas(
        third_orbit_blocks == nullptr
            ? 0U
            : orbit_count * kMaxChannels * kMoments,
        0);
    std::vector<std::uint64_t> third_baseline_full_tokens(
        third_orbit_blocks == nullptr ? 0U : orbit_count * kMaxChannels, 0U);
    std::uint32_t correction_epoch = 0U;
    std::fill(moments, moments + row_width, 0U);

    for (auto orbit = begin; orbit < end; ++orbit) {
      ++evaluated_count;
      ++correction_epoch;
      if (correction_epoch == 0U) {
        std::fill(correction_stamps.begin(), correction_stamps.end(), 0U);
        correction_epoch = 1U;
      }
      touched.clear();
      if (third_orbit_blocks != nullptr) {
        std::fill(third_power_deltas.begin(), third_power_deltas.end(), 0);
      }
      const auto representative = orbits_.representatives[orbit];
      const auto representative_degree = graph_.line_degrees()[representative];
      const auto representative_bin = graph_.degree_bins()[representative];
      builder.Build(representative, representative_support);
      if (representative_support.size() != deviation_sizes_[orbit]) {
        throw std::logic_error("runtime representative support changed after preflight");
      }

      const auto correction_row = [&](std::uint32_t target) {
        if (correction_stamps[target] != correction_epoch) {
          correction_stamps[target] = correction_epoch;
          touched.push_back(target);
          const auto offset = static_cast<std::size_t>(target) * channels;
          std::fill(corrections.data() + offset,
                    corrections.data() + offset + channels, 0U);
        }
        const auto offset = static_cast<std::size_t>(target) * channels;
        return corrections.data() + offset;
      };

      // The literal old color differs from its degree baseline only on D_e.
      for (const auto& deviation : representative_support) {
        const auto target_degree = graph_.line_degrees()[deviation.target];
        const auto actual = ColorId({deviation.atomic, representative_degree,
                                     target_degree, deviation.common});
        const auto baseline =
            ColorId({kNonedge, representative_degree, target_degree, 0U});
        auto* const correction = correction_row(deviation.target);
        for (std::uint32_t channel = 0; channel < channels; ++channel) {
          correction[channel] += SubtractChannel(
              channel, TokenAt(token_old_, channel, actual),
              TokenAt(token_old_, channel, baseline));
        }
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
        std::array<std::uint32_t, kMaxChannels> right_delta{};
        for (std::uint32_t channel = 0; channel < channels; ++channel) {
          right_delta[channel] = SubtractChannel(
              channel, TokenAt(token_right_, channel, actual_right),
              TokenAt(token_right_, channel, baseline_right));
        }
        for (std::uint64_t target_bin = 0; target_bin < classes; ++target_bin) {
          const auto target_degree = graph_.degree_values()[target_bin];
          const auto baseline_left =
              ColorId({kNonedge, middle_degree, target_degree, 0U});
          for (std::uint32_t channel = 0; channel < channels; ++channel) {
            dense[target_bin * channels + channel] +=
                static_cast<std::uint64_t>(
                    TokenAt(token_left_, channel, baseline_left)) *
                right_delta[channel];
          }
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
          auto* const correction = correction_row(target_deviation.target);
          for (std::uint32_t channel = 0; channel < channels; ++channel) {
            const auto left_delta = SubtractChannel(
                channel, TokenAt(token_left_, channel, actual_left),
                TokenAt(token_left_, channel, baseline_left));
            correction[channel] +=
                static_cast<std::uint64_t>(left_delta) * right_delta[channel];
          }
        }
      }

      if (touched.size() > radius_four_sizes_[orbit]) {
        throw std::logic_error("sparse correction escaped the radius-four ball");
      }
      replacement_count = CheckedAdd(replacement_count, touched.size(),
                                     "touched-target count overflow");

      for (std::uint64_t target_bin = 0; target_bin < classes; ++target_bin) {
        const auto target_degree = graph_.degree_values()[target_bin];
        const auto old_id =
            ColorId({kNonedge, representative_degree, target_degree, 0U});
        for (std::uint32_t channel = 0; channel < channels; ++channel) {
          const auto offset = target_bin * channels + channel;
          dense_residues[offset] = ReduceChannel(channel, dense[offset]);
          old_baselines[offset] = TokenAt(token_old_, channel, old_id);
        }
      }

      const auto baseline_value = [&](std::uint32_t target_bin,
                                      std::uint32_t target_orbit,
                                      std::uint32_t channel) {
        const auto degree_offset =
            static_cast<std::size_t>(target_bin) * channels + channel;
        return AddChannel(
            channel, old_baselines[degree_offset],
            AddChannel(channel,
                       base_table_[BaseIndex(channel, representative_bin,
                                             target_orbit)],
                       dense_residues[degree_offset]));
      };

      std::array<std::uint64_t, kMaxMomentColumns> row_sums{};
      const auto row_multiplicity = orbits_.weights[orbit];
      for (std::uint32_t target_orbit = 0; target_orbit < orbit_count;
           ++target_orbit) {
        const auto target = orbits_.representatives[target_orbit];
        const auto target_bin = graph_.degree_bins()[target];
        const auto multiplicity = orbits_.weights[target_orbit];
        std::uint32_t first_channel_baseline = 0U;
        std::array<std::uint32_t, kMaxChannels> baseline_values{};
        for (std::uint32_t channel = 0; channel < channels; ++channel) {
          const auto value = baseline_value(target_bin, target_orbit, channel);
          baseline_values[channel] = value;
          if (channel == 0U) {
            first_channel_baseline = value;
          }
          const auto square = MultiplyChannel(channel, value, value);
          const auto cube = MultiplyChannel(channel, square, value);
          const auto fourth = MultiplyChannel(channel, square, square);
          const auto column = channel * kMoments;
          row_sums[column] += multiplicity * value;
          row_sums[column + 1U] += multiplicity * square;
          row_sums[column + 2U] += multiplicity * cube;
          row_sums[column + 3U] += multiplicity * fourth;
        }
        if (third_orbit_blocks != nullptr) {
          const auto key = ThirdJointKey(baseline_values);
          std::array<std::uint64_t, kMaxChannels> full_tokens{};
          for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
            const auto full_token = ThirdFullTokenFromKey(key, channel);
            full_tokens[channel] = full_token;
            third_baseline_full_tokens[target_orbit * kMaxChannels + channel] =
                full_token;
            const auto token = ThirdTokenFromFull(full_token, channel);
            const auto square = MultiplyChannel(channel, token, token);
            const std::array<std::uint32_t, kMoments> powers{
                token,
                square,
                MultiplyChannel(channel, square, token),
                MultiplyChannel(channel, square, square),
            };
            for (std::uint32_t moment = 0; moment < kMoments; ++moment) {
              const auto lane = channel * kMoments + moment;
              third_baseline_powers[target_orbit * kMaxChannels * kMoments +
                                    lane] = powers[moment];
            }
          }
          AccumulateJointSketch(
              full_tokens,
              static_cast<std::uint64_t>(row_multiplicity) * multiplicity,
              false, joint_histogram_sketch);
        }
        first_channel_histogram[first_channel_baseline] = CheckedAdd(
            first_channel_histogram[first_channel_baseline],
            CheckedMultiply(row_multiplicity, multiplicity,
                            "native histogram row weight overflow"),
            "native histogram count overflow");
      }

      for (const auto target : touched) {
        const auto target_orbit = orbits_.labels[target];
        const auto target_bin = graph_.degree_bins()[target];
        const auto correction_offset =
            static_cast<std::size_t>(target) * channels;
        std::array<std::uint32_t, kMaxChannels> actual_values{};
        for (std::uint32_t channel = 0; channel < channels; ++channel) {
          const auto baseline = baseline_value(target_bin, target_orbit, channel);
          const auto actual = AddChannel(
              channel, baseline,
              ReduceChannel(channel, corrections[correction_offset + channel]));
          actual_values[channel] = actual;
          if (channel == 0U) {
            if (first_channel_histogram[baseline] < row_multiplicity) {
              throw std::logic_error(
                  "native histogram baseline replacement underflow");
            }
            first_channel_histogram[baseline] -= row_multiplicity;
            first_channel_histogram[actual] = CheckedAdd(
                first_channel_histogram[actual], row_multiplicity,
                "native histogram replacement overflow");
          }
          const auto baseline_square =
              MultiplyChannel(channel, baseline, baseline);
          const auto actual_square = MultiplyChannel(channel, actual, actual);
          const std::array<std::uint32_t, kMoments> baseline_powers{
              baseline,
              baseline_square,
              MultiplyChannel(channel, baseline_square, baseline),
              MultiplyChannel(channel, baseline_square, baseline_square),
          };
          const std::array<std::uint32_t, kMoments> actual_powers{
              actual,
              actual_square,
              MultiplyChannel(channel, actual_square, actual),
              MultiplyChannel(channel, actual_square, actual_square),
          };
          const auto column = channel * kMoments;
          for (std::uint32_t moment = 0; moment < kMoments; ++moment) {
            row_sums[column + moment] +=
                static_cast<std::uint64_t>(actual_powers[moment]) +
                config_.moduli[channel] - baseline_powers[moment];
          }
        }
        if (third_orbit_blocks != nullptr) {
          const auto key = ThirdJointKey(actual_values);
          std::array<std::uint64_t, kMaxChannels> baseline_full_tokens{};
          std::array<std::uint64_t, kMaxChannels> actual_full_tokens{};
          for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
            baseline_full_tokens[channel] =
                third_baseline_full_tokens[target_orbit * kMaxChannels + channel];
            actual_full_tokens[channel] = ThirdFullTokenFromKey(key, channel);
          }
          AccumulateJointSketch(baseline_full_tokens, row_multiplicity, true,
                                joint_histogram_sketch);
          AccumulateJointSketch(actual_full_tokens, row_multiplicity, false,
                                joint_histogram_sketch);
          const auto power_offset =
              static_cast<std::size_t>(target_orbit) * kMaxChannels * kMoments;
          for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
            const auto actual_token =
                ThirdTokenFromFull(actual_full_tokens[channel], channel);
            const auto actual_square =
                MultiplyChannel(channel, actual_token, actual_token);
            const std::array<std::uint32_t, kMoments> actual_powers{
                actual_token,
                actual_square,
                MultiplyChannel(channel, actual_square, actual_token),
                MultiplyChannel(channel, actual_square, actual_square),
            };
            for (std::uint32_t moment = 0; moment < kMoments; ++moment) {
              const auto lane = channel * kMoments + moment;
              third_power_deltas[power_offset + lane] +=
                  static_cast<std::int64_t>(actual_powers[moment]) -
                  third_baseline_powers[power_offset + lane];
            }
          }
        }
      }

      if (selected_fingerprints != nullptr) {
        const auto selected_row_offset =
            static_cast<std::size_t>(orbit) * selected_targets.size() *
            kMaxChannels;
        for (std::size_t selected = 0; selected < selected_targets.size();
             ++selected) {
          const auto target = selected_targets[selected];
          const auto target_orbit = orbits_.labels[target];
          const auto target_bin = graph_.degree_bins()[target];
          const auto correction_offset =
              static_cast<std::size_t>(target) * channels;
          for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
            auto value = baseline_value(target_bin, target_orbit, channel);
            if (correction_stamps[target] == correction_epoch) {
              value = AddChannel(
                  channel, value,
                  ReduceChannel(channel,
                                corrections[correction_offset + channel]));
            }
            selected_fingerprints[selected_row_offset +
                                  selected * kMaxChannels + channel] = value;
          }
        }
      }

      if (third_orbit_blocks != nullptr) {
        const auto row_offset = static_cast<std::size_t>(orbit) * orbit_count *
                                kMaxChannels * kMoments;
        for (std::uint32_t target_orbit = 0; target_orbit < orbit_count;
             ++target_orbit) {
          const auto target_offset =
              static_cast<std::size_t>(target_orbit) * kMaxChannels * kMoments;
          const auto multiplicity = orbits_.weights[target_orbit];
          for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
            const auto modulus = static_cast<std::int64_t>(kModuli[channel]);
            const auto reduced_multiplicity = static_cast<std::uint32_t>(
                multiplicity % kModuli[channel]);
            for (std::uint32_t moment = 0; moment < kMoments; ++moment) {
              const auto lane = channel * kMoments + moment;
              auto delta = third_power_deltas[target_offset + lane] % modulus;
              if (delta < 0) {
                delta += modulus;
              }
              const auto baseline = MultiplyChannel(
                  channel, reduced_multiplicity,
                  third_baseline_powers[target_offset + lane]);
              third_orbit_blocks[row_offset + target_offset + lane] = AddChannel(
                  channel,
                  baseline,
                  static_cast<std::uint32_t>(delta));
            }
          }
        }
      }

      const auto row_offset = static_cast<std::size_t>(orbit) * row_width;
      for (std::uint32_t channel = 0; channel < channels; ++channel) {
        const auto weight = static_cast<std::uint32_t>(
            orbits_.weights[orbit] % config_.moduli[channel]);
        for (std::uint32_t moment = 0; moment < kMoments; ++moment) {
          const auto column = channel * kMoments + moment;
          const auto row_residue = ReduceChannel(channel, row_sums[column]);
          representative_rows[row_offset + column] = row_residue;
          moments[column] = ReduceChannel(
              channel, moments[column] +
                           static_cast<std::uint64_t>(row_residue) * weight);
        }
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
  return left.residues == right.residues &&
                 left.first_channel_histogram ==
                     right.first_channel_histogram
             ? Conclusion::kEqualPublicScreensInconclusive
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
    std::uint32_t workers, std::uint32_t channel_count,
    std::uint64_t memory_cap,
    std::uint64_t row_state_cap, std::uint64_t nested_cap,
    std::uint64_t radius_four_cap, const std::uint8_t* config_sha256) {
  static constexpr std::array<std::uint32_t, 3> moduli{
      524287U, 131071U, 65521U};
  static constexpr std::array<std::uint32_t, 4> orders{1U, 2U, 3U, 4U};
  if (channel_count != 1U &&
      channel_count != static_cast<std::uint32_t>(moduli.size())) {
    throw std::invalid_argument("native channel count must be one or three");
  }
  const auto digest = CopyDigest(config_sha256, "config");
  return {std::span<const std::uint32_t>(moduli.data(), channel_count),
          orders, workers, memory_cap, row_state_cap, nested_cap,
          radius_four_cap, 1U, digest};
}

std::uint64_t ThirdBlockValueCount(std::uint32_t orbit_count) {
  constexpr std::uint64_t lanes = 3U * 4U;
  const auto count = static_cast<std::uint64_t>(orbit_count);
  if (count != 0U && count > std::numeric_limits<std::uint64_t>::max() / count) {
    throw std::overflow_error("third-screen orbit-block shape overflow");
  }
  const auto cells = count * count;
  if (cells > std::numeric_limits<std::uint64_t>::max() / lanes) {
    throw std::overflow_error("third-screen orbit-block shape overflow");
  }
  return cells * lanes;
}

std::uint64_t SelectedFingerprintValueCount(std::uint32_t orbit_count,
                                            std::uint32_t selected_count) {
  constexpr std::uint64_t channels = 3U;
  const auto rows = static_cast<std::uint64_t>(orbit_count);
  const auto targets = static_cast<std::uint64_t>(selected_count);
  if (targets != 0U &&
      rows > std::numeric_limits<std::uint64_t>::max() / targets) {
    throw std::overflow_error("selected-fingerprint shape overflow");
  }
  const auto cells = rows * targets;
  if (cells > std::numeric_limits<std::uint64_t>::max() / channels) {
    throw std::overflow_error("selected-fingerprint shape overflow");
  }
  return cells * channels;
}
}  // namespace

extern "C" {

std::uint32_t ilg_pair2_abi_version() { return 2U; }
std::uint32_t ilg_pair2_modulus() { return 524287U; }
const char* ilg_pair2_last_error() { return g_last_error.c_str(); }

std::uint32_t ilg_pair2_public_token(const std::uint32_t* color,
                                     std::uint32_t channel,
                                     std::uint32_t domain) {
  static constexpr std::array<std::uint32_t, 3> moduli{
      524287U, 131071U, 65521U};
  if (color == nullptr || channel >= moduli.size()) {
    return 0U;
  }
  const ilg_tower::pair_second_moment::FirstColor value{
      color[0], color[1], color[2], color[3]};
  return ilg_tower::pair_second_moment::PublicColorToken(
      value, moduli[channel], channel, domain);
}

std::uint32_t ilg_pair2_public_joint_token(const std::uint32_t* fingerprint,
                                           std::uint32_t channel,
                                           std::uint32_t domain) {
  static constexpr std::array<std::uint32_t, 3> moduli{
      524287U, 131071U, 65521U};
  if (fingerprint == nullptr || channel >= moduli.size()) {
    return 0U;
  }
  const std::array<std::uint32_t, 3> value{
      fingerprint[0], fingerprint[1], fingerprint[2]};
  if (domain != 4U) {
    return 0U;
  }
  try {
    return ilg_tower::pair_second_moment::ThirdTokenFromFull(
        ilg_tower::pair_second_moment::ThirdFullTokenFromKey(
            ilg_tower::pair_second_moment::ThirdJointKey(value), channel),
        channel);
  } catch (...) {
    return 0U;
  }
}

int ilg_pair2_preflight(
    std::uint32_t root_vertices, const std::uint32_t* endpoints,
    std::uint64_t line_vertices, const std::uint32_t* labels,
    const std::uint32_t* representatives, const std::uint64_t* weights,
    std::uint32_t orbit_count, std::uint32_t workers,
    std::uint32_t channel_count,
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
        MakeConfig(workers, channel_count, memory_cap, row_state_cap, nested_cap,
                   radius_four_cap, config_sha256));
  });
}

int ilg_pair2_evaluate(
    std::uint32_t root_vertices, const std::uint32_t* endpoints,
    std::uint64_t line_vertices, const std::uint32_t* labels,
    const std::uint32_t* representatives, const std::uint64_t* weights,
    std::uint32_t orbit_count, std::uint32_t workers,
    std::uint32_t channel_count,
    std::uint64_t memory_cap, std::uint64_t row_state_cap,
    std::uint64_t nested_cap, std::uint64_t radius_four_cap,
    const std::uint8_t* endpoint_sha256, const std::uint8_t* orbit_sha256,
    const std::uint8_t* config_sha256,
    const ilg_tower::pair_second_moment::SparsePlan* admitted_plan,
    std::uint32_t* moments, std::uint64_t* first_channel_histogram,
    std::uint32_t* representative_ids,
    std::uint32_t* representative_moments, std::uint64_t* metrics) {
  return Protect([&]() {
    if (admitted_plan == nullptr || moments == nullptr ||
        first_channel_histogram == nullptr || metrics == nullptr ||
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
        MakeConfig(workers, channel_count, memory_cap, row_state_cap, nested_cap,
                   radius_four_cap, config_sha256));
    if (!ilg_tower::pair_second_moment::PlansEqual(engine.plan(),
                                                    *admitted_plan)) {
      throw std::invalid_argument("admitted native preflight plan changed");
    }
    const auto result = engine.Evaluate();
    std::copy(result.residues.begin(), result.residues.end(), moments);
    std::copy(result.first_channel_histogram.begin(),
              result.first_channel_histogram.end(), first_channel_histogram);
    std::copy(result.representative_ids.begin(), result.representative_ids.end(),
              representative_ids);
    std::copy(result.representative_residues.begin(),
              result.representative_residues.end(), representative_moments);
    metrics[0] = engine.plan().nested_deviation_updates;
    metrics[1] = result.evaluated_representatives;
    metrics[2] = engine.palette_size();
    metrics[3] = result.evaluated_target_replacements;
  });
}

int ilg_pair2_evaluate_third_blocks(
    std::uint32_t root_vertices, const std::uint32_t* endpoints,
    std::uint64_t line_vertices, const std::uint32_t* labels,
    const std::uint32_t* representatives, const std::uint64_t* weights,
    std::uint32_t orbit_count, std::uint32_t workers,
    std::uint32_t channel_count,
    std::uint64_t memory_cap, std::uint64_t row_state_cap,
    std::uint64_t nested_cap, std::uint64_t radius_four_cap,
    const std::uint8_t* endpoint_sha256, const std::uint8_t* orbit_sha256,
    const std::uint8_t* config_sha256,
    const ilg_tower::pair_second_moment::SparsePlan* admitted_plan,
    std::uint32_t* moments, std::uint64_t* first_channel_histogram,
    std::uint32_t* representative_ids,
    std::uint32_t* representative_moments, std::uint64_t* metrics,
    std::uint32_t* third_orbit_blocks,
    std::uint64_t third_orbit_block_values,
    std::uint64_t* joint_histogram_sketch,
    std::uint32_t joint_histogram_sketch_values) {
  return Protect([&]() {
    if (channel_count != 3U) {
      throw std::invalid_argument(
          "third-screen evaluation requires all three public channels");
    }
    // Validate before the scratch-overflow division below. Engine construction
    // repeats the same check, but it occurs after this C-ABI-specific gate.
    if (workers == 0U || workers > 64U) {
      throw std::invalid_argument("workers must lie in [1,64]");
    }
    const auto expected_values = ThirdBlockValueCount(orbit_count);
    if (admitted_plan == nullptr || moments == nullptr ||
        first_channel_histogram == nullptr || metrics == nullptr ||
        (expected_values != 0U && third_orbit_blocks == nullptr) ||
        joint_histogram_sketch == nullptr ||
        (orbit_count != 0U &&
         (representative_ids == nullptr || representative_moments == nullptr)) ||
        (line_vertices != 0U && (endpoints == nullptr || labels == nullptr)) ||
        (orbit_count != 0U && (representatives == nullptr || weights == nullptr))) {
      throw std::invalid_argument(
          "native third-screen evaluation received a null required pointer");
    }
    if (line_vertices > std::numeric_limits<std::uint32_t>::max() ||
        line_vertices > std::numeric_limits<std::size_t>::max() / 2U) {
      throw std::invalid_argument(
          "native line-vertex count exceeds exact uint32 indexing");
    }
    if (third_orbit_block_values != expected_values) {
      throw std::invalid_argument(
          "third-screen orbit-block value count changed");
    }
    if (joint_histogram_sketch_values != 3U) {
      throw std::invalid_argument("joint histogram sketch shape changed");
    }
    if (expected_values >
        std::numeric_limits<std::uint64_t>::max() / sizeof(std::uint32_t)) {
      throw std::overflow_error("third-screen orbit-block payload overflow");
    }
    const auto block_bytes = expected_values * sizeof(std::uint32_t);
    constexpr auto third_power_lane_bytes =
        sizeof(std::uint32_t) + sizeof(std::int64_t);
    constexpr auto third_row_bytes_per_orbit =
        3U * 4U * third_power_lane_bytes + 3U * sizeof(std::uint64_t);
    constexpr auto third_worker_sketch_bytes =
        3U * sizeof(std::uint64_t);
    const auto orbit_count_u64 = static_cast<std::uint64_t>(orbit_count);
    if (orbit_count_u64 >
            (std::numeric_limits<std::uint64_t>::max() -
             third_worker_sketch_bytes) /
                third_row_bytes_per_orbit ||
        orbit_count_u64 * third_row_bytes_per_orbit +
                third_worker_sketch_bytes >
            std::numeric_limits<std::uint64_t>::max() / workers) {
      throw std::overflow_error("third-screen worker scratch overflow");
    }
    const auto third_scratch_bytes =
        (orbit_count_u64 * third_row_bytes_per_orbit +
         third_worker_sketch_bytes) *
        workers;
    constexpr auto third_result_and_caller_sketch_bytes =
        2U * 3U * sizeof(std::uint64_t);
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
        MakeConfig(workers, channel_count, memory_cap, row_state_cap, nested_cap,
                   radius_four_cap, config_sha256));
    if (!ilg_tower::pair_second_moment::PlansEqual(engine.plan(),
                                                    *admitted_plan)) {
      throw std::invalid_argument("admitted native preflight plan changed");
    }
    if (block_bytes > memory_cap ||
        third_result_and_caller_sketch_bytes > memory_cap - block_bytes ||
        third_scratch_bytes >
            memory_cap - block_bytes - third_result_and_caller_sketch_bytes ||
        engine.plan().estimated_peak_payload_bytes >
            memory_cap - block_bytes - third_result_and_caller_sketch_bytes -
                third_scratch_bytes) {
      throw std::runtime_error(
          "third-screen evidence crosses the numeric memory cap");
    }
    const auto result =
        engine.Evaluate(third_orbit_blocks, third_orbit_block_values);
    std::copy(result.residues.begin(), result.residues.end(), moments);
    std::copy(result.first_channel_histogram.begin(),
              result.first_channel_histogram.end(), first_channel_histogram);
    std::copy(result.representative_ids.begin(), result.representative_ids.end(),
              representative_ids);
    std::copy(result.representative_residues.begin(),
              result.representative_residues.end(), representative_moments);
    std::copy(result.joint_histogram_sketch.begin(),
              result.joint_histogram_sketch.end(), joint_histogram_sketch);
    metrics[0] = engine.plan().nested_deviation_updates;
    metrics[1] = result.evaluated_representatives;
    metrics[2] = engine.palette_size();
    metrics[3] = result.evaluated_target_replacements;
  });
}

int ilg_pair2_evaluate_selected_fingerprints(
    std::uint32_t root_vertices, const std::uint32_t* endpoints,
    std::uint64_t line_vertices, const std::uint32_t* labels,
    const std::uint32_t* representatives, const std::uint64_t* weights,
    std::uint32_t orbit_count, std::uint32_t workers,
    std::uint32_t channel_count,
    std::uint64_t memory_cap, std::uint64_t row_state_cap,
    std::uint64_t nested_cap, std::uint64_t radius_four_cap,
    const std::uint8_t* endpoint_sha256, const std::uint8_t* orbit_sha256,
    const std::uint8_t* config_sha256,
    const ilg_tower::pair_second_moment::SparsePlan* admitted_plan,
    std::uint32_t* moments, std::uint64_t* first_channel_histogram,
    std::uint32_t* representative_ids,
    std::uint32_t* representative_moments, std::uint64_t* metrics,
    const std::uint32_t* selected_targets, std::uint32_t selected_target_count,
    std::uint32_t* selected_fingerprints,
    std::uint64_t selected_fingerprint_values) {
  return Protect([&]() {
    if (channel_count != 3U) {
      throw std::invalid_argument(
          "selected-fingerprint evaluation requires all three public channels");
    }
    if (selected_target_count == 0U) {
      throw std::invalid_argument(
          "selected-fingerprint evaluation requires at least one target");
    }
    const auto expected_values =
        SelectedFingerprintValueCount(orbit_count, selected_target_count);
    if (admitted_plan == nullptr || moments == nullptr ||
        first_channel_histogram == nullptr || metrics == nullptr ||
        selected_targets == nullptr || selected_fingerprints == nullptr ||
        (orbit_count != 0U &&
         (representative_ids == nullptr || representative_moments == nullptr)) ||
        (line_vertices != 0U && (endpoints == nullptr || labels == nullptr)) ||
        (orbit_count != 0U &&
         (representatives == nullptr || weights == nullptr))) {
      throw std::invalid_argument(
          "native selected-fingerprint evaluation received a null required pointer");
    }
    if (line_vertices > std::numeric_limits<std::uint32_t>::max() ||
        line_vertices > std::numeric_limits<std::size_t>::max() / 2U) {
      throw std::invalid_argument(
          "native line-vertex count exceeds exact uint32 indexing");
    }
    if (selected_fingerprint_values != expected_values) {
      throw std::invalid_argument(
          "selected-fingerprint output value count changed");
    }
    if (expected_values >
        std::numeric_limits<std::uint64_t>::max() / sizeof(std::uint32_t)) {
      throw std::overflow_error("selected-fingerprint payload overflow");
    }
    const auto selected_bytes = expected_values * sizeof(std::uint32_t);
    const auto target_bytes =
        static_cast<std::uint64_t>(selected_target_count) * sizeof(std::uint32_t);
    if (selected_bytes >
        std::numeric_limits<std::uint64_t>::max() - target_bytes) {
      throw std::overflow_error("selected-fingerprint evidence overflow");
    }
    const auto evidence_bytes = selected_bytes + target_bytes;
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
        MakeConfig(workers, channel_count, memory_cap, row_state_cap, nested_cap,
                   radius_four_cap, config_sha256));
    if (!ilg_tower::pair_second_moment::PlansEqual(engine.plan(),
                                                    *admitted_plan)) {
      throw std::invalid_argument("admitted native preflight plan changed");
    }
    if (evidence_bytes > memory_cap ||
        engine.plan().estimated_peak_payload_bytes >
            memory_cap - evidence_bytes) {
      throw std::runtime_error(
          "selected-fingerprint evidence crosses the numeric memory cap");
    }
    const auto result = engine.Evaluate(
        nullptr, 0U,
        std::span<const std::uint32_t>(selected_targets,
                                      selected_target_count),
        selected_fingerprints, selected_fingerprint_values);
    std::copy(result.residues.begin(), result.residues.end(), moments);
    std::copy(result.first_channel_histogram.begin(),
              result.first_channel_histogram.end(), first_channel_histogram);
    std::copy(result.representative_ids.begin(), result.representative_ids.end(),
              representative_ids);
    std::copy(result.representative_residues.begin(),
              result.representative_residues.end(), representative_moments);
    metrics[0] = engine.plan().nested_deviation_updates;
    metrics[1] = result.evaluated_representatives;
    metrics[2] = engine.palette_size();
    metrics[3] = result.evaluated_target_replacements;
  });
}

}  // extern "C"
