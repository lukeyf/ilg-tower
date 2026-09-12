// Collision-free literal second-round comparison for routed exact-delta states.
//
// This isolated translation unit reuses the audited endpoint index, support
// builder, and public token map from the production second-moment kernel.  It
// does not change that kernel or its C ABI.  Supplied public joint fingerprints
// are routing data only: every value is recomputed from the literal signature
// and rejected on disagreement.  Inside each fingerprint fibre, weighted keys
// are sorted and compared by their complete canonical bytes.

#include "line_pair_second_moment_native.cpp"

#include <atomic>
#include <compare>
#include <tuple>

namespace ilg_tower::pair_second_moment::exact_literal {

constexpr std::uint32_t kLiteralKeyMagic = 0x324B324CU;  // ``L2K2``.
constexpr std::uint64_t kMaximumLineVertices = 500'000U;
constexpr std::uint32_t kMaximumRootVertices = 1'000'000U;
constexpr std::uint32_t kMaximumPointOrbits = 10'000U;
constexpr std::uint64_t kMaximumReferences = 1'000'000U;
constexpr std::uint64_t kMaximumCachedDeviations = 30'000'000U;
constexpr std::uint64_t kMaximumEmitReferences = 100'000U;
constexpr std::uint64_t kPerKeyAllocationCharge = 128U;
constexpr std::uint64_t kMetricCount = 32U;
constexpr std::uint64_t kCodecVersion = 2U;

struct BaselineRecord {
  FirstColor first{};
  std::uint64_t multiplicity{};
  std::array<std::uint32_t, kMaxChannels> first_tokens{};
};

struct MessageKey {
  FirstColor first{};
  FirstColor second{};

  [[nodiscard]] bool operator<(const MessageKey& other) const noexcept {
    return std::tie(first, second) < std::tie(other.first, other.second);
  }
  [[nodiscard]] bool operator==(const MessageKey& other) const noexcept = default;
};

struct CorrectionEvent {
  MessageKey message{};
  std::int64_t multiplicity{};
};

struct CorrectionRecord {
  MessageKey message{};
  std::int64_t multiplicity{};
};

struct RepresentativeDeviation {
  std::uint32_t target{};
  std::uint32_t common{};
  std::uint8_t atomic{};
  std::array<std::uint32_t, kMaxChannels> actual_tokens{};
  std::array<std::uint32_t, kMaxChannels> baseline_tokens{};
};

struct RepresentativeData {
  std::uint32_t representative{};
  std::uint32_t degree{};
  std::vector<RepresentativeDeviation> deviations;
};

struct GenerationMetrics {
  std::uint64_t key_bytes{};
  std::uint64_t baseline_records{};
  std::uint64_t correction_records{};
  std::uint64_t raw_correction_events{};
  std::uint64_t maximum_key_bytes{};

  void Add(const GenerationMetrics& other) {
    key_bytes = CheckedAdd(key_bytes, other.key_bytes,
                           "literal key-byte count overflow");
    baseline_records = CheckedAdd(
        baseline_records, other.baseline_records,
        "literal baseline-record count overflow");
    correction_records = CheckedAdd(
        correction_records, other.correction_records,
        "literal correction-record count overflow");
    raw_correction_events = CheckedAdd(
        raw_correction_events, other.raw_correction_events,
        "literal correction-event count overflow");
    maximum_key_bytes = std::max(maximum_key_bytes, other.maximum_key_bytes);
  }
};

struct GeneratedKey {
  std::string bytes;
  GenerationMetrics metrics;
};

struct WeightedKey {
  std::string bytes;
  std::int64_t weight{};
};

struct RouteEntry {
  std::uint64_t fingerprint{};
  std::uint32_t reference{};
};

class ThreadJoinGuard {
 public:
  explicit ThreadJoinGuard(std::vector<std::thread>& threads) noexcept
      : threads_(threads) {}
  ThreadJoinGuard(const ThreadJoinGuard&) = delete;
  ThreadJoinGuard& operator=(const ThreadJoinGuard&) = delete;
  ~ThreadJoinGuard() {
    for (auto& thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }

 private:
  std::vector<std::thread>& threads_;
};

void AppendLittleU32(std::string& output, std::uint32_t value) {
  for (std::uint32_t shift = 0U; shift < 32U; shift += 8U) {
    output.push_back(static_cast<char>((value >> shift) & 0xFFU));
  }
}

void AppendLittleU64(std::string& output, std::uint64_t value) {
  for (std::uint32_t shift = 0U; shift < 64U; shift += 8U) {
    output.push_back(static_cast<char>((value >> shift) & 0xFFU));
  }
}

void ReplaceLittleU64(std::string& output, std::uint64_t value) {
  if (output.size() < sizeof(value)) {
    throw std::logic_error("literal key length prefix is absent");
  }
  for (std::uint32_t shift = 0U; shift < 64U; shift += 8U) {
    output[shift / 8U] = static_cast<char>((value >> shift) & 0xFFU);
  }
}

void AppendUVarint(std::string& output, std::uint64_t value) {
  while (value >= 0x80U) {
    output.push_back(static_cast<char>((value & 0x7FU) | 0x80U));
    value >>= 7U;
  }
  output.push_back(static_cast<char>(value));
}

std::uint64_t UVarintSize(std::uint64_t value) noexcept {
  std::uint64_t result = 1U;
  while (value >= 0x80U) {
    value >>= 7U;
    ++result;
  }
  return result;
}

std::uint64_t ColorSize(const FirstColor& color) noexcept {
  std::uint64_t result = 0U;
  for (const auto coordinate : color) {
    result += UVarintSize(coordinate);
  }
  return result;
}

void AppendColor(std::string& output, const FirstColor& color) {
  for (const auto coordinate : color) {
    AppendUVarint(output, coordinate);
  }
}

void AppendMessage(std::string& output, const MessageKey& message) {
  AppendColor(output, message.first);
  AppendColor(output, message.second);
}

std::array<std::uint32_t, kMaxChannels> Tokens(const FirstColor& color,
                                               std::uint32_t domain) {
  std::array<std::uint32_t, kMaxChannels> output{};
  for (std::uint32_t channel = 0U; channel < kMaxChannels; ++channel) {
    output[channel] =
        ColorToken(color, kModuli[channel], channel, domain);
  }
  return output;
}

class TargetData {
 public:
  TargetData(const GraphIndex& graph, std::uint32_t target,
             std::vector<Deviation> support)
      : target_(target), degree_(graph.line_degrees()[target]) {
    std::sort(support.begin(), support.end(), ByTarget);
    BuildLookup(graph, support);
    BuildBaseline(graph, support);
    BuildBaselineTokens(graph);
  }

  [[nodiscard]] std::uint32_t target() const noexcept { return target_; }
  [[nodiscard]] std::uint32_t degree() const noexcept { return degree_; }
  [[nodiscard]] std::size_t support_size() const noexcept {
    return support_size_;
  }
  [[nodiscard]] const std::vector<BaselineRecord>& baseline() const noexcept {
    return baseline_;
  }

  [[nodiscard]] bool Lookup(
      std::uint32_t middle, std::uint32_t& atomic, std::uint32_t& common,
      std::array<std::uint32_t, kMaxChannels>& tokens) const noexcept {
    if (lookup_keys_.empty()) {
      return false;
    }
    auto slot = static_cast<std::size_t>(SplitMix64(middle)) & lookup_mask_;
    while (lookup_keys_[slot] != std::numeric_limits<std::uint32_t>::max()) {
      if (lookup_keys_[slot] == middle) {
        atomic = lookup_atomic_[slot];
        common = lookup_common_[slot];
        tokens = lookup_tokens_[slot];
        return true;
      }
      slot = (slot + 1U) & lookup_mask_;
    }
    return false;
  }

  [[nodiscard]] const std::array<std::uint32_t, kMaxChannels>&
  BaselineFirstTokens(std::uint32_t degree_bin) const {
    if (degree_bin >= baseline_first_tokens_.size()) {
      throw std::logic_error("literal target degree bin lies out of range");
    }
    return baseline_first_tokens_[degree_bin];
  }

  [[nodiscard]] std::uint64_t payload_bytes() const noexcept {
    return lookup_keys_.capacity() * sizeof(std::uint32_t) +
           lookup_common_.capacity() * sizeof(std::uint32_t) +
           lookup_atomic_.capacity() * sizeof(std::uint8_t) +
           lookup_tokens_.capacity() * sizeof(lookup_tokens_[0]) +
           baseline_.capacity() * sizeof(BaselineRecord) +
           baseline_first_tokens_.capacity() *
               sizeof(baseline_first_tokens_[0]);
  }

 private:
  struct BaselineEvent {
    FirstColor color{};
    std::int64_t multiplicity{};
  };

  static bool ByTarget(const Deviation& left, const Deviation& right) {
    return left.target < right.target;
  }

  void BuildLookup(const GraphIndex& graph,
                   const std::vector<Deviation>& support) {
    support_size_ = support.size();
    if (support.empty()) {
      return;
    }
    std::size_t capacity = 1U;
    while (capacity < 2U * support.size()) {
      if (capacity > std::numeric_limits<std::size_t>::max() / 2U) {
        throw std::overflow_error("literal target lookup capacity overflow");
      }
      capacity *= 2U;
    }
    lookup_mask_ = capacity - 1U;
    lookup_keys_.assign(capacity, std::numeric_limits<std::uint32_t>::max());
    lookup_common_.resize(capacity);
    lookup_atomic_.resize(capacity);
    lookup_tokens_.resize(capacity);
    for (const auto& deviation : support) {
      auto slot = static_cast<std::size_t>(SplitMix64(deviation.target)) &
                  lookup_mask_;
      while (lookup_keys_[slot] != std::numeric_limits<std::uint32_t>::max()) {
        if (lookup_keys_[slot] == deviation.target) {
          throw std::logic_error("literal target support repeats a middle edge");
        }
        slot = (slot + 1U) & lookup_mask_;
      }
      const auto middle_degree = graph.line_degrees()[deviation.target];
      const FirstColor actual{deviation.atomic, middle_degree, degree_,
                              deviation.common};
      lookup_keys_[slot] = deviation.target;
      lookup_common_[slot] = deviation.common;
      lookup_atomic_[slot] = deviation.atomic;
      lookup_tokens_[slot] = Tokens(actual, 2U);
    }
  }

  void BuildBaseline(const GraphIndex& graph,
                     const std::vector<Deviation>& support) {
    std::vector<BaselineEvent> events;
    events.reserve(graph.degree_values().size() + 2U * support.size());
    for (std::size_t bin = 0U; bin < graph.degree_values().size(); ++bin) {
      events.push_back(
          {{kNonedge, graph.degree_values()[bin], degree_, 0U},
           static_cast<std::int64_t>(graph.degree_counts()[bin])});
    }
    for (const auto& deviation : support) {
      const auto middle_degree = graph.line_degrees()[deviation.target];
      events.push_back(
          {{kNonedge, middle_degree, degree_, 0U}, -1});
      events.push_back(
          {{deviation.atomic, middle_degree, degree_, deviation.common}, 1});
    }
    std::sort(events.begin(), events.end(),
              [](const BaselineEvent& left, const BaselineEvent& right) {
                return left.color < right.color;
              });
    std::uint64_t mass = 0U;
    for (std::size_t begin = 0U; begin < events.size();) {
      auto end = begin + 1U;
      std::int64_t multiplicity = events[begin].multiplicity;
      while (end < events.size() && events[end].color == events[begin].color) {
        multiplicity += events[end].multiplicity;
        ++end;
      }
      if (multiplicity < 0) {
        throw std::logic_error("literal projected baseline has negative mass");
      }
      if (multiplicity > 0) {
        const auto exact = static_cast<std::uint64_t>(multiplicity);
        baseline_.push_back({events[begin].color, exact,
                             Tokens(events[begin].color, 2U)});
        mass = CheckedAdd(mass, exact,
                          "literal projected-baseline mass overflow");
      }
      begin = end;
    }
    if (mass != graph.line_vertices()) {
      throw std::logic_error("literal projected baseline has wrong mass");
    }
  }

  void BuildBaselineTokens(const GraphIndex& graph) {
    baseline_first_tokens_.reserve(graph.degree_values().size());
    for (const auto middle_degree : graph.degree_values()) {
      baseline_first_tokens_.push_back(
          Tokens({kNonedge, middle_degree, degree_, 0U}, 2U));
    }
  }

  std::uint32_t target_{};
  std::uint32_t degree_{};
  std::size_t support_size_{};
  std::size_t lookup_mask_{};
  std::vector<std::uint32_t> lookup_keys_;
  std::vector<std::uint32_t> lookup_common_;
  std::vector<std::uint8_t> lookup_atomic_;
  std::vector<std::array<std::uint32_t, kMaxChannels>> lookup_tokens_;
  std::vector<BaselineRecord> baseline_;
  std::vector<std::array<std::uint32_t, kMaxChannels>> baseline_first_tokens_;
};

class Evaluator {
 public:
  Evaluator(std::uint32_t root_vertices,
            std::span<const std::uint32_t> endpoints,
            std::span<const std::uint32_t> representatives,
            std::span<const std::uint32_t> references,
            std::uint64_t maximum_cached_deviations)
      : endpoint_storage_(endpoints.begin(), endpoints.end()),
        root_{root_vertices, endpoint_storage_, {}},
        graph_(root_), representatives_(representatives.begin(),
                                        representatives.end()) {
    Validate(references);
    BuildRepresentatives(maximum_cached_deviations);
    BuildTargets(references, maximum_cached_deviations);
  }

  [[nodiscard]] GeneratedKey Generate(std::uint32_t reference,
                                      std::uint64_t expected_joint_key,
                                      std::uint64_t maximum_key_bytes,
                                      std::uint64_t& charged_updates) const {
    const auto edges = graph_.line_vertices();
    const auto orbit = static_cast<std::size_t>(reference / edges);
    const auto target = static_cast<std::uint32_t>(reference % edges);
    if (orbit >= representative_data_.size()) {
      throw std::invalid_argument("literal reference orbit lies out of range");
    }
    const auto& representative = representative_data_[orbit];
    const auto& target_data = Target(target);
    const auto old_color = OldColor(representative, target);

    std::array<std::uint32_t, kMaxChannels> fingerprint{};
    const auto old_tokens = Tokens(old_color, 1U);
    for (std::uint32_t channel = 0U; channel < kMaxChannels; ++channel) {
      fingerprint[channel] = old_tokens[channel];
    }

    for (const auto& record : target_data.baseline()) {
      const FirstColor second{kNonedge, representative.degree,
                              record.first[1], 0U};
      const auto second_tokens = Tokens(second, 3U);
      for (std::uint32_t channel = 0U; channel < kMaxChannels; ++channel) {
        const auto term = MultiplyChannel(
            channel, record.first_tokens[channel], second_tokens[channel]);
        const auto multiplicity = static_cast<std::uint32_t>(
            record.multiplicity % kModuli[channel]);
        fingerprint[channel] = AddChannel(
            channel, fingerprint[channel],
            MultiplyChannel(channel, multiplicity, term));
      }
    }

    std::vector<CorrectionEvent> events;
    events.reserve(2U * representative.deviations.size());
    for (const auto& deviation : representative.deviations) {
      const auto middle = deviation.target;
      const auto middle_degree = graph_.line_degrees()[middle];
      std::uint32_t first_atomic = kNonedge;
      std::uint32_t first_common = 0U;
      std::array<std::uint32_t, kMaxChannels> first_tokens{};
      if (!target_data.Lookup(middle, first_atomic, first_common,
                              first_tokens)) {
        first_tokens = target_data.BaselineFirstTokens(
            graph_.degree_bins()[middle]);
      }
      const FirstColor first{first_atomic, middle_degree,
                             target_data.degree(), first_common};
      const FirstColor actual_second{deviation.atomic, representative.degree,
                                     middle_degree, deviation.common};
      const FirstColor baseline_second{kNonedge, representative.degree,
                                       middle_degree, 0U};
      events.push_back({{first, actual_second}, 1});
      events.push_back({{first, baseline_second}, -1});
      for (std::uint32_t channel = 0U; channel < kMaxChannels; ++channel) {
        const auto right_delta = SubtractChannel(
            channel, deviation.actual_tokens[channel],
            deviation.baseline_tokens[channel]);
        fingerprint[channel] = AddChannel(
            channel, fingerprint[channel],
            MultiplyChannel(channel, first_tokens[channel], right_delta));
      }
    }
    charged_updates = CheckedAdd(
        charged_updates, representative.deviations.size(),
        "literal correction work exceeds uint64");

    if (ThirdJointKey(fingerprint) != expected_joint_key) {
      throw std::logic_error(
          "literal key does not reproduce the supplied public joint fingerprint");
    }

    std::sort(events.begin(), events.end(),
              [](const CorrectionEvent& left, const CorrectionEvent& right) {
                return left.message < right.message;
              });
    std::vector<CorrectionRecord> corrections;
    corrections.reserve(events.size());
    for (std::size_t begin = 0U; begin < events.size();) {
      auto end = begin + 1U;
      std::int64_t multiplicity = events[begin].multiplicity;
      while (end < events.size() &&
             events[end].message == events[begin].message) {
        multiplicity += events[end].multiplicity;
        ++end;
      }
      if (multiplicity != 0) {
        corrections.push_back({events[begin].message, multiplicity});
      }
      begin = end;
    }

    std::uint64_t exact_key_bytes = 12U + ColorSize(old_color) +
                                    UVarintSize(target_data.baseline().size()) +
                                    UVarintSize(corrections.size());
    for (const auto& record : target_data.baseline()) {
      exact_key_bytes = CheckedAdd(
          exact_key_bytes,
          CheckedAdd(ColorSize(record.first), UVarintSize(record.multiplicity),
                     "literal baseline encoding size overflow"),
          "literal key encoding size overflow");
    }
    for (const auto& record : corrections) {
      const auto magnitude = record.multiplicity > 0
                                 ? static_cast<std::uint64_t>(record.multiplicity)
                                 : static_cast<std::uint64_t>(
                                       -(record.multiplicity + 1)) +
                                       1U;
      const auto message_bytes = CheckedAdd(
          ColorSize(record.message.first), ColorSize(record.message.second),
          "literal message encoding size overflow");
      exact_key_bytes = CheckedAdd(
          exact_key_bytes,
          CheckedAdd(message_bytes, 1U + UVarintSize(magnitude),
                     "literal correction encoding size overflow"),
          "literal key encoding size overflow");
    }
    if (exact_key_bytes > maximum_key_bytes ||
        exact_key_bytes > std::numeric_limits<std::size_t>::max()) {
      throw std::runtime_error("literal key crosses the per-key byte cap");
    }
    std::string key;
    key.reserve(static_cast<std::size_t>(exact_key_bytes));
    if (key.capacity() > maximum_key_bytes) {
      throw std::runtime_error("literal string allocation crosses per-key cap");
    }
    AppendLittleU64(key, 0U);
    AppendLittleU32(key, kLiteralKeyMagic);
    AppendColor(key, old_color);
    AppendUVarint(key, target_data.baseline().size());
    AppendUVarint(key, corrections.size());
    for (const auto& record : target_data.baseline()) {
      AppendColor(key, record.first);
      AppendUVarint(key, record.multiplicity);
    }
    for (const auto& record : corrections) {
      AppendMessage(key, record.message);
      key.push_back(record.multiplicity > 0 ? '\x01' : '\x00');
      const auto magnitude = record.multiplicity > 0
                                 ? static_cast<std::uint64_t>(record.multiplicity)
                                 : static_cast<std::uint64_t>(
                                       -(record.multiplicity + 1)) +
                                       1U;
      AppendUVarint(key, magnitude);
    }
    ReplaceLittleU64(key, key.size());
    if (key.size() != exact_key_bytes) {
      throw std::logic_error("literal key encoder produced the wrong byte length");
    }
    GenerationMetrics metrics{
        key.size(), target_data.baseline().size(), corrections.size(),
        events.size(), key.size()};
    return {std::move(key), metrics};
  }

  [[nodiscard]] std::uint64_t payload_bytes() const noexcept {
    std::uint64_t result = endpoint_storage_.capacity() * sizeof(std::uint32_t) +
                           representatives_.capacity() * sizeof(std::uint32_t) +
                           target_positions_.capacity() * sizeof(std::uint32_t);
    // GraphIndex owns these numeric lanes in addition to its reported
    // incidence arrays.  This deliberately overcharges degree palettes.
    result += graph_.incidence_payload_bytes();
    result += graph_.line_vertices() * 20U + graph_.root_vertices() * 8U;
    for (const auto& data : representative_data_) {
      result += sizeof(RepresentativeData) +
                data.deviations.capacity() * sizeof(RepresentativeDeviation);
    }
    for (const auto& data : target_data_) {
      result += sizeof(TargetData) + data.payload_bytes();
    }
    return result;
  }

  [[nodiscard]] std::uint64_t cached_deviations() const noexcept {
    return cached_deviations_;
  }
  [[nodiscard]] std::uint64_t maximum_representative_support() const noexcept {
    return maximum_representative_support_;
  }
  [[nodiscard]] std::uint64_t maximum_target_support() const noexcept {
    return maximum_target_support_;
  }

  [[nodiscard]] std::uint64_t CorrectionUpdates(
      std::uint32_t reference) const {
    const auto orbit = static_cast<std::size_t>(reference /
                                                graph_.line_vertices());
    if (orbit >= representative_data_.size()) {
      throw std::invalid_argument("literal correction-work orbit is invalid");
    }
    return representative_data_[orbit].deviations.size();
  }

 private:
  static bool ByRepresentativeTarget(const RepresentativeDeviation& left,
                                     const RepresentativeDeviation& right) {
    return left.target < right.target;
  }

  void Validate(std::span<const std::uint32_t> references) const {
    const auto edges = graph_.line_vertices();
    if (edges == 0U || edges > kMaximumLineVertices ||
        representatives_.empty() ||
        representatives_.size() > kMaximumPointOrbits ||
        references.size() > kMaximumReferences) {
      throw std::invalid_argument("literal evaluator dimensions exceed hard caps");
    }
    const auto domain = CheckedMultiply(
        edges, representatives_.size(),
        "literal packed reference domain overflow");
    if (domain >
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) +
            1U) {
      throw std::invalid_argument("literal packed reference domain exceeds uint32");
    }
    auto sorted_representatives = representatives_;
    std::sort(sorted_representatives.begin(), sorted_representatives.end());
    if (sorted_representatives.back() >= edges ||
        std::adjacent_find(sorted_representatives.begin(),
                           sorted_representatives.end()) !=
            sorted_representatives.end()) {
      throw std::invalid_argument("literal representatives are invalid");
    }
    std::uint32_t previous = 0U;
    for (std::size_t position = 0U; position < references.size(); ++position) {
      const auto reference = references[position];
      if (position != 0U && reference <= previous) {
        throw std::invalid_argument("literal references are not sorted unique");
      }
      previous = reference;
      if (reference >= domain) {
        throw std::invalid_argument("literal reference lies outside packed domain");
      }
    }
  }

  void ChargeCached(std::uint64_t count,
                    std::uint64_t maximum_cached_deviations) {
    cached_deviations_ = CheckedAdd(
        cached_deviations_, count,
        "literal cached-deviation count overflow");
    if (cached_deviations_ > maximum_cached_deviations ||
        cached_deviations_ > kMaximumCachedDeviations) {
      throw std::runtime_error("literal cached deviations cross hard cap");
    }
  }

  void BuildRepresentatives(std::uint64_t maximum_cached_deviations) {
    SupportBuilder builder(graph_);
    representative_data_.reserve(representatives_.size());
    std::vector<Deviation> support;
    for (const auto representative : representatives_) {
      builder.Build(representative, support);
      ChargeCached(support.size(), maximum_cached_deviations);
      maximum_representative_support_ =
          std::max(maximum_representative_support_,
                   static_cast<std::uint64_t>(support.size()));
      RepresentativeData data{representative,
                              graph_.line_degrees()[representative], {}};
      data.deviations.reserve(support.size());
      for (const auto& deviation : support) {
        const auto middle_degree = graph_.line_degrees()[deviation.target];
        const FirstColor actual{deviation.atomic, data.degree, middle_degree,
                                deviation.common};
        const FirstColor baseline{kNonedge, data.degree, middle_degree, 0U};
        data.deviations.push_back(
            {deviation.target, deviation.common, deviation.atomic,
             Tokens(actual, 3U), Tokens(baseline, 3U)});
      }
      std::sort(data.deviations.begin(), data.deviations.end(),
                ByRepresentativeTarget);
      representative_data_.push_back(std::move(data));
    }
  }

  void BuildTargets(std::span<const std::uint32_t> references,
                    std::uint64_t maximum_cached_deviations) {
    std::vector<std::uint32_t> targets;
    targets.reserve(references.size());
    const auto edges = graph_.line_vertices();
    for (const auto reference : references) {
      targets.push_back(static_cast<std::uint32_t>(reference % edges));
    }
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    target_positions_.assign(
        static_cast<std::size_t>(edges),
        std::numeric_limits<std::uint32_t>::max());
    target_data_.reserve(targets.size());
    SupportBuilder builder(graph_);
    std::vector<Deviation> support;
    for (const auto target : targets) {
      builder.Build(target, support);
      ChargeCached(support.size(), maximum_cached_deviations);
      maximum_target_support_ =
          std::max(maximum_target_support_,
                   static_cast<std::uint64_t>(support.size()));
      target_positions_[target] = static_cast<std::uint32_t>(target_data_.size());
      target_data_.emplace_back(graph_, target, support);
    }
  }

  [[nodiscard]] const TargetData& Target(std::uint32_t target) const {
    if (target >= target_positions_.size()) {
      throw std::logic_error("literal target lies outside lookup");
    }
    const auto position = target_positions_[target];
    if (position == std::numeric_limits<std::uint32_t>::max() ||
        position >= target_data_.size() ||
        target_data_[position].target() != target) {
      throw std::logic_error("literal target was not cached");
    }
    return target_data_[position];
  }

  [[nodiscard]] FirstColor OldColor(const RepresentativeData& data,
                                    std::uint32_t target) const {
    const auto iterator = std::lower_bound(
        data.deviations.begin(), data.deviations.end(), target,
        [](const RepresentativeDeviation& deviation, std::uint32_t value) {
          return deviation.target < value;
        });
    const auto target_degree = graph_.line_degrees()[target];
    if (iterator == data.deviations.end() || iterator->target != target) {
      return {kNonedge, data.degree, target_degree, 0U};
    }
    return {iterator->atomic, data.degree, target_degree, iterator->common};
  }

  std::vector<std::uint32_t> endpoint_storage_;
  EndpointTableView root_;
  GraphIndex graph_;
  std::vector<std::uint32_t> representatives_;
  std::vector<RepresentativeData> representative_data_;
  std::vector<std::uint32_t> target_positions_;
  std::vector<TargetData> target_data_;
  std::uint64_t cached_deviations_{};
  std::uint64_t maximum_representative_support_{};
  std::uint64_t maximum_target_support_{};
};

std::vector<RouteEntry> BuildRoute(
    std::span<const std::uint32_t> references,
    std::span<const std::uint64_t> fingerprints) {
  if (references.size() != fingerprints.size()) {
    throw std::invalid_argument("literal reference and fingerprint sizes differ");
  }
  const auto key_space = CheckedMultiply(
      CheckedMultiply(kModuli[0], kModuli[1],
                      "public joint-key space overflow"),
      kModuli[2], "public joint-key space overflow");
  std::vector<RouteEntry> result;
  result.reserve(references.size());
  for (std::size_t index = 0U; index < references.size(); ++index) {
    if (fingerprints[index] >= key_space) {
      throw std::invalid_argument("literal public joint key lies out of range");
    }
    result.push_back({fingerprints[index], references[index]});
  }
  std::sort(result.begin(), result.end(),
            [](const RouteEntry& left, const RouteEntry& right) {
              return std::tie(left.fingerprint, left.reference) <
                     std::tie(right.fingerprint, right.reference);
            });
  return result;
}

std::uint64_t GroupWeight(std::span<const RouteEntry> group,
                          std::span<const std::uint64_t> orbit_weights,
                          std::uint64_t line_vertices) {
  std::uint64_t result = 0U;
  for (const auto& entry : group) {
    const auto orbit = static_cast<std::size_t>(entry.reference / line_vertices);
    if (orbit >= orbit_weights.size()) {
      throw std::logic_error("literal route contains an invalid orbit");
    }
    result = CheckedAdd(result, orbit_weights[orbit],
                        "literal fingerprint-fibre weight overflow");
  }
  return result;
}

struct ComparisonResult {
  std::uint32_t distinguished{};
  std::string witness;
  std::int64_t witness_delta{};
  std::array<std::uint64_t, kMetricCount> metrics{};
};

ComparisonResult Compare(
    const Evaluator& left, const Evaluator& right,
    std::span<const std::uint32_t> references,
    std::span<const std::uint64_t> left_fingerprints,
    std::span<const std::uint64_t> right_fingerprints,
    std::span<const std::uint64_t> orbit_weights,
    std::uint64_t line_vertices, std::uint32_t workers,
    std::uint64_t maximum_key_bytes, std::uint64_t maximum_live_key_bytes,
    std::uint64_t maximum_total_correction_updates,
    std::uint64_t memory_cap_bytes) {
  if (workers == 0U || workers > 64U || maximum_key_bytes == 0U ||
      maximum_live_key_bytes == 0U ||
      maximum_total_correction_updates == 0U || memory_cap_bytes == 0U) {
    throw std::invalid_argument("literal comparison has an invalid resource cap");
  }
  const auto left_route = BuildRoute(references, left_fingerprints);
  const auto right_route = BuildRoute(references, right_fingerprints);
  const auto route_bytes = CheckedMultiply(
      CheckedAdd(left_route.capacity(), right_route.capacity(),
                 "literal route capacity overflow"),
      sizeof(RouteEntry), "literal route byte count overflow");
  const auto base_payload = CheckedAdd(
      CheckedAdd(left.payload_bytes(), right.payload_bytes(),
                 "literal evaluator payload overflow"),
      route_bytes, "literal evaluator payload overflow");
  if (base_payload >= memory_cap_bytes) {
    throw std::runtime_error("literal evaluator base payload crosses memory cap");
  }
  std::uint64_t admitted_updates = 0U;
  for (const auto reference : references) {
    admitted_updates = CheckedAdd(
        admitted_updates, left.CorrectionUpdates(reference),
        "literal admitted correction work overflow");
    admitted_updates = CheckedAdd(
        admitted_updates, right.CorrectionUpdates(reference),
        "literal admitted correction work overflow");
    if (admitted_updates > maximum_total_correction_updates) {
      throw std::runtime_error("literal correction work crosses hard cap");
    }
  }
  std::uint64_t orbit_mass = 0U;
  for (const auto weight : orbit_weights) {
    if (weight == 0U ||
        weight > static_cast<std::uint64_t>(
                     std::numeric_limits<std::int64_t>::max())) {
      throw std::invalid_argument("literal orbit weight is invalid");
    }
    orbit_mass = CheckedAdd(orbit_mass, weight,
                            "literal orbit-weight sum overflow");
  }
  if (orbit_mass != line_vertices) {
    throw std::invalid_argument("literal orbit weights do not cover the carrier");
  }

  ComparisonResult result;
  result.metrics[0] = 0U;
  result.metrics[1] = line_vertices;
  result.metrics[2] = orbit_weights.size();
  result.metrics[3] = references.size();
  result.metrics[4] = CheckedMultiply(
      line_vertices, orbit_weights.size(), "literal aligned-state count overflow");
  result.metrics[5] = result.metrics[4] - references.size();
  result.metrics[21] = std::max(left.maximum_representative_support(),
                                right.maximum_representative_support());
  result.metrics[22] =
      std::max(left.maximum_target_support(), right.maximum_target_support());
  result.metrics[23] = CheckedAdd(
      left.cached_deviations(), right.cached_deviations(),
      "literal cached-deviation total overflow");
  result.metrics[27] = kCodecVersion;
  result.metrics[30] = base_payload;
  result.metrics[31] = admitted_updates;

  std::size_t left_begin = 0U;
  std::size_t right_begin = 0U;
  while (left_begin < left_route.size() || right_begin < right_route.size()) {
    if (left_begin == left_route.size() ||
        right_begin == right_route.size() ||
        left_route[left_begin].fingerprint !=
            right_route[right_begin].fingerprint) {
      // Fingerprints are caller-supplied routing hints, not evidence.  A
      // mismatched route cannot produce a positive result until every hint has
      // been regenerated, so reject it instead of treating it as a witness.
      throw std::invalid_argument(
          "literal public-fingerprint routes differ between sides");
    }
    const auto fingerprint = left_route[left_begin].fingerprint;
    auto left_end = left_begin + 1U;
    while (left_end < left_route.size() &&
           left_route[left_end].fingerprint == fingerprint) {
      ++left_end;
    }
    auto right_end = right_begin + 1U;
    while (right_end < right_route.size() &&
           right_route[right_end].fingerprint == fingerprint) {
      ++right_end;
    }
    const auto left_group = std::span<const RouteEntry>(
        left_route.data() + left_begin, left_end - left_begin);
    const auto right_group = std::span<const RouteEntry>(
        right_route.data() + right_begin, right_end - right_begin);
    const auto left_mass = GroupWeight(left_group, orbit_weights, line_vertices);
    const auto right_mass = GroupWeight(right_group, orbit_weights, line_vertices);
    result.metrics[24] = CheckedAdd(result.metrics[24], left_mass,
                                    "literal routed weight overflow");
    result.metrics[25] = CheckedAdd(result.metrics[25], right_mass,
                                    "literal routed weight overflow");
    if (left_mass != right_mass) {
      // As above, weighted fingerprint mass is only an admission/routing
      // condition.  It must never bypass literal regeneration.
      throw std::invalid_argument(
          "literal public-fingerprint routed masses differ between sides");
    }

    const auto combined = CheckedAdd(left_group.size(), right_group.size(),
                                     "literal fibre state count overflow");
    result.metrics[6] = CheckedAdd(result.metrics[6], 1U,
                                   "literal fingerprint-fibre count overflow");
    result.metrics[7] = std::max(result.metrics[7], combined);
    const auto active_workers = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(workers, std::max<std::uint64_t>(1U, combined)));
    const auto record_charge = CheckedMultiply(
        combined, sizeof(WeightedKey) + kPerKeyAllocationCharge,
        "literal fibre record charge overflow");
    const auto in_flight_key_charge = CheckedMultiply(
        active_workers, maximum_key_bytes,
        "literal in-flight key charge overflow");
    const auto maximum_support = std::max(
        left.maximum_representative_support(),
        right.maximum_representative_support());
    const auto per_worker_scratch = CheckedMultiply(
        2U * maximum_support,
        sizeof(CorrectionEvent) + sizeof(CorrectionRecord),
        "literal worker scratch charge overflow");
    const auto scratch_charge = CheckedMultiply(
        active_workers, per_worker_scratch,
        "literal worker scratch charge overflow");
    const auto pre_live_without_witness = CheckedAdd(
        record_charge, in_flight_key_charge,
        "literal pre-generation key charge overflow");
    const auto pre_live_key_charge = CheckedAdd(
        pre_live_without_witness, result.witness.capacity(),
        "literal retained-witness charge overflow");
    const auto pre_generation_charge = CheckedAdd(
        pre_live_key_charge, scratch_charge,
        "literal pre-generation memory charge overflow");
    if (pre_live_key_charge > maximum_live_key_bytes ||
        CheckedAdd(base_payload, pre_generation_charge,
                   "literal pre-generation memory overflow") >
            memory_cap_bytes) {
      throw std::runtime_error(
          "literal fingerprint fibre is not admitted by memory caps");
    }
    std::vector<WeightedKey> keys(static_cast<std::size_t>(combined));
    std::atomic<std::uint64_t> retained_key_bytes{0U};
    std::vector<GenerationMetrics> worker_left_metrics(active_workers);
    std::vector<GenerationMetrics> worker_right_metrics(active_workers);
    std::vector<std::uint64_t> worker_left_updates(active_workers, 0U);
    std::vector<std::uint64_t> worker_right_updates(active_workers, 0U);
    std::vector<std::exception_ptr> failures(active_workers);
    std::vector<std::thread> pool;
    // Declared after the vector so it joins already launched workers before
    // vector destruction if a later thread constructor throws.
    ThreadJoinGuard join_guard(pool);
    const auto generate = [&](std::uint32_t worker) {
      try {
        const auto begin = static_cast<std::size_t>(
            combined * worker / active_workers);
        const auto end = static_cast<std::size_t>(
            combined * (worker + 1U) / active_workers);
        for (auto position = begin; position < end; ++position) {
          const bool is_left = position < left_group.size();
          const auto local = is_left ? position : position - left_group.size();
          const auto& entry = is_left ? left_group[local] : right_group[local];
          const auto& evaluator = is_left ? left : right;
          auto& updates = is_left ? worker_left_updates[worker]
                                  : worker_right_updates[worker];
          auto generated = evaluator.Generate(
              entry.reference, fingerprint, maximum_key_bytes,
              updates);
          const auto previous_retained = retained_key_bytes.fetch_add(
              generated.bytes.capacity(), std::memory_order_relaxed);
          const auto retained = CheckedAdd(
              previous_retained, generated.bytes.capacity(),
              "literal retained key-byte count overflow");
          const auto active_key_charge = CheckedAdd(
              pre_live_key_charge, retained,
              "literal active key-byte charge overflow");
          if (active_key_charge > maximum_live_key_bytes ||
              CheckedAdd(
                  base_payload,
                  CheckedAdd(active_key_charge, scratch_charge,
                             "literal active memory charge overflow"),
                  "literal active memory charge overflow") >
                  memory_cap_bytes) {
            throw std::runtime_error(
                "literal retained keys cross memory cap during generation");
          }
          auto& side_metrics = is_left ? worker_left_metrics[worker]
                                      : worker_right_metrics[worker];
          side_metrics.Add(generated.metrics);
          const auto orbit =
              static_cast<std::size_t>(entry.reference / line_vertices);
          const auto weight = static_cast<std::int64_t>(orbit_weights[orbit]);
          keys[position] =
              {std::move(generated.bytes), is_left ? weight : -weight};
        }
      } catch (...) {
        failures[worker] = std::current_exception();
      }
    };
    for (std::uint32_t worker = 0U; worker + 1U < active_workers; ++worker) {
      pool.emplace_back(generate, worker);
    }
    generate(active_workers - 1U);
    for (auto& thread : pool) {
      thread.join();
    }
    for (const auto& failure : failures) {
      if (failure) {
        std::rethrow_exception(failure);
      }
    }

    GenerationMetrics left_fibre_metrics;
    GenerationMetrics right_fibre_metrics;
    std::uint64_t left_fibre_updates = 0U;
    std::uint64_t right_fibre_updates = 0U;
    for (std::uint32_t worker = 0U; worker < active_workers; ++worker) {
      left_fibre_metrics.Add(worker_left_metrics[worker]);
      right_fibre_metrics.Add(worker_right_metrics[worker]);
      left_fibre_updates = CheckedAdd(
          left_fibre_updates, worker_left_updates[worker],
          "literal fibre correction work overflow");
      right_fibre_updates = CheckedAdd(
          right_fibre_updates, worker_right_updates[worker],
          "literal fibre correction work overflow");
    }
    const auto fibre_key_bytes = CheckedAdd(
        left_fibre_metrics.key_bytes, right_fibre_metrics.key_bytes,
        "literal fibre key-byte count overflow");
    std::uint64_t fibre_allocated_key_bytes = 0U;
    for (const auto& key : keys) {
      fibre_allocated_key_bytes = CheckedAdd(
          fibre_allocated_key_bytes, key.bytes.capacity(),
          "literal allocated key-byte count overflow");
    }
    const auto fibre_live_key_charge = CheckedAdd(
        record_charge, fibre_allocated_key_bytes,
        "literal live key charge overflow");
    const auto live_key_charge = CheckedAdd(
        fibre_live_key_charge, result.witness.capacity(),
        "literal retained-witness charge overflow");
    const auto live_charge = CheckedAdd(
        live_key_charge, scratch_charge,
        "literal live memory charge overflow");
    if (live_key_charge > maximum_live_key_bytes ||
        CheckedAdd(base_payload, live_charge,
                   "literal charged memory overflow") > memory_cap_bytes) {
      throw std::runtime_error("literal fingerprint fibre crosses memory cap");
    }
    const auto total_updates = CheckedAdd(
        CheckedAdd(result.metrics[17], result.metrics[18],
                   "literal correction work overflow"),
        CheckedAdd(left_fibre_updates, right_fibre_updates,
                   "literal correction work overflow"),
        "literal correction work overflow");
    if (total_updates > maximum_total_correction_updates) {
      throw std::runtime_error("literal correction work crosses hard cap");
    }

    result.metrics[8] = CheckedAdd(result.metrics[8], left_group.size(),
                                   "literal processed-left count overflow");
    result.metrics[9] = CheckedAdd(result.metrics[9], right_group.size(),
                                   "literal processed-right count overflow");
    // Worker ranges put all left records first; split their exact metrics by
    // scanning the materialized keys, while aggregate record counts remain a
    // fibre total in lanes 13--18.  Lanes 10--11 retain side byte totals.
    for (std::size_t position = 0U; position < keys.size(); ++position) {
      const auto lane = position < left_group.size() ? 10U : 11U;
      result.metrics[lane] = CheckedAdd(
          result.metrics[lane], keys[position].bytes.size(),
          "literal side key-byte total overflow");
    }
    result.metrics[12] = std::max(
        result.metrics[12],
        std::max(left_fibre_metrics.maximum_key_bytes,
                 right_fibre_metrics.maximum_key_bytes));
    result.metrics[13] = CheckedAdd(
        result.metrics[13], left_fibre_metrics.baseline_records,
        "literal baseline-record total overflow");
    result.metrics[14] = CheckedAdd(
        result.metrics[14], right_fibre_metrics.baseline_records,
        "literal baseline-record total overflow");
    result.metrics[15] = CheckedAdd(
        result.metrics[15], left_fibre_metrics.correction_records,
        "literal correction-record total overflow");
    result.metrics[16] = CheckedAdd(
        result.metrics[16], right_fibre_metrics.correction_records,
        "literal correction-record total overflow");
    result.metrics[17] = CheckedAdd(
        result.metrics[17], left_fibre_updates,
        "literal correction-work total overflow");
    result.metrics[18] = CheckedAdd(
        result.metrics[18], right_fibre_updates,
        "literal correction-work total overflow");
    result.metrics[19] = std::max(result.metrics[19], fibre_key_bytes);
    result.metrics[20] = std::max(result.metrics[20], live_charge);
    result.metrics[26] = fingerprint;

    std::sort(keys.begin(), keys.end(),
              [](const WeightedKey& left_key, const WeightedKey& right_key) {
                return left_key.bytes < right_key.bytes;
              });
    for (std::size_t begin = 0U; begin < keys.size();) {
      auto end = begin + 1U;
      std::int64_t delta = keys[begin].weight;
      while (end < keys.size() && keys[end].bytes == keys[begin].bytes) {
        if ((keys[end].weight > 0 &&
             delta > std::numeric_limits<std::int64_t>::max() -
                         keys[end].weight) ||
            (keys[end].weight < 0 &&
             delta < std::numeric_limits<std::int64_t>::min() -
                         keys[end].weight)) {
          throw std::overflow_error("literal weighted-key delta overflow");
        }
        delta += keys[end].weight;
        ++end;
      }
      if (delta != 0) {
        result.distinguished = 1U;
        result.metrics[0] = 1U;
        result.metrics[29] = CheckedAdd(
            result.metrics[29], 1U,
            "literal nonzero-run count overflow");
        // Retain the first exact witness, but deliberately finish every fibre.
        // A positive return is therefore possible only after every supplied
        // fingerprint has been regenerated from its literal signature.
        if (result.witness.empty()) {
          // Transfer the already charged allocation instead of making an
          // unaccounted copy.  The key is not inspected again after this run.
          result.witness = std::move(keys[begin].bytes);
          result.witness_delta = delta;
        }
      }
      begin = end;
    }
    left_begin = left_end;
    right_begin = right_end;
  }
  result.metrics[28] = 1U;
  return result;
}

}  // namespace ilg_tower::pair_second_moment::exact_literal

extern "C" int ilg_pair2_exact_literal_emit(
    std::uint32_t root_vertices, const std::uint32_t* endpoints,
    std::uint64_t line_vertices, const std::uint32_t* representatives,
    std::uint32_t orbit_count, const std::uint32_t* references,
    const std::uint64_t* joint_keys, std::uint64_t reference_count,
    std::uint64_t maximum_cached_deviations,
    std::uint64_t maximum_key_bytes, std::uint64_t maximum_output_bytes,
    std::uint64_t* offsets, std::uint8_t* payload,
    std::uint64_t payload_capacity, std::uint64_t* metrics,
    std::uint64_t metric_count) {
  return Protect([&]() {
    using namespace ilg_tower::pair_second_moment::exact_literal;
    if (root_vertices == 0U || root_vertices > kMaximumRootVertices ||
        line_vertices == 0U || line_vertices > kMaximumLineVertices ||
        line_vertices > std::numeric_limits<std::uint32_t>::max() ||
        line_vertices > std::numeric_limits<std::size_t>::max() / 2U ||
        orbit_count == 0U || orbit_count > kMaximumPointOrbits ||
        reference_count > kMaximumEmitReferences ||
        reference_count > std::numeric_limits<std::size_t>::max() ||
        maximum_cached_deviations == 0U || maximum_key_bytes == 0U ||
        maximum_output_bytes == 0U || metric_count < kMetricCount ||
        endpoints == nullptr || representatives == nullptr ||
        offsets == nullptr || metrics == nullptr ||
        (reference_count != 0U &&
         (references == nullptr || joint_keys == nullptr))) {
      throw std::invalid_argument("literal emit received invalid dimensions or pointers");
    }
    if (payload_capacity != 0U && payload == nullptr) {
      throw std::invalid_argument("literal emit payload pointer is null");
    }
    const auto endpoint_count = static_cast<std::size_t>(2U * line_vertices);
    const auto references_size = static_cast<std::size_t>(reference_count);
    Evaluator evaluator(
        root_vertices,
        std::span<const std::uint32_t>(endpoints, endpoint_count),
        std::span<const std::uint32_t>(representatives, orbit_count),
        std::span<const std::uint32_t>(references, references_size),
        maximum_cached_deviations);
    std::uint64_t total = 0U;
    std::uint64_t updates = 0U;
    GenerationMetrics aggregate;
    offsets[0] = 0U;
    for (std::size_t index = 0U; index < references_size; ++index) {
      auto generated = evaluator.Generate(references[index], joint_keys[index],
                                          maximum_key_bytes, updates);
      aggregate.Add(generated.metrics);
      total = ilg_tower::pair_second_moment::CheckedAdd(
          total, generated.bytes.size(),
          "literal emit output-byte count overflow");
      if (total > maximum_output_bytes || total > payload_capacity) {
        throw std::runtime_error("literal emit output crosses byte cap");
      }
      std::copy(generated.bytes.begin(), generated.bytes.end(),
                payload + offsets[index]);
      offsets[index + 1U] = total;
    }
    std::fill(metrics, metrics + metric_count, 0U);
    metrics[0] = reference_count;
    metrics[1] = total;
    metrics[2] = aggregate.maximum_key_bytes;
    metrics[3] = aggregate.baseline_records;
    metrics[4] = aggregate.correction_records;
    metrics[5] = aggregate.raw_correction_events;
    metrics[6] = updates;
    metrics[7] = evaluator.payload_bytes();
    metrics[8] = evaluator.cached_deviations();
    metrics[9] = kCodecVersion;
  });
}

extern "C" int ilg_pair2_exact_literal_compare(
    std::uint32_t left_root_vertices, const std::uint32_t* left_endpoints,
    std::uint32_t right_root_vertices, const std::uint32_t* right_endpoints,
    std::uint64_t line_vertices, const std::uint32_t* left_representatives,
    const std::uint32_t* right_representatives,
    const std::uint64_t* orbit_weights, std::uint32_t orbit_count,
    const std::uint32_t* references, const std::uint64_t* left_joint_keys,
    const std::uint64_t* right_joint_keys, std::uint64_t reference_count,
    std::uint32_t workers, std::uint64_t maximum_cached_deviations,
    std::uint64_t maximum_key_bytes, std::uint64_t maximum_live_key_bytes,
    std::uint64_t maximum_total_correction_updates,
    std::uint64_t memory_cap_bytes, std::uint32_t* distinguished,
    std::uint8_t* witness, std::uint64_t witness_capacity,
    std::uint64_t* witness_size, std::int64_t* witness_delta,
    std::uint64_t* metrics, std::uint64_t metric_count) {
  return Protect([&]() {
    using namespace ilg_tower::pair_second_moment::exact_literal;
    if (left_root_vertices == 0U ||
        left_root_vertices > kMaximumRootVertices ||
        right_root_vertices == 0U ||
        right_root_vertices > kMaximumRootVertices ||
        line_vertices == 0U || line_vertices > kMaximumLineVertices ||
        line_vertices > std::numeric_limits<std::uint32_t>::max() ||
        line_vertices > std::numeric_limits<std::size_t>::max() / 2U ||
        orbit_count == 0U || orbit_count > kMaximumPointOrbits ||
        reference_count > kMaximumReferences ||
        reference_count > std::numeric_limits<std::size_t>::max() ||
        workers == 0U || workers > 64U ||
        maximum_cached_deviations == 0U || maximum_key_bytes == 0U ||
        maximum_live_key_bytes == 0U ||
        maximum_total_correction_updates == 0U || memory_cap_bytes == 0U ||
        metric_count < kMetricCount || left_endpoints == nullptr ||
        right_endpoints == nullptr || left_representatives == nullptr ||
        right_representatives == nullptr || orbit_weights == nullptr ||
        distinguished == nullptr || witness_size == nullptr ||
        witness_delta == nullptr || metrics == nullptr ||
        (reference_count != 0U &&
         (references == nullptr || left_joint_keys == nullptr ||
          right_joint_keys == nullptr))) {
      throw std::invalid_argument(
          "literal compare received invalid dimensions or pointers");
    }
    const auto domain = ilg_tower::pair_second_moment::CheckedMultiply(
        line_vertices, orbit_count, "literal packed domain overflow");
    if (domain >
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) +
            1U) {
      throw std::invalid_argument("literal packed reference domain exceeds uint32");
    }
    const auto endpoint_count = static_cast<std::size_t>(2U * line_vertices);
    const auto references_size = static_cast<std::size_t>(reference_count);
    const auto reference_span =
        std::span<const std::uint32_t>(references, references_size);
    Evaluator left(
        left_root_vertices,
        std::span<const std::uint32_t>(left_endpoints, endpoint_count),
        std::span<const std::uint32_t>(left_representatives, orbit_count),
        reference_span, maximum_cached_deviations);
    Evaluator right(
        right_root_vertices,
        std::span<const std::uint32_t>(right_endpoints, endpoint_count),
        std::span<const std::uint32_t>(right_representatives, orbit_count),
        reference_span, maximum_cached_deviations);
    const auto result = Compare(
        left, right, reference_span,
        std::span<const std::uint64_t>(left_joint_keys, references_size),
        std::span<const std::uint64_t>(right_joint_keys, references_size),
        std::span<const std::uint64_t>(orbit_weights, orbit_count),
        line_vertices, workers, maximum_key_bytes, maximum_live_key_bytes,
        maximum_total_correction_updates, memory_cap_bytes);
    if (result.witness.size() > witness_capacity ||
        (!result.witness.empty() && witness == nullptr)) {
      throw std::runtime_error("literal witness crosses output byte cap");
    }
    if (!result.witness.empty()) {
      std::copy(result.witness.begin(), result.witness.end(), witness);
    }
    *distinguished = result.distinguished;
    *witness_size = result.witness.size();
    *witness_delta = result.witness_delta;
    std::copy(result.metrics.begin(), result.metrics.end(), metrics);
    std::fill(metrics + result.metrics.size(), metrics + metric_count, 0U);
  });
}
