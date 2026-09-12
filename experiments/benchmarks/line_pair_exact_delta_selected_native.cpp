// Selected-state exact public fingerprints for the pair-354 delta route.
//
// This translation unit reuses the audited endpoint index, support builder,
// public token map, and modular arithmetic from the production v2 kernel.  It
// evaluates only packed representative-target references already proved not
// to cancel literally.  Output is the injective mixed-radix packing of the
// three public second-round residues.  A weighted histogram mismatch is a
// sound positive certificate; equality remains inconclusive.

#include "line_pair_second_moment_native.cpp"

#include <atomic>
#include <unordered_map>

namespace ilg_tower::pair_second_moment {
namespace selected_delta {

constexpr std::uint64_t kMaximumLineVertices = 500'000U;
constexpr std::uint32_t kMaximumPointOrbits = 10'000U;
constexpr std::uint64_t kMaximumReferences = 1'000'000U;
constexpr std::uint64_t kMaximumCachedDeviations = 20'000'000U;
constexpr std::uint32_t kMaximumLineDegree = 255U;

class Evaluator {
 public:
  Evaluator(std::uint32_t root_vertices,
            std::span<const std::uint32_t> endpoints,
            std::span<const std::uint32_t> representatives,
            std::span<const std::uint32_t> references)
      : endpoint_storage_(endpoints.begin(), endpoints.end()),
        root_{root_vertices, endpoint_storage_, {}},
        graph_(root_), representatives_(representatives.begin(),
                                        representatives.end()),
        references_(references.begin(), references.end()) {
    Validate();
    if (graph_.max_line_degree() > kMaximumLineDegree) {
      throw std::invalid_argument("selected-delta line degree exceeds cache cap");
    }
    BuildSupports();
    BuildPalette();
    BuildTokens();
    BuildDegreeBaselines();
  }

  void Evaluate(std::uint32_t workers, std::uint64_t* output,
                std::uint64_t* metrics) const {
    if (workers == 0U || workers > 64U || output == nullptr || metrics == nullptr) {
      throw std::invalid_argument("bad selected-delta worker/output configuration");
    }
    workers = static_cast<std::uint32_t>(std::min<std::size_t>(
        workers, std::max<std::size_t>(1U, references_.size())));
    std::vector<std::uint64_t> updates(workers, 0U);
    std::vector<std::exception_ptr> failures(workers);
    std::vector<std::thread> pool;
    const auto run = [&](std::uint32_t worker) {
      try {
        const auto begin = references_.size() * worker / workers;
        const auto end = references_.size() * (worker + 1U) / workers;
        for (std::size_t position = begin; position < end; ++position) {
          output[position] = EvaluateOne(references_[position], updates[worker]);
        }
      } catch (...) {
        failures[worker] = std::current_exception();
      }
    };
    for (std::uint32_t worker = 0; worker + 1U < workers; ++worker) {
      pool.emplace_back(run, worker);
    }
    run(workers - 1U);
    for (auto& thread : pool) {
      thread.join();
    }
    for (const auto& failure : failures) {
      if (failure) {
        std::rethrow_exception(failure);
      }
    }
    metrics[0] = references_.size();
    metrics[1] = std::accumulate(updates.begin(), updates.end(), 0ULL);
    metrics[2] = colors_.size();
    metrics[3] = target_ids_.size();
  }

 private:
  static bool ByTarget(const Deviation& left, const Deviation& right) {
    return left.target < right.target;
  }

  void Validate() const {
    const auto edges = graph_.line_vertices();
    if (edges == 0U || edges > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("selected-delta carrier order is invalid");
    }
    if (representatives_.empty()) {
      throw std::invalid_argument("selected-delta representatives are empty");
    }
    std::uint32_t previous = 0U;
    for (std::size_t position = 0; position < references_.size(); ++position) {
      const auto reference = references_[position];
      if (position != 0U && reference <= previous) {
        throw std::invalid_argument("selected-delta references are not sorted unique");
      }
      previous = reference;
      const auto orbit = static_cast<std::uint64_t>(reference) / edges;
      const auto target = static_cast<std::uint64_t>(reference) % edges;
      if (orbit >= representatives_.size() || target >= edges ||
          representatives_[orbit] >= edges) {
        throw std::invalid_argument("selected-delta reference lies out of range");
      }
    }
  }

  void BuildSupports() {
    SupportBuilder builder(graph_);
    std::uint64_t cached_deviations = 0U;
    representative_supports_.resize(representatives_.size());
    for (std::size_t orbit = 0; orbit < representatives_.size(); ++orbit) {
      builder.Build(representatives_[orbit], representative_supports_[orbit]);
      cached_deviations = CheckedAdd(
          cached_deviations, representative_supports_[orbit].size(),
          "selected-delta cached support count overflow");
      if (cached_deviations > kMaximumCachedDeviations) {
        throw std::invalid_argument("selected-delta cached supports exceed cap");
      }
      std::sort(representative_supports_[orbit].begin(),
                representative_supports_[orbit].end(), ByTarget);
    }
    target_ids_.reserve(references_.size());
    const auto edges = graph_.line_vertices();
    for (const auto reference : references_) {
      target_ids_.push_back(static_cast<std::uint32_t>(reference % edges));
    }
    std::sort(target_ids_.begin(), target_ids_.end());
    target_ids_.erase(std::unique(target_ids_.begin(), target_ids_.end()),
                      target_ids_.end());
    target_supports_.resize(target_ids_.size());
    for (std::size_t index = 0; index < target_ids_.size(); ++index) {
      builder.Build(target_ids_[index], target_supports_[index]);
      cached_deviations = CheckedAdd(
          cached_deviations, target_supports_[index].size(),
          "selected-delta cached support count overflow");
      if (cached_deviations > kMaximumCachedDeviations) {
        throw std::invalid_argument("selected-delta cached supports exceed cap");
      }
      std::sort(target_supports_[index].begin(), target_supports_[index].end(),
                ByTarget);
    }
  }

  [[nodiscard]] std::uint64_t LookupIndex(const FirstColor& color) const {
    const auto span = static_cast<std::uint64_t>(graph_.max_line_degree()) + 1U;
    if (color[0] > 2U || color[1] >= span || color[2] >= span || color[3] >= span) {
      throw std::logic_error("selected-delta first color lies outside lookup");
    }
    return ((static_cast<std::uint64_t>(color[0]) * span + color[1]) * span +
            color[2]) *
               span +
           color[3];
  }

  void AddColor(const FirstColor& color) {
    const auto lookup = LookupIndex(color);
    if (color_lookup_[lookup] != std::numeric_limits<std::uint32_t>::max()) {
      return;
    }
    color_lookup_[lookup] = static_cast<std::uint32_t>(colors_.size());
    colors_.push_back(color);
  }

  void AddSupportColors(std::uint32_t anchor,
                        const std::vector<Deviation>& support) {
    const auto anchor_degree = graph_.line_degrees()[anchor];
    for (const auto& deviation : support) {
      const auto target_degree = graph_.line_degrees()[deviation.target];
      AddColor({deviation.atomic, anchor_degree, target_degree,
                deviation.common});
      AddColor({deviation.atomic, target_degree, anchor_degree,
                deviation.common});
    }
  }

  void BuildPalette() {
    const auto span = static_cast<std::uint64_t>(graph_.max_line_degree()) + 1U;
    color_lookup_.assign(3U * span * span * span,
                         std::numeric_limits<std::uint32_t>::max());
    for (const auto left_degree : graph_.degree_values()) {
      for (const auto right_degree : graph_.degree_values()) {
        AddColor({kNonedge, left_degree, right_degree, 0U});
      }
    }
    for (std::size_t orbit = 0; orbit < representatives_.size(); ++orbit) {
      AddSupportColors(representatives_[orbit], representative_supports_[orbit]);
    }
    for (std::size_t index = 0; index < target_ids_.size(); ++index) {
      AddSupportColors(target_ids_[index], target_supports_[index]);
    }
  }

  [[nodiscard]] std::uint32_t ColorId(const FirstColor& color) const {
    const auto identifier = color_lookup_[LookupIndex(color)];
    if (identifier == std::numeric_limits<std::uint32_t>::max()) {
      throw std::logic_error("selected-delta runtime color is absent from palette");
    }
    return identifier;
  }

  void BuildTokens() {
    for (auto& domain : tokens_) {
      domain.resize(colors_.size() * kMaxChannels);
    }
    for (std::uint32_t domain = 0; domain < tokens_.size(); ++domain) {
      for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
        for (std::uint32_t identifier = 0; identifier < colors_.size();
             ++identifier) {
          tokens_[domain][static_cast<std::size_t>(channel) * colors_.size() +
                          identifier] =
              ColorToken(colors_[identifier], kModuli[channel], channel,
                         domain + 1U);
        }
      }
    }
  }

  [[nodiscard]] std::uint32_t Token(std::uint32_t domain,
                                    std::uint32_t channel,
                                    const FirstColor& color) const {
    return tokens_[domain - 1U][static_cast<std::size_t>(channel) * colors_.size() +
                                ColorId(color)];
  }

  [[nodiscard]] std::size_t DegreeBaseIndex(std::uint32_t left_degree,
                                             std::uint32_t right_degree,
                                             std::uint32_t channel) const {
    const auto span = static_cast<std::size_t>(graph_.max_line_degree()) + 1U;
    return (static_cast<std::size_t>(left_degree) * span + right_degree) *
               kMaxChannels +
           channel;
  }

  void BuildDegreeBaselines() {
    const auto span = static_cast<std::size_t>(graph_.max_line_degree()) + 1U;
    degree_baselines_.assign(span * span * kMaxChannels, 0U);
    for (const auto left_degree : graph_.degree_values()) {
      for (const auto right_degree : graph_.degree_values()) {
        for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
          std::uint32_t value = 0U;
          for (std::size_t bin = 0; bin < graph_.degree_values().size(); ++bin) {
            const auto middle_degree = graph_.degree_values()[bin];
            const auto left_color =
                FirstColor{kNonedge, middle_degree, right_degree, 0U};
            const auto right_color =
                FirstColor{kNonedge, left_degree, middle_degree, 0U};
            const auto term = MultiplyChannel(
                channel, Token(2U, channel, left_color),
                Token(3U, channel, right_color));
            const auto multiplicity = static_cast<std::uint32_t>(
                graph_.degree_counts()[bin] % kModuli[channel]);
            value = AddChannel(
                channel, value,
                MultiplyChannel(channel, multiplicity, term));
          }
          degree_baselines_[DegreeBaseIndex(left_degree, right_degree, channel)] =
              value;
        }
      }
    }
  }

  [[nodiscard]] const std::vector<Deviation>& TargetSupport(
      std::uint32_t target) const {
    const auto iterator =
        std::lower_bound(target_ids_.begin(), target_ids_.end(), target);
    if (iterator == target_ids_.end() || *iterator != target) {
      throw std::logic_error("selected-delta target support is absent");
    }
    const auto position = static_cast<std::size_t>(
        std::distance(target_ids_.begin(), iterator));
    return target_supports_[position];
  }

  [[nodiscard]] std::uint64_t EvaluateOne(std::uint32_t reference,
                                           std::uint64_t& updates) const {
    const auto edges = graph_.line_vertices();
    const auto orbit = static_cast<std::size_t>(reference / edges);
    const auto target = static_cast<std::uint32_t>(reference % edges);
    const auto representative = representatives_[orbit];
    const auto& right_support = representative_supports_[orbit];
    const auto& left_support = TargetSupport(target);
    const auto left_degree = graph_.line_degrees()[representative];
    const auto right_degree = graph_.line_degrees()[target];

    auto old_color = FirstColor{kNonedge, left_degree, right_degree, 0U};
    const auto old_position = std::lower_bound(
        right_support.begin(), right_support.end(), Deviation{target, 0U, 0U},
        ByTarget);
    if (old_position != right_support.end() && old_position->target == target) {
      old_color = {old_position->atomic, left_degree, right_degree,
                   old_position->common};
    }

    std::array<std::uint32_t, kMaxChannels> fingerprint{};
    for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
      fingerprint[channel] = AddChannel(
          channel, Token(1U, channel, old_color),
          degree_baselines_[DegreeBaseIndex(left_degree, right_degree, channel)]);
    }

    std::size_t left_index = 0U;
    std::size_t right_index = 0U;
    while (left_index < left_support.size() || right_index < right_support.size()) {
      const auto left_target =
          left_index < left_support.size()
              ? left_support[left_index].target
              : std::numeric_limits<std::uint32_t>::max();
      const auto right_target =
          right_index < right_support.size()
              ? right_support[right_index].target
              : std::numeric_limits<std::uint32_t>::max();
      const auto middle = std::min(left_target, right_target);
      const Deviation* left_deviation = nullptr;
      const Deviation* right_deviation = nullptr;
      if (left_target == middle) {
        left_deviation = &left_support[left_index++];
      }
      if (right_target == middle) {
        right_deviation = &right_support[right_index++];
      }
      const auto middle_degree = graph_.line_degrees()[middle];
      const auto baseline_left =
          FirstColor{kNonedge, middle_degree, right_degree, 0U};
      const auto baseline_right =
          FirstColor{kNonedge, left_degree, middle_degree, 0U};
      const auto actual_left =
          left_deviation == nullptr
              ? baseline_left
              : FirstColor{left_deviation->atomic, middle_degree, right_degree,
                           left_deviation->common};
      const auto actual_right =
          right_deviation == nullptr
              ? baseline_right
              : FirstColor{right_deviation->atomic, left_degree, middle_degree,
                           right_deviation->common};
      for (std::uint32_t channel = 0; channel < kMaxChannels; ++channel) {
        const auto baseline = MultiplyChannel(
            channel, Token(2U, channel, baseline_left),
            Token(3U, channel, baseline_right));
        const auto actual = MultiplyChannel(
            channel, Token(2U, channel, actual_left),
            Token(3U, channel, actual_right));
        fingerprint[channel] = AddChannel(
            channel, fingerprint[channel], SubtractChannel(channel, actual, baseline));
      }
      ++updates;
    }
    return ThirdJointKey(fingerprint);
  }

  std::vector<std::uint32_t> endpoint_storage_;
  EndpointTableView root_;
  GraphIndex graph_;
  std::vector<std::uint32_t> representatives_;
  std::vector<std::uint32_t> references_;
  std::vector<std::vector<Deviation>> representative_supports_;
  std::vector<std::uint32_t> target_ids_;
  std::vector<std::vector<Deviation>> target_supports_;
  std::vector<std::uint32_t> color_lookup_;
  std::vector<FirstColor> colors_;
  std::array<std::vector<std::uint32_t>, 3> tokens_;
  std::vector<std::uint32_t> degree_baselines_;
};

}  // namespace selected_delta
}  // namespace ilg_tower::pair_second_moment

extern "C" int ilg_pair2_selected_joint_keys(
    std::uint32_t root_vertices, const std::uint32_t* endpoints,
    std::uint64_t line_vertices, const std::uint32_t* representatives,
    std::uint32_t orbit_count, const std::uint32_t* references,
    std::uint64_t reference_count, std::uint32_t workers,
    std::uint64_t* joint_keys, std::uint64_t* metrics) {
  return Protect([&]() {
    if (line_vertices > std::numeric_limits<std::uint32_t>::max() ||
        line_vertices > std::numeric_limits<std::size_t>::max() / 2U ||
        line_vertices >
            ilg_tower::pair_second_moment::selected_delta::kMaximumLineVertices ||
        orbit_count >
            ilg_tower::pair_second_moment::selected_delta::kMaximumPointOrbits ||
        reference_count >
            ilg_tower::pair_second_moment::selected_delta::kMaximumReferences) {
      throw std::invalid_argument("selected-delta line order exceeds index bounds");
    }
    const auto reference_domain =
        static_cast<std::uint64_t>(orbit_count) * line_vertices;
    if (reference_domain >
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) +
            1U) {
      throw std::invalid_argument("selected-delta packed reference domain exceeds uint32");
    }
    if ((line_vertices != 0U && endpoints == nullptr) ||
        (orbit_count != 0U && representatives == nullptr) ||
        (reference_count != 0U && (references == nullptr || joint_keys == nullptr)) ||
        metrics == nullptr) {
      throw std::invalid_argument("selected-delta native received a null pointer");
    }
    const auto endpoint_count = static_cast<std::size_t>(2U * line_vertices);
    ilg_tower::pair_second_moment::selected_delta::Evaluator evaluator(
        root_vertices, std::span<const std::uint32_t>(endpoints, endpoint_count),
        std::span<const std::uint32_t>(representatives, orbit_count),
        std::span<const std::uint32_t>(references, reference_count));
    evaluator.Evaluate(workers, joint_keys, metrics);
  });
}
