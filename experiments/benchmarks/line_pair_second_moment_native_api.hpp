#pragma once

// Compile-ready C++20 interface for the bounded second-pair-round moment
// kernel designed in docs/PAIR354_SECOND_ROUND_DESIGN.md. This header fixes
// data widths, ownership, deterministic scheduling, and result semantics. It
// intentionally contains declarations only: no production evaluator is
// implemented or claimed yet.

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace ilg_tower::pair_second_moment {

struct EndpointTableView {
  // Sorted simple-graph endpoints [u0,v0,u1,v1,...], with u_i < v_i.
  std::uint32_t root_vertices{};
  std::span<const std::uint32_t> endpoints;

  [[nodiscard]] std::uint64_t line_vertices() const noexcept {
    return endpoints.size() / 2U;
  }
};

struct PointOrbitView {
  // labels.size() == line_vertices; representatives and weights have the
  // same length. weights sum exactly to line_vertices.
  std::span<const std::uint32_t> labels;
  std::span<const std::uint32_t> representatives;
  std::span<const std::uint64_t> weights;
};

struct MomentConfigView {
  // Channels are evaluated in this order and never concurrently. The public
  // channel index selects the matching seed fixed by the Python reference.
  std::span<const std::uint32_t> moduli;
  std::span<const std::uint32_t> moment_orders;
  std::uint32_t workers{1};
  std::uint64_t memory_cap_bytes{};
  std::uint64_t representative_row_state_cap{};
  std::uint64_t nested_deviation_update_cap{};
  std::uint64_t radius_four_target_cap{};
};

struct SparsePlan {
  std::uint64_t ordered_pair_states{};
  std::uint64_t representative_row_states{};
  std::uint64_t representative_deviation_entries{};
  std::uint64_t weighted_deviation_entries{};
  std::uint64_t nested_deviation_updates{};
  std::uint64_t weighted_nested_deviation_updates{};
  std::uint64_t radius_four_target_evaluations{};
  std::uint64_t weighted_radius_four_targets{};
  std::uint32_t line_degree_classes{};
  std::uint32_t max_deviation_support{};
  std::uint32_t max_radius_four_ball{};
  std::uint64_t input_payload_bytes{};
  std::uint64_t shared_working_payload_bytes{};
  std::uint64_t per_worker_payload_bytes{};
  std::uint64_t estimated_peak_payload_bytes{};
};

enum class Conclusion : std::uint8_t {
  // A mismatch is an exact positive certificate for literal second-round
  // pair refinement. Equal moments never select an equality conclusion.
  kDistinguished,
  kEqualPublicMomentsInconclusive,
};

struct MomentResult {
  // Row-major [channel][moment]. Every residue is smaller than its channel's
  // modulus. evaluated_representatives is a terminal completeness check.
  std::vector<std::uint32_t> residues;
  std::uint32_t channels{};
  std::uint32_t moments_per_channel{};
  std::uint32_t evaluated_representatives{};
};

using FirstColor = std::array<std::uint32_t, 4>;

// Portable token oracle. Native implementations must match
// public_signature_token in line_pair_second_round.py bit for bit.
[[nodiscard]] std::uint32_t PublicColorToken(const FirstColor& color,
                                             std::uint32_t modulus,
                                             std::uint32_t channel,
                                             std::uint32_t domain);

// Both functions validate the endpoint table and point partition before
// allocating worker state. They throw std::invalid_argument for malformed
// input and a resource-specific std::runtime_error before crossing a cap.
[[nodiscard]] SparsePlan PreflightSparseSecondRound(
    EndpointTableView root, PointOrbitView point_orbits,
    MomentConfigView config);

// Deterministic schedule:
//   channel -> fixed weighted representative ranges -> target-vector reduce.
// Each worker owns its accumulator/stamps/touched queue; immutable incidence,
// degrees, labels, orbit weights, and base tables are shared. Worker residues
// merge by increasing representative range, although modular exactness is
// independent of merge order.
[[nodiscard]] MomentResult EvaluateSparseSecondRoundMoments(
    EndpointTableView root, PointOrbitView point_orbits,
    MomentConfigView config, const SparsePlan& admitted_plan);

[[nodiscard]] Conclusion CompareMomentResults(const MomentResult& left,
                                              const MomentResult& right);

}  // namespace ilg_tower::pair_second_moment
