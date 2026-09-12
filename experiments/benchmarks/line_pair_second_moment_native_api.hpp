#pragma once

// Compile-ready C++20 interface for the bounded second-pair-round moment
// kernel designed in docs/PAIR354_SECOND_ROUND_DESIGN.md. This header fixes
// data widths, ownership, deterministic scheduling, and result semantics.
// The production implementation is line_pair_second_moment_native.cpp.

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace ilg_tower::pair_second_moment {

struct EndpointTableView {
  // Sorted simple-graph endpoints [u0,v0,u1,v1,...], with u_i < v_i.
  std::uint32_t root_vertices{};
  std::span<const std::uint32_t> endpoints;
  // Recomputed by the validated Python loader over the canonical endpoint
  // table immediately before every native call.
  std::array<std::uint8_t, 32> sha256{};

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
  // Canonical native-payload digest over labels/representatives/weights,
  // recomputed by the loader rather than copied from artifact metadata.
  std::array<std::uint8_t, 32> sha256{};
};

struct MomentConfigView {
  // The evaluator accepts either the first channel or the complete fixed
  // three-channel prefix. Support traversal is shared across active channels.
  std::span<const std::uint32_t> moduli;
  std::span<const std::uint32_t> moment_orders;
  std::uint32_t workers{1};
  std::uint64_t memory_cap_bytes{};
  std::uint64_t representative_row_state_cap{};
  std::uint64_t nested_deviation_update_cap{};
  std::uint64_t radius_four_target_cap{};
  std::uint32_t token_map_version{1};
  std::array<std::uint8_t, 32> config_sha256{};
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
  std::uint32_t root_vertices{};
  std::uint64_t line_vertices{};
  std::uint32_t point_orbits{};
  std::array<std::uint8_t, 32> endpoint_sha256{};
  std::array<std::uint8_t, 32> orbit_sha256{};
  std::array<std::uint8_t, 32> config_sha256{};
};

enum class Conclusion : std::uint8_t {
  // A mismatch is an exact positive certificate for literal second-round
  // pair refinement. Equal screens never select an equality conclusion.
  kDistinguished,
  kEqualPublicScreensInconclusive,
};

struct MomentResult {
  // Row-major [channel][moment]. Every residue is smaller than its channel's
  // modulus. evaluated_representatives is a terminal completeness check.
  std::vector<std::uint32_t> residues;
  // Canonical point-orbit order and unweighted row moments.  The latter is
  // row-major [point_orbit][channel][moment] and permits an independent exact
  // recomputation of every weighted aggregate from the bound orbit sizes.
  std::vector<std::uint32_t> representative_ids;
  std::vector<std::uint32_t> representative_residues;
  // Exact dense histogram of the first-channel fingerprint.  Index is the
  // residue modulo 524,287 and counts sum to line_vertices squared.
  std::vector<std::uint64_t> first_channel_histogram;
  std::uint64_t line_vertices{};
  std::vector<std::uint32_t> moduli;
  std::vector<std::uint32_t> moment_orders;
  std::uint32_t token_map_version{};
  std::array<std::uint8_t, 32> config_sha256{};
  std::uint32_t channels{};
  std::uint32_t moments_per_channel{};
  std::uint32_t point_orbits{};
  std::uint32_t evaluated_representatives{};
  // Number of unique target replacements actually made after orbit-baseline
  // aggregation. This is bounded by the preflight radius-four total.
  std::uint64_t evaluated_target_replacements{};
  // Three full-width public SplitMix sums over the complete three-channel
  // second-round fingerprint key. Populated only by the opt-in third-screen
  // path; mismatch is a sound second-round histogram certificate.
  std::array<std::uint64_t, 3> joint_histogram_sketch{};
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

// Deterministic schedule: fixed weighted representative ranges, one shared
// support traversal across active channels, orbit-baseline aggregation, and
// generation-stamped target replacement. Each worker owns corrections,
// independent support/replacement stamps, a touched queue, and a channel-one
// histogram. Worker outputs merge in increasing range order, although exact
// modular arithmetic is independent of merge order.
[[nodiscard]] MomentResult EvaluateSparseSecondRoundMoments(
    EndpointTableView root, PointOrbitView point_orbits,
    MomentConfigView config, const SparsePlan& admitted_plan);

[[nodiscard]] Conclusion CompareMomentResults(const MomentResult& left,
                                              const MomentResult& right);
// Different carrier orders distinguish immediately.  Equal carrier orders
// are comparable only under identical modulus/order/token/config bindings;
// incompatible arithmetic configurations are rejected.

}  // namespace ilg_tower::pair_second_moment
