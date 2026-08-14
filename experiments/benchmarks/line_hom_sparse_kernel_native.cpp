// Prototype exact sparse block kernels for the depth-four line-hom evaluator.
//
// This file intentionally has no Python or third-party dependency.  The
// benchmark beside it compiles a temporary dylib and calls this C ABI through
// ctypes.  Production integration can keep the ABI or move the same loops into
// a conventional extension module.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

constexpr std::uint32_t kModulus = (1u << 19) - 1u;

inline std::uint32_t reduce_m19_32(std::uint32_t value) {
    value = (value & kModulus) + (value >> 19);
    value = (value & kModulus) + (value >> 19);
    return value >= kModulus ? value - kModulus : value;
}

inline std::uint32_t reduce_m19_64(std::uint64_t value) {
    value = (value & kModulus) + (value >> 19);
    value = (value & kModulus) + (value >> 19);
    value = (value & kModulus) + (value >> 19);
    value = (value & kModulus) + (value >> 19);
    auto folded = static_cast<std::uint32_t>(value);
    return folded >= kModulus ? folded - kModulus : folded;
}

inline std::uint32_t multiply_m19(std::uint32_t left, std::uint32_t right) {
    return reduce_m19_64(static_cast<std::uint64_t>(left) * right);
}

template <class Function>
void parallel_indexed_ranges(std::uint64_t size, std::uint32_t workers, Function function) {
    workers = std::max<std::uint32_t>(1, workers);
    workers = std::min<std::uint32_t>(workers, static_cast<std::uint32_t>(size));
    if (workers <= 1 || size == 0) {
        function(std::uint32_t{0}, std::uint64_t{0}, size);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    for (std::uint32_t worker = 0; worker + 1 < workers; ++worker) {
        const auto begin = size * worker / workers;
        const auto end = size * (worker + 1) / workers;
        pool.emplace_back([=, &function]() { function(worker, begin, end); });
    }
    function(workers - 1, size * (workers - 1) / workers, size);
    for (auto& thread : pool) {
        thread.join();
    }
}

template <class Function>
void parallel_ranges(std::uint64_t size, std::uint32_t workers, Function function) {
    parallel_indexed_ranges(
        size,
        workers,
        [&](std::uint32_t, std::uint64_t begin, std::uint64_t end) { function(begin, end); }
    );
}

template <std::size_t Columns>
void q_block_impl(
    const std::uint64_t* offsets,
    const std::uint32_t* neighbors,
    std::uint64_t vertices,
    const std::uint32_t* input,
    std::uint32_t* output,
    std::uint32_t workers
) {
    parallel_ranges(vertices, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (std::uint64_t vertex = begin; vertex < end; ++vertex) {
            std::array<std::uint32_t, Columns> accumulators{};
            const auto degree = static_cast<std::uint32_t>(offsets[vertex + 1] - offsets[vertex]);
            const auto* diagonal = input + vertex * Columns;
            for (std::size_t column = 0; column < Columns; ++column) {
                accumulators[column] = degree * diagonal[column];
            }
            for (auto position = offsets[vertex]; position < offsets[vertex + 1]; ++position) {
                const auto* row = input + static_cast<std::uint64_t>(neighbors[position]) * Columns;
                for (std::size_t column = 0; column < Columns; ++column) {
                    accumulators[column] += row[column];
                }
            }
            auto* destination = output + vertex * Columns;
            for (std::size_t column = 0; column < Columns; ++column) {
                destination[column] = reduce_m19_32(accumulators[column]);
            }
        }
    });
}

template <std::size_t Columns>
void incidence_block_impl(
    const std::uint64_t* offsets,
    const std::uint32_t* incident_edges,
    std::uint64_t vertices,
    const std::uint32_t* input,
    std::uint32_t* output,
    std::uint32_t workers
) {
    parallel_ranges(vertices, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (std::uint64_t vertex = begin; vertex < end; ++vertex) {
            std::array<std::uint32_t, Columns> accumulators{};
            for (auto position = offsets[vertex]; position < offsets[vertex + 1]; ++position) {
                const auto* row = input + static_cast<std::uint64_t>(incident_edges[position]) * Columns;
                for (std::size_t column = 0; column < Columns; ++column) {
                    accumulators[column] += row[column];
                }
            }
            auto* destination = output + vertex * Columns;
            for (std::size_t column = 0; column < Columns; ++column) {
                destination[column] = reduce_m19_32(accumulators[column]);
            }
        }
    });
}

template <std::size_t Columns>
void transpose_pair_impl(
    const std::uint32_t* endpoints,
    std::uint64_t edges,
    const std::uint32_t* first,
    const std::uint32_t* second,
    std::uint32_t* first_output,
    std::uint32_t* second_output,
    std::uint32_t workers
) {
    parallel_ranges(edges, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (std::uint64_t edge = begin; edge < end; ++edge) {
            const auto left = endpoints[2 * edge];
            const auto right = endpoints[2 * edge + 1];
            for (std::size_t column = 0; column < Columns; ++column) {
                auto first_sum = first[static_cast<std::uint64_t>(left) * Columns + column]
                    + first[static_cast<std::uint64_t>(right) * Columns + column];
                auto second_sum = second[static_cast<std::uint64_t>(left) * Columns + column]
                    + second[static_cast<std::uint64_t>(right) * Columns + column];
                first_output[edge * Columns + column] =
                    first_sum >= kModulus ? first_sum - kModulus : first_sum;
                second_output[edge * Columns + column] =
                    second_sum >= kModulus ? second_sum - kModulus : second_sum;
            }
        }
    });
}

template <std::size_t Columns>
void hadamard_u_impl(
    const std::uint32_t* power_two,
    const std::uint32_t* power_six,
    std::uint64_t rows,
    std::uint32_t* output,
    std::uint32_t workers
) {
    const auto cells = rows * Columns;
    parallel_ranges(cells, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (auto cell = begin; cell < end; ++cell) {
            const auto square = multiply_m19(power_six[cell], power_six[cell]);
            output[cell] = multiply_m19(power_two[cell], square);
        }
    });
}

template <std::size_t Columns>
void weighted_sums_impl(
    const std::uint32_t* factor_two,
    const std::uint32_t* factor_six,
    const std::uint32_t* diagonal,
    std::uint64_t rows,
    std::uint32_t* output,
    std::uint32_t workers
) {
    workers = std::max<std::uint32_t>(1, workers);
    workers = std::min<std::uint32_t>(workers, static_cast<std::uint32_t>(rows));
    // ``rows`` fits uint32 at the Python admission gate, so even an unreduced
    // sum of ``rows`` residues is below 2^51 and cannot overflow uint64.
    std::vector<std::array<std::uint64_t, Columns>> partials(workers);
    parallel_indexed_ranges(rows, workers, [&](std::uint32_t worker, auto begin, auto end) {
        auto& totals = partials[worker];
        for (std::uint64_t row = begin; row < end; ++row) {
            for (std::size_t column = 0; column < Columns; ++column) {
                const auto offset = row * Columns + column;
                const auto square = multiply_m19(factor_six[offset], factor_six[offset]);
                auto term = multiply_m19(factor_two[offset], square);
                term = multiply_m19(term, diagonal[column]);
                totals[column] += term;
            }
        }
    });
    std::array<std::uint64_t, Columns> totals{};
    for (const auto& partial : partials) {
        for (std::size_t column = 0; column < Columns; ++column) {
            totals[column] += partial[column];
        }
    }
    for (std::size_t column = 0; column < Columns; ++column) {
        output[column] = reduce_m19_64(totals[column]);
    }
}

template <class Function>
int dispatch_columns(std::uint32_t columns, Function&& function) {
    switch (columns) {
        case 1: function.template operator()<1>(); return 0;
        case 4: function.template operator()<4>(); return 0;
        case 8: function.template operator()<8>(); return 0;
        case 16: function.template operator()<16>(); return 0;
        default: return 1;
    }
}

}  // namespace

extern "C" {

std::uint32_t ilg_m19_modulus() {
    return kModulus;
}

int ilg_q_block_m19(
    const std::uint64_t* offsets,
    const std::uint32_t* neighbors,
    std::uint64_t vertices,
    const std::uint32_t* input,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    return dispatch_columns(columns, [&]<std::size_t Columns>() {
        q_block_impl<Columns>(offsets, neighbors, vertices, input, output, workers);
    });
}

int ilg_incidence_block_m19(
    const std::uint64_t* offsets,
    const std::uint32_t* incident_edges,
    std::uint64_t vertices,
    const std::uint32_t* input,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    return dispatch_columns(columns, [&]<std::size_t Columns>() {
        incidence_block_impl<Columns>(offsets, incident_edges, vertices, input, output, workers);
    });
}

int ilg_transpose_pair_m19(
    const std::uint32_t* endpoints,
    std::uint64_t edges,
    const std::uint32_t* first,
    const std::uint32_t* second,
    std::uint32_t* first_output,
    std::uint32_t* second_output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    return dispatch_columns(columns, [&]<std::size_t Columns>() {
        transpose_pair_impl<Columns>(
            endpoints, edges, first, second, first_output, second_output, workers
        );
    });
}

int ilg_hadamard_u_m19(
    const std::uint32_t* power_two,
    const std::uint32_t* power_six,
    std::uint64_t rows,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    return dispatch_columns(columns, [&]<std::size_t Columns>() {
        hadamard_u_impl<Columns>(power_two, power_six, rows, output, workers);
    });
}

int ilg_weighted_sums_m19(
    const std::uint32_t* factor_two,
    const std::uint32_t* factor_six,
    const std::uint32_t* diagonal,
    std::uint64_t rows,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    return dispatch_columns(columns, [&]<std::size_t Columns>() {
        weighted_sums_impl<Columns>(factor_two, factor_six, diagonal, rows, output, workers);
    });
}

}  // extern "C"
