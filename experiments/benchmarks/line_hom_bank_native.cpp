// Exact native kernels for the path--Hadamard homomorphism bank.
//
// This source is deliberately standalone: the Python benchmark compiles it
// into a temporary shared library and calls the C ABI through ctypes.  The
// arithmetic is specialized to the Mersenne prime 2^19-1 used by the audited
// pair-354 modular searches, but the circuit and block widths are runtime
// parameters.  Every parallel reduction has a fixed merge order.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

constexpr std::uint32_t kModulus = (1u << 19) - 1u;
constexpr std::uint32_t kMaxColumns = 64;

inline std::uint32_t reduce_m19(std::uint64_t value) {
    // Repeated Mersenne folding is exact for every uint64 input.  Four folds
    // leave a value below 2p for p=2^19-1.
    value = (value & kModulus) + (value >> 19);
    value = (value & kModulus) + (value >> 19);
    value = (value & kModulus) + (value >> 19);
    value = (value & kModulus) + (value >> 19);
    const auto folded = static_cast<std::uint32_t>(value);
    return folded >= kModulus ? folded - kModulus : folded;
}

inline std::uint32_t multiply_m19(std::uint32_t left, std::uint32_t right) {
    return reduce_m19(static_cast<std::uint64_t>(left) * right);
}

template <class Function>
void parallel_indexed_ranges(std::uint64_t size, std::uint32_t workers, Function function) {
    if (size == 0) {
        return;
    }
    workers = std::max<std::uint32_t>(1, workers);
    if (size < workers) {
        workers = static_cast<std::uint32_t>(size);
    }
    if (workers == 1) {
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
        [&](std::uint32_t, std::uint64_t begin, std::uint64_t end) {
            function(begin, end);
        }
    );
}

void q_block_impl(
    const std::uint64_t* offsets,
    const std::uint32_t* neighbors,
    std::uint64_t vertices,
    const std::uint32_t* input,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    parallel_ranges(vertices, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (std::uint64_t vertex = begin; vertex < end; ++vertex) {
            const auto degree = offsets[vertex + 1] - offsets[vertex];
            const auto row_offset = vertex * columns;
            std::array<std::uint32_t, kMaxColumns> totals{};
            for (std::uint32_t column = 0; column < columns; ++column) {
                totals[column] = static_cast<std::uint32_t>(degree)
                    * input[row_offset + column];
            }
            for (auto position = offsets[vertex]; position < offsets[vertex + 1]; ++position) {
                const auto neighbor_offset =
                    static_cast<std::uint64_t>(neighbors[position]) * columns;
                for (std::uint32_t column = 0; column < columns; ++column) {
                    totals[column] += input[neighbor_offset + column];
                }
            }
            for (std::uint32_t column = 0; column < columns; ++column) {
                output[row_offset + column] = reduce_m19(totals[column]);
            }
        }
    });
}

void q_recurrence_impl(
    const std::uint64_t* offsets,
    const std::uint32_t* neighbors,
    std::uint64_t vertices,
    const std::uint32_t* input,
    const std::uint32_t* seed,
    std::uint32_t coefficient,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    parallel_ranges(vertices, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (std::uint64_t vertex = begin; vertex < end; ++vertex) {
            const auto degree = offsets[vertex + 1] - offsets[vertex];
            const auto row_offset = vertex * columns;
            std::array<std::uint32_t, kMaxColumns> totals{};
            for (std::uint32_t column = 0; column < columns; ++column) {
                const auto cell = row_offset + column;
                totals[column] = static_cast<std::uint32_t>(degree) * input[cell];
            }
            for (auto position = offsets[vertex]; position < offsets[vertex + 1]; ++position) {
                const auto neighbor_offset =
                    static_cast<std::uint64_t>(neighbors[position]) * columns;
                for (std::uint32_t column = 0; column < columns; ++column) {
                    totals[column] += input[neighbor_offset + column];
                }
            }
            for (std::uint32_t column = 0; column < columns; ++column) {
                const auto cell = row_offset + column;
                const auto q_value = reduce_m19(totals[column]);
                // q_value - 2*input + coefficient*seed (mod p).
                const std::uint64_t combined = static_cast<std::uint64_t>(q_value)
                    + static_cast<std::uint64_t>(coefficient) * seed[cell]
                    + 2ull * kModulus - 2ull * input[cell];
                output[cell] = reduce_m19(combined);
            }
        }
    });
}

void incidence_impl(
    const std::uint64_t* offsets,
    const std::uint32_t* incident_edges,
    std::uint64_t vertices,
    const std::uint32_t* input,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    parallel_ranges(vertices, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (std::uint64_t vertex = begin; vertex < end; ++vertex) {
            const auto row_offset = vertex * columns;
            std::array<std::uint32_t, kMaxColumns> totals{};
            for (auto position = offsets[vertex]; position < offsets[vertex + 1]; ++position) {
                const auto edge_offset =
                    static_cast<std::uint64_t>(incident_edges[position]) * columns;
                for (std::uint32_t column = 0; column < columns; ++column) {
                    totals[column] += input[edge_offset + column];
                }
            }
            for (std::uint32_t column = 0; column < columns; ++column) {
                output[row_offset + column] = reduce_m19(totals[column]);
            }
        }
    });
}

void transpose_affine_impl(
    const std::uint32_t* endpoints,
    std::uint64_t edges,
    const std::uint32_t* vertex_input,
    const std::uint32_t* edge_input,
    std::uint32_t coefficient,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    parallel_ranges(edges, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (std::uint64_t edge = begin; edge < end; ++edge) {
            const auto left = static_cast<std::uint64_t>(endpoints[2 * edge]);
            const auto right = static_cast<std::uint64_t>(endpoints[2 * edge + 1]);
            const auto edge_offset = edge * columns;
            for (std::uint32_t column = 0; column < columns; ++column) {
                std::uint64_t total = vertex_input[left * columns + column]
                    + vertex_input[right * columns + column];
                if (edge_input != nullptr) {
                    total += static_cast<std::uint64_t>(coefficient)
                        * edge_input[edge_offset + column];
                }
                output[edge_offset + column] = reduce_m19(total);
            }
        }
    });
}

void hadamard_impl(
    const std::uint32_t* left,
    const std::uint32_t* right,
    std::uint64_t cells,
    std::uint32_t* output,
    std::uint32_t workers
) {
    parallel_ranges(cells, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (auto cell = begin; cell < end; ++cell) {
            output[cell] = multiply_m19(left[cell], right[cell]);
        }
    });
}

void column_sums_impl(
    const std::uint32_t* input,
    std::uint64_t rows,
    std::uint32_t columns,
    std::uint32_t* output,
    std::uint32_t workers
) {
    if (rows == 0) {
        std::fill(output, output + columns, std::uint32_t{0});
        return;
    }
    workers = std::max<std::uint32_t>(1, workers);
    if (rows < workers) {
        workers = static_cast<std::uint32_t>(rows);
    }
    std::vector<std::vector<std::uint64_t>> partials(
        workers, std::vector<std::uint64_t>(columns, 0)
    );
    parallel_indexed_ranges(rows, workers, [&](std::uint32_t worker, auto begin, auto end) {
        auto& totals = partials[worker];
        for (std::uint64_t row = begin; row < end; ++row) {
            const auto offset = row * columns;
            for (std::uint32_t column = 0; column < columns; ++column) {
                totals[column] += input[offset + column];
            }
        }
    });
    for (std::uint32_t column = 0; column < columns; ++column) {
        std::uint64_t total = 0;
        for (std::uint32_t worker = 0; worker < workers; ++worker) {
            total += partials[worker][column];
        }
        output[column] = reduce_m19(total);
    }
}

void column_dot_sums_impl(
    const std::uint32_t* left,
    const std::uint32_t* right,
    std::uint64_t rows,
    std::uint32_t columns,
    std::uint32_t* output,
    std::uint32_t workers
) {
    if (rows == 0) {
        std::fill(output, output + columns, std::uint32_t{0});
        return;
    }
    workers = std::max<std::uint32_t>(1, workers);
    if (rows < workers) {
        workers = static_cast<std::uint32_t>(rows);
    }
    std::vector<std::vector<std::uint64_t>> partials(
        workers, std::vector<std::uint64_t>(columns, 0)
    );
    parallel_indexed_ranges(rows, workers, [&](std::uint32_t worker, auto begin, auto end) {
        auto& totals = partials[worker];
        for (std::uint64_t row = begin; row < end; ++row) {
            const auto offset = row * columns;
            for (std::uint32_t column = 0; column < columns; ++column) {
                totals[column] += multiply_m19(
                    left[offset + column], right[offset + column]
                );
            }
        }
    });
    for (std::uint32_t column = 0; column < columns; ++column) {
        std::uint64_t total = 0;
        for (std::uint32_t worker = 0; worker < workers; ++worker) {
            total += partials[worker][column];
        }
        output[column] = reduce_m19(total);
    }
}

void multiply_columns_impl(
    std::uint32_t* values,
    const std::uint32_t* factors,
    std::uint32_t columns,
    std::uint32_t workers
) {
    parallel_ranges(columns, workers, [&](std::uint64_t begin, std::uint64_t end) {
        for (auto column = begin; column < end; ++column) {
            values[column] = multiply_m19(values[column], factors[column]);
        }
    });
}

}  // namespace

extern "C" {

std::uint32_t ilg_phc_modulus() {
    return kModulus;
}

int ilg_phc_q(
    const std::uint64_t* offsets,
    const std::uint32_t* neighbors,
    std::uint64_t vertices,
    const std::uint32_t* input,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    if (columns == 0 || columns > kMaxColumns || workers == 0) return 1;
    q_block_impl(offsets, neighbors, vertices, input, output, columns, workers);
    return 0;
}

int ilg_phc_q_recurrence(
    const std::uint64_t* offsets,
    const std::uint32_t* neighbors,
    std::uint64_t vertices,
    const std::uint32_t* input,
    const std::uint32_t* seed,
    std::uint32_t coefficient,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    if (columns == 0 || columns > kMaxColumns || workers == 0 || coefficient >= kModulus) {
        return 1;
    }
    q_recurrence_impl(
        offsets, neighbors, vertices, input, seed, coefficient, output, columns, workers
    );
    return 0;
}

int ilg_phc_incidence(
    const std::uint64_t* offsets,
    const std::uint32_t* incident_edges,
    std::uint64_t vertices,
    const std::uint32_t* input,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    if (columns == 0 || columns > kMaxColumns || workers == 0) return 1;
    incidence_impl(offsets, incident_edges, vertices, input, output, columns, workers);
    return 0;
}

int ilg_phc_transpose_affine(
    const std::uint32_t* endpoints,
    std::uint64_t edges,
    const std::uint32_t* vertex_input,
    const std::uint32_t* edge_input,
    std::uint32_t coefficient,
    std::uint32_t* output,
    std::uint32_t columns,
    std::uint32_t workers
) {
    if (columns == 0 || columns > kMaxColumns || workers == 0 || coefficient >= kModulus) {
        return 1;
    }
    transpose_affine_impl(
        endpoints,
        edges,
        vertex_input,
        edge_input,
        coefficient,
        output,
        columns,
        workers
    );
    return 0;
}

int ilg_phc_hadamard(
    const std::uint32_t* left,
    const std::uint32_t* right,
    std::uint64_t cells,
    std::uint32_t* output,
    std::uint32_t workers
) {
    if (workers == 0) return 1;
    hadamard_impl(left, right, cells, output, workers);
    return 0;
}

int ilg_phc_column_sums(
    const std::uint32_t* input,
    std::uint64_t rows,
    std::uint32_t columns,
    std::uint32_t* output,
    std::uint32_t workers
) {
    if (columns == 0 || columns > kMaxColumns || workers == 0) return 1;
    column_sums_impl(input, rows, columns, output, workers);
    return 0;
}

int ilg_phc_column_dot_sums(
    const std::uint32_t* left,
    const std::uint32_t* right,
    std::uint64_t rows,
    std::uint32_t columns,
    std::uint32_t* output,
    std::uint32_t workers
) {
    if (columns == 0 || columns > kMaxColumns || workers == 0) return 1;
    column_dot_sums_impl(left, right, rows, columns, output, workers);
    return 0;
}

int ilg_phc_multiply_columns(
    std::uint32_t* values,
    const std::uint32_t* factors,
    std::uint32_t columns,
    std::uint32_t workers
) {
    if (columns == 0 || workers == 0) return 1;
    multiply_columns_impl(values, factors, columns, workers);
    return 0;
}

}  // extern "C"
