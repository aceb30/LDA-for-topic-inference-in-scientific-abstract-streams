#pragma once

#include "sketch_common.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

class CM_CR_CU {
public:
    static constexpr uint32_t MAX_D = 16;
    static constexpr uint8_t MAX_COUNTER = 255;

    CM_CR_CU(uint32_t K, uint32_t d, size_t w, double b, uint64_t seed = 42)
        : K_(K),
          d_(d),
          w_(w),
          log2_w_(sketch_utils::exact_log2(w)),
          morris_(b),
          rng_(seed ^ 0xA5A5A5A5A5A5A5A5ULL),
          table_(static_cast<size_t>(d) * w * K, 0) {
        if (d_ == 0 || d_ > MAX_D) {
            throw std::invalid_argument("d debe estar en [1, 16]");
        }
        if (K_ == 0) {
            throw std::invalid_argument("K debe ser > 0");
        }
        uint64_t hseed = seed + 0x123456789ABCDEFULL;
        hashes_.reserve(d_);
        for (uint32_t i = 0; i < d_; ++i) {
            hashes_.emplace_back(hseed, log2_w_);
        }
    }

    // Figura 1, líneas 8-20: incr-conservative(C, x)
    inline void increment(uint32_t word_id, uint32_t topic_id) {
        uint8_t* cells[MAX_D];
        uint8_t min_val = MAX_COUNTER;

        for (uint32_t i = 0; i < d_; ++i) {
            const size_t bucket = hashes_[i](word_id);
            uint8_t* ptr = &table_[(static_cast<size_t>(i) * w_ + bucket) * K_ + topic_id];
            cells[i] = ptr;
            if (*ptr < min_val) {
                min_val = *ptr;
            }
        }

        if (min_val >= MAX_COUNTER) {
            return;
        }

        bool should_inc = false;
        if (morris_.is_base2) {
            const uint8_t lz = sketch_utils::MorrisCodec::leading_zeros_u64(rng_.next());
            should_inc = (min_val <= lz);
        } else {
            const double r = rng_.next_unit();
            should_inc = (r < morris_.inv_pow_lut[min_val]);
        }

        if (should_inc) {
            const uint8_t next_val = static_cast<uint8_t>(min_val + 1);
            for (uint32_t i = 0; i < d_; ++i) {
                if (*cells[i] == min_val) {
                    *cells[i] = next_val;
                }
            }
        }
    }

    // Consulta individual: phi(min_i C[i][h_i(v)][k])
    inline double query(uint32_t word_id, uint32_t topic_id) const {
        uint8_t min_val = MAX_COUNTER;
        for (uint32_t i = 0; i < d_; ++i) {
            const size_t bucket = hashes_[i](word_id);
            const uint8_t v = table_[(static_cast<size_t>(i) * w_ + bucket) * K_ + topic_id];
            if (v < min_val) min_val = v;
        }
        return morris_.decode(min_val);
    }

    // Consulta vectorizada para los K tópicos de una palabra (hot-loop de ESCA)
    inline void query_all_topics(uint32_t word_id, double* out) const {
        uint8_t mins_stack[256];
        std::vector<uint8_t> mins_heap;
        uint8_t* mins = mins_stack;
        if (K_ > 256) {
            mins_heap.resize(K_);
            mins = mins_heap.data();
        }

        const size_t b0 = hashes_[0](word_id);
        const uint8_t* row0 = &table_[b0 * K_];
        for (uint32_t k = 0; k < K_; ++k) {
            mins[k] = row0[k];
        }

        for (uint32_t i = 1; i < d_; ++i) {
            const size_t bi = hashes_[i](word_id);
            const uint8_t* rowi = &table_[(static_cast<size_t>(i) * w_ + bi) * K_];
            for (uint32_t k = 0; k < K_; ++k) {
                if (rowi[k] < mins[k]) mins[k] = rowi[k];
            }
        }

        for (uint32_t k = 0; k < K_; ++k) {
            out[k] = morris_.decode(mins[k]);
        }
    }

    // --- Telemetría y diagnósticos uniformes ---

    size_t memory_bytes() const {
        return table_.size() * sizeof(uint8_t);
    }

    std::vector<double> overflow_rates() const {
        std::vector<double> rates(d_, 0.0);
        const size_t level_cells = w_ * K_;
        for (uint32_t i = 0; i < d_; ++i) {
            size_t sat = 0;
            const uint8_t* base_ptr = &table_[static_cast<size_t>(i) * level_cells];
            for (size_t j = 0; j < level_cells; ++j) {
                if (base_ptr[j] == MAX_COUNTER) ++sat;
            }
            rates[i] = static_cast<double>(sat) / static_cast<double>(level_cells);
        }
        return rates;
    }

    int query_resolved_level(uint32_t word_id, uint32_t topic_id) const {
        uint8_t min_val = MAX_COUNTER;
        int best_lvl = 0;
        for (uint32_t i = 0; i < d_; ++i) {
            const size_t bucket = hashes_[i](word_id);
            const uint8_t v = table_[(static_cast<size_t>(i) * w_ + bucket) * K_ + topic_id];
            if (v < min_val) {
                min_val = v;
                best_lvl = static_cast<int>(i);
            }
        }
        return best_lvl;
    }

    void clear() {
        std::fill(table_.begin(), table_.end(), 0);
    }

    uint32_t num_topics() const { return K_; }
    uint32_t num_levels() const { return d_; }
    size_t width() const { return w_; }
    double base() const { return morris_.base; }
    std::string name() const { return "CM-CR-CU"; }

private:
    uint32_t K_;
    uint32_t d_;
    size_t w_;
    uint32_t log2_w_;
    sketch_utils::MorrisCodec morris_;
    sketch_utils::Xoshiro256SS rng_;
    std::vector<sketch_utils::MultiplyShiftHash> hashes_;
    std::vector<uint8_t> table_; // [d][w][K]
};