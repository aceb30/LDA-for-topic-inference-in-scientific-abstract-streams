#pragma once

#include "sketch_common.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

class TS_CR_CU {
public:
    static constexpr uint32_t NUM_LEVELS = 3;
    static constexpr uint8_t M0 = 3;    // 2^2 - 1 (marca de overflow 2-bit)
    static constexpr uint8_t M1 = 15;   // 2^4 - 1 (marca de overflow 4-bit)
    static constexpr uint8_t M2 = 255;  // 2^8 - 1 (marca de overflow 8-bit)
    static constexpr uint16_t INF_VAL = 0xFFFF;

    TS_CR_CU(uint32_t K, uint32_t d, size_t w, double b, uint64_t seed = 42)
        : K_(K),
          w_(w),
          log2_w_(sketch_utils::exact_log2(w)),
          morris_(b),
          rng_(seed ^ 0xA5A5A5A5A5A5A5A5ULL),
          level0_(w * K, 0),
          level1_(w * K, 0),
          level2_(w * K, 0) {
        if (d != NUM_LEVELS) {
            throw std::invalid_argument("TS_CR_CU requiere d == 3 para niveles de (2, 4, 8) bits");
        }
        if (K_ == 0) {
            throw std::invalid_argument("K debe ser > 0");
        }
        if (log2_w_ + 2 > 32) {
            throw std::invalid_argument("log2(w) demasiado grande para MultiplyShiftHash");
        }

        uint64_t hseed = seed + 0x123456789ABCDEFULL;
        h0_ = sketch_utils::MultiplyShiftHash(hseed, log2_w_ + 2); // w_0 = 4w
        h1_ = sketch_utils::MultiplyShiftHash(hseed, log2_w_ + 1); // w_1 = 2w
        h2_ = sketch_utils::MultiplyShiftHash(hseed, log2_w_);     // w_2 = w
    }

    // Algoritmo 2, líneas 10-26: Incr-Conservative(T, x)
    inline void increment(uint32_t word_id, uint32_t topic_id) {
        const size_t idx0 = h0_(word_id) * K_ + topic_id;
        const size_t idx1 = h1_(word_id) * K_ + topic_id;
        const size_t idx2 = h2_(word_id) * K_ + topic_id;

        const uint8_t v0 = get_l0(idx0);
        const uint8_t v1 = get_l1(idx1);
        const uint8_t v2 = level2_[idx2];

        uint16_t min_val = INF_VAL;
        if (v0 < M0 && v0 < min_val) min_val = v0;
        if (v1 < M1 && v1 < min_val) min_val = v1;
        if (v2 < M2 && v2 < min_val) min_val = v2;

        if (min_val == INF_VAL) {
            return; // Todos los niveles saturados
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
            // Línea 21: exigir v == min AND v < M_i
            if (v0 == min_val && v0 < M0) set_l0(idx0, next_val);
            if (v1 == min_val && v1 < M1) set_l1(idx1, next_val);
            if (v2 == min_val && v2 < M2) level2_[idx2] = next_val;
        }
    }

    // Algoritmo 2, líneas 27-39: Query(T, x)
    inline double query(uint32_t word_id, uint32_t topic_id) const {
        const uint8_t v0 = get_l0(h0_(word_id) * K_ + topic_id);
        const uint8_t v1 = get_l1(h1_(word_id) * K_ + topic_id);
        const uint8_t v2 = level2_[h2_(word_id) * K_ + topic_id];

        uint16_t min_val = INF_VAL;
        if (v0 < M0 && v0 < min_val) min_val = v0;
        if (v1 < M1 && v1 < min_val) min_val = v1;
        if (v2 < M2 && v2 < min_val) min_val = v2;

        if (min_val == INF_VAL) {
            return morris_.decode(M2);
        }
        return morris_.decode(static_cast<uint8_t>(min_val));
    }

    // Consulta vectorizada para los K tópicos de una palabra (hot-loop de ESCA)
    inline void query_all_topics(uint32_t word_id, double* out) const {
        const size_t base0 = h0_(word_id) * K_;
        const size_t base1 = h1_(word_id) * K_;
        const size_t base2 = h2_(word_id) * K_;

        for (uint32_t k = 0; k < K_; ++k) {
            const uint8_t v0 = get_l0(base0 + k);
            const uint8_t v1 = get_l1(base1 + k);
            const uint8_t v2 = level2_[base2 + k];

            uint16_t min_val = INF_VAL;
            if (v0 < M0 && v0 < min_val) min_val = v0;
            if (v1 < M1 && v1 < min_val) min_val = v1;
            if (v2 < M2 && v2 < min_val) min_val = v2;

            out[k] = (min_val == INF_VAL)
                ? morris_.decode(M2)
                : morris_.decode(static_cast<uint8_t>(min_val));
        }
    }

    // --- Telemetría y diagnósticos uniformes ---

    size_t memory_bytes() const {
        return (level0_.size() + level1_.size() + level2_.size()) * sizeof(uint8_t);
    }

    std::vector<double> overflow_rates() const {
        const size_t n_bytes = w_ * K_;
        size_t sat0 = 0, sat1 = 0, sat2 = 0;

        for (size_t i = 0; i < n_bytes; ++i) {
            const uint8_t b0 = level0_[i];
            if ((b0 & 0x03U) == M0) ++sat0;
            if (((b0 >> 2) & 0x03U) == M0) ++sat0;
            if (((b0 >> 4) & 0x03U) == M0) ++sat0;
            if (((b0 >> 6) & 0x03U) == M0) ++sat0;

            const uint8_t b1 = level1_[i];
            if ((b1 & 0x0FU) == M1) ++sat1;
            if ((b1 >> 4) == M1) ++sat1;

            if (level2_[i] == M2) ++sat2;
        }

        return {
            static_cast<double>(sat0) / static_cast<double>(4 * n_bytes),
            static_cast<double>(sat1) / static_cast<double>(2 * n_bytes),
            static_cast<double>(sat2) / static_cast<double>(n_bytes)
        };
    }

    int query_resolved_level(uint32_t word_id, uint32_t topic_id) const {
        const uint8_t v0 = get_l0(h0_(word_id) * K_ + topic_id);
        const uint8_t v1 = get_l1(h1_(word_id) * K_ + topic_id);
        const uint8_t v2 = level2_[h2_(word_id) * K_ + topic_id];

        uint16_t min_val = INF_VAL;
        int best_lvl = static_cast<int>(NUM_LEVELS);
        if (v0 < M0 && v0 < min_val) { min_val = v0; best_lvl = 0; }
        if (v1 < M1 && v1 < min_val) { min_val = v1; best_lvl = 1; }
        if (v2 < M2 && v2 < min_val) { min_val = v2; best_lvl = 2; }
        return best_lvl;
    }

    void clear() {
        std::fill(level0_.begin(), level0_.end(), 0);
        std::fill(level1_.begin(), level1_.end(), 0);
        std::fill(level2_.begin(), level2_.end(), 0);
    }

    uint32_t num_topics() const { return K_; }
    uint32_t num_levels() const { return NUM_LEVELS; }
    size_t width() const { return w_; }
    double base() const { return morris_.base; }
    std::string name() const { return "TS-CR-CU"; }

private:
    inline uint8_t get_l0(size_t idx) const {
        return (level0_[idx >> 2] >> ((idx & 3U) << 1)) & 0x03U;
    }

    inline void set_l0(size_t idx, uint8_t val) {
        const uint32_t shift = static_cast<uint32_t>((idx & 3U) << 1);
        uint8_t& byte = level0_[idx >> 2];
        byte = static_cast<uint8_t>((byte & ~(0x03U << shift)) | ((val & 0x03U) << shift));
    }

    inline uint8_t get_l1(size_t idx) const {
        return (level1_[idx >> 1] >> ((idx & 1U) << 2)) & 0x0FU;
    }

    inline void set_l1(size_t idx, uint8_t val) {
        const uint32_t shift = static_cast<uint32_t>((idx & 1U) << 2);
        uint8_t& byte = level1_[idx >> 1];
        byte = static_cast<uint8_t>((byte & ~(0x0FU << shift)) | ((val & 0x0FU) << shift));
    }

    uint32_t K_;
    size_t w_;
    uint32_t log2_w_;
    sketch_utils::MorrisCodec morris_;
    sketch_utils::Xoshiro256SS rng_;
    sketch_utils::MultiplyShiftHash h0_, h1_, h2_;
    std::vector<uint8_t> level0_; // 4*w*K contadores de 2 bits = w*K bytes
    std::vector<uint8_t> level1_; // 2*w*K contadores de 4 bits = w*K bytes
    std::vector<uint8_t> level2_; // 1*w*K contadores de 8 bits = w*K bytes
};