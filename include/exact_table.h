#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

class ExactTable {
public:
    ExactTable(uint32_t V, uint32_t K)
        : V_(V), K_(K), table_(static_cast<size_t>(V) * K, 0) {
        if (V_ == 0 || K_ == 0) {
            throw std::invalid_argument("V y K deben ser > 0");
        }
    }

    inline void increment(uint32_t word_id, uint32_t topic_id) {
        ++table_[static_cast<size_t>(word_id) * K_ + topic_id];
    }

    inline double query(uint32_t word_id, uint32_t topic_id) const {
        return static_cast<double>(table_[static_cast<size_t>(word_id) * K_ + topic_id]);
    }

    inline uint32_t query_exact(uint32_t word_id, uint32_t topic_id) const {
        return table_[static_cast<size_t>(word_id) * K_ + topic_id];
    }

    inline void query_all_topics(uint32_t word_id, double* out) const {
        const uint32_t* row = &table_[static_cast<size_t>(word_id) * K_];
        for (uint32_t k = 0; k < K_; ++k) {
            out[k] = static_cast<double>(row[k]);
        }
    }

    size_t memory_bytes() const {
        return table_.size() * sizeof(uint32_t);
    }

    std::vector<double> overflow_rates() const {
        return {0.0};
    }

    int query_resolved_level(uint32_t, uint32_t) const {
        return 0;
    }

    void clear() {
        std::fill(table_.begin(), table_.end(), 0);
    }

    const std::vector<uint32_t>& raw() const { return table_; }
    uint32_t num_words() const { return V_; }
    uint32_t num_topics() const { return K_; }
    uint32_t num_levels() const { return 1; }
    std::string name() const { return "Exact"; }

private:
    uint32_t V_;
    uint32_t K_;
    std::vector<uint32_t> table_; // [V][K]
};