#pragma once

#include "exact_table.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

struct MemoryRSS {
    double current_mb = 0.0;
    double peak_mb = 0.0;
};

// Lee VmRSS y VmHWM desde /proc/self/status (Linux / WSL)
inline MemoryRSS read_process_rss_mb() {
    MemoryRSS rss;
    std::ifstream status("/proc/self/status");
    if (!status) return rss;

    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            rss.current_mb = kb / 1024.0;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            rss.peak_mb = kb / 1024.0;
        }
    }
    return rss;
}

// =========================================================================
// 1. Heavy Hitters (Top-T por tópico) para NPMI y Topic Diversity (TD)
// =========================================================================
class TopKTopicTracker {
public:
    TopKTopicTracker(uint32_t K, uint32_t T)
        : K_(K), T_(T), lists_(K) {
        for (auto& lst : lists_) {
            lst.reserve(T);
        }
    }

    // Mantiene T elementos únicos por tópico con costo O(T) (T=10 -> ~5 ns)
    inline void update(uint32_t topic, uint32_t word_id, double est_count) {
        auto& lst = lists_[topic];

        // Si la palabra ya está en el Top-T, actualizar su estimación en sitio
        for (auto& entry : lst) {
            if (entry.first == word_id) {
                entry.second = est_count;
                return;
            }
        }

        if (lst.size() < T_) {
            lst.emplace_back(word_id, est_count);
            return;
        }

        // Buscar el mínimo actual para decidir reemplazo
        size_t min_idx = 0;
        double min_val = lst[0].second;
        for (size_t i = 1; i < lst.size(); ++i) {
            if (lst[i].second < min_val) {
                min_val = lst[i].second;
                min_idx = i;
            }
        }

        if (est_count > min_val) {
            lst[min_idx] = {word_id, est_count};
        }
    }

    // Devuelve los K conjuntos W_k ordenados descendentemente por frecuencia estimada
    std::vector<std::vector<uint32_t>> snapshot() const {
        std::vector<std::vector<uint32_t>> out(K_);
        for (uint32_t k = 0; k < K_; ++k) {
            auto sorted = lists_[k];
            std::sort(sorted.begin(), sorted.end(),
                      [](const auto& a, const auto& b) {
                          return a.second > b.second;
                      });
            out[k].reserve(sorted.size());
            for (const auto& entry : sorted) {
                out[k].push_back(entry.first);
            }
        }
        return out;
    }

    // Topic Diversity: |U_k W_k| / (K * T)
    double compute_td(const std::vector<std::vector<uint32_t>>& snap) const {
        if (K_ == 0 || T_ == 0) return 0.0;
        std::unordered_set<uint32_t> uniq;
        uniq.reserve(static_cast<size_t>(K_) * T_);
        for (const auto& wk : snap) {
            for (uint32_t w : wk) {
                uniq.insert(w);
            }
        }
        return static_cast<double>(uniq.size()) / static_cast<double>(K_ * T_);
    }

private:
    uint32_t K_;
    uint32_t T_;
    std::vector<std::vector<std::pair<uint32_t, double>>> lists_;
};

// =========================================================================
// 2. NMI por ventana mediante matriz de contingencia K x K
// =========================================================================
class NmiWindowTracker {
public:
    explicit NmiWindowTracker(uint32_t K)
        : K_(K), total_(0), contingency_(static_cast<size_t>(K) * K, 0) {}

    inline void observe(uint16_t y_true, uint16_t y_pred) {
        if (y_true < K_ && y_pred < K_) {
            ++contingency_[static_cast<size_t>(y_true) * K_ + y_pred];
            ++total_;
        }
    }

    double compute_nmi() const {
        if (total_ == 0) return 0.0;
        const double N = static_cast<double>(total_);

        std::vector<uint64_t> row_sum(K_, 0);
        std::vector<uint64_t> col_sum(K_, 0);
        for (uint32_t c = 0; c < K_; ++c) {
            for (uint32_t k = 0; k < K_; ++k) {
                const uint64_t cnt = contingency_[static_cast<size_t>(c) * K_ + k];
                row_sum[c] += cnt;
                col_sum[k] += cnt;
            }
        }

        double h_y = 0.0;
        double h_yhat = 0.0;
        for (uint32_t i = 0; i < K_; ++i) {
            if (row_sum[i] > 0) {
                const double p = static_cast<double>(row_sum[i]) / N;
                h_y -= p * std::log(p);
            }
            if (col_sum[i] > 0) {
                const double p = static_cast<double>(col_sum[i]) / N;
                h_yhat -= p * std::log(p);
            }
        }

        double mi = 0.0;
        for (uint32_t c = 0; c < K_; ++c) {
            if (row_sum[c] == 0) continue;
            for (uint32_t k = 0; k < K_; ++k) {
                const uint64_t cnt = contingency_[static_cast<size_t>(c) * K_ + k];
                if (cnt == 0) continue;
                const double p_ck = static_cast<double>(cnt) / N;
                const double p_c = static_cast<double>(row_sum[c]) / N;
                const double p_k = static_cast<double>(col_sum[k]) / N;
                mi += p_ck * std::log(p_ck / (p_c * p_k));
            }
        }

        const double denom = h_y + h_yhat;
        if (denom <= 0.0) return 0.0;
        return std::clamp((2.0 * mi) / denom, 0.0, 1.0);
    }

    void reset() {
        std::fill(contingency_.begin(), contingency_.end(), 0);
        total_ = 0;
    }

private:
    uint32_t K_;
    uint64_t total_;
    std::vector<uint64_t> contingency_;
};

// =========================================================================
// 3. Coherencia NPMI por ventana en un solo pase (O(1) lookup por token)
// =========================================================================
class NpmiWindowTracker {
public:
    explicit NpmiWindowTracker(uint32_t V)
        : word_to_local_(V, -1), active_(false), U_(0), n_docs_(0), doc_stamp_(0) {}

    // Congela los conjuntos W_k al inicio de la ventana B_t
    void set_topics(const std::vector<std::vector<uint32_t>>& snap) {
        // Limpia solo las palabras de la ventana anterior en O(U)
        for (uint32_t w : active_words_) {
            word_to_local_[w] = -1;
        }
        active_words_.clear();
        topics_local_.clear();
        topics_local_.resize(snap.size());

        for (size_t k = 0; k < snap.size(); ++k) {
            topics_local_[k].reserve(snap[k].size());
            for (uint32_t w : snap[k]) {
                if (w >= word_to_local_.size()) continue;
                int16_t loc = word_to_local_[w];
                if (loc < 0) {
                    loc = static_cast<int16_t>(active_words_.size());
                    word_to_local_[w] = loc;
                    active_words_.push_back(w);
                }
                topics_local_[k].push_back(static_cast<uint16_t>(loc));
            }
        }

        U_ = active_words_.size();
        active_ = (U_ >= 2);
        n_docs_ = 0;
        doc_stamp_ = 0;
        df_.assign(U_, 0);
        cooc_.assign(U_ * U_, 0);
        seen_stamp_.assign(U_, 0);
        present_.reserve(U_);
    }

    inline void observe_doc(const std::vector<uint32_t>& tokens) {
        if (!active_) return;
        ++n_docs_;
        ++doc_stamp_;
        present_.clear();

        for (uint32_t w : tokens) {
            const int16_t loc = word_to_local_[w];
            if (loc >= 0) {
                const uint16_t u = static_cast<uint16_t>(loc);
                if (seen_stamp_[u] != doc_stamp_) {
                    seen_stamp_[u] = doc_stamp_;
                    present_.push_back(u);
                    ++df_[u];
                }
            }
        }

        const size_t p_sz = present_.size();
        for (size_t a = 0; a < p_sz; ++a) {
            const uint16_t ua = present_[a];
            const size_t row_a = static_cast<size_t>(ua) * U_;
            for (size_t b = a + 1; b < p_sz; ++b) {
                const uint16_t ub = present_[b];
                ++cooc_[row_a + ub];
                ++cooc_[static_cast<size_t>(ub) * U_ + ua];
            }
        }
    }

    // Devuelve true si hay tópicos válidos para evaluar (falso en ventana 0)
    bool compute_npmi(double& out_npmi) const {
        if (!active_ || n_docs_ == 0) {
            out_npmi = 0.0;
            return false;
        }

        constexpr double EPS = 1e-12;
        const double inv_docs = 1.0 / static_cast<double>(n_docs_);

        double topic_sum = 0.0;
        size_t valid_topics = 0;

        for (const auto& wk : topics_local_) {
            const size_t t_sz = wk.size();
            if (t_sz < 2) continue;

            double pair_sum = 0.0;
            size_t pair_cnt = 0;

            for (size_t i = 0; i < t_sz; ++i) {
                const uint16_t ui = wk[i];
                const double p_i = static_cast<double>(df_[ui]) * inv_docs;
                for (size_t j = i + 1; j < t_sz; ++j) {
                    const uint16_t uj = wk[j];
                    const double p_j = static_cast<double>(df_[uj]) * inv_docs;
                    const double p_ij = static_cast<double>(cooc_[static_cast<size_t>(ui) * U_ + uj]) * inv_docs;

                    double score = 0.0;
                    if (p_i > 0.0 && p_j > 0.0) {
                        const double num = std::log((p_ij + EPS) / (p_i * p_j));
                        const double den = -std::log(p_ij + EPS);
                        score = (den > 0.0) ? std::clamp(num / den, -1.0, 1.0) : 0.0;
                    }
                    pair_sum += score;
                    ++pair_cnt;
                }
            }

            if (pair_cnt > 0) {
                topic_sum += pair_sum / static_cast<double>(pair_cnt);
                ++valid_topics;
            }
        }

        if (valid_topics == 0) {
            out_npmi = 0.0;
            return false;
        }
        out_npmi = topic_sum / static_cast<double>(valid_topics);
        return true;
    }

private:
    std::vector<int16_t> word_to_local_;
    std::vector<uint32_t> active_words_;
    std::vector<std::vector<uint16_t>> topics_local_;
    bool active_;
    size_t U_;
    uint64_t n_docs_;
    uint32_t doc_stamp_;
    std::vector<uint32_t> df_;
    std::vector<uint32_t> cooc_;
    std::vector<uint32_t> seen_stamp_;
    std::vector<uint16_t> present_;
};

// =========================================================================
// 4. Telemetría de Sketches: Contador Sombra (AAE/ARE) e Inflación de Masa
// =========================================================================
struct ShadowStats {
    double aae = 0.0;
    double are = 0.0;
    uint64_t active_pairs = 0;
    double level_fracs[4] = {0.0, 0.0, 0.0, 0.0}; // lvl 0, 1, 2 y saturado (3)
};

template <typename Sketch>
ShadowStats evaluate_shadow_error(const Sketch& sketch,
                                  const ExactTable& shadow,
                                  uint32_t V,
                                  uint32_t K) {
    ShadowStats stats;
    std::vector<double> est(K, 0.0);
    double sum_aae = 0.0;
    double sum_are = 0.0;
    uint64_t lvl_cnt[4] = {0, 0, 0, 0};

    const auto& raw = shadow.raw();
    for (uint32_t v = 0; v < V; ++v) {
        const uint32_t* row = &raw[static_cast<size_t>(v) * K];
        bool has_nonzero = false;
        for (uint32_t k = 0; k < K; ++k) {
            if (row[k] != 0) {
                has_nonzero = true;
                break;
            }
        }
        if (!has_nonzero) continue;

        sketch.query_all_topics(v, est.data());
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t exact_c = row[k];
            if (exact_c == 0) continue;

            const double diff = std::abs(est[k] - static_cast<double>(exact_c));
            sum_aae += diff;
            sum_are += diff / static_cast<double>(exact_c);
            ++stats.active_pairs;

            int lvl = sketch.query_resolved_level(v, k);
            if (lvl < 0) lvl = 0;
            if (lvl > 3) lvl = 3;
            ++lvl_cnt[lvl];
        }
    }

    if (stats.active_pairs > 0) {
        const double inv = 1.0 / static_cast<double>(stats.active_pairs);
        stats.aae = sum_aae * inv;
        stats.are = sum_are * inv;
        for (int i = 0; i < 4; ++i) {
            stats.level_fracs[i] = static_cast<double>(lvl_cnt[i]) * inv;
        }
    }
    return stats;
}

// Calcula gamma[k] = (sum_v wpt_hat[v][k]) / wt[k] para normalizar PPL sobre V
template <typename Sketch>
void update_mass_inflation(const Sketch& sketch,
                           const std::vector<uint64_t>& wt,
                           uint32_t V,
                           uint32_t K,
                           std::vector<double>& gamma_out) {
    gamma_out.assign(K, 1.0);
    if constexpr (std::is_same_v<Sketch, ExactTable>) {
        return;
    } else {
        std::vector<double> sum_est(K, 0.0);
        std::vector<double> est(K, 0.0);
        for (uint32_t v = 0; v < V; ++v) {
            sketch.query_all_topics(v, est.data());
            for (uint32_t k = 0; k < K; ++k) {
                sum_est[k] += est[k];
            }
        }
        for (uint32_t k = 0; k < K; ++k) {
            if (wt[k] > 0) {
                gamma_out[k] = std::max(1.0, sum_est[k] / static_cast<double>(wt[k]));
            } else {
                gamma_out[k] = 1.0;
            }
        }
    }
}