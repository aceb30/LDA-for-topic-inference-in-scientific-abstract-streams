#pragma once

#include "exact_table.h"
#include "metrics.h"
#include "sketch_common.h"
#include "stream_reader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

struct EscaConfig {
    std::string stream_path = "data/arxiv_stream.bin";
    std::string vocab_path = "data/vocab.txt";
    std::string macros_path = "data/macros.txt";
    std::string out_windows_csv = "results/windows.csv";
    std::string out_summary_json = "results/summary.json";

    std::string sketch_type = "cm_cr"; // exact, cm_cr, cm_cr_cu, ts_cr, ts_cr_cu
    uint32_t d = 3;
    uint32_t log2_w = 15;
    double base = 1.08;

    double alpha = 0.1;
    double beta = 0.01;
    uint32_t warmup_docs = 10000;
    uint32_t warmup_iters = 25;
    uint32_t local_iters = 10;
    uint32_t window_size = 50000;
    uint32_t top_t = 10;
    uint64_t seed = 42;
    uint32_t max_docs = 0; // 0 = procesar el stream completo
    bool use_shadow = true;
    bool quiet = false;
};

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else {
            out.push_back(c);
        }
    }
    return out;
}

template <typename Sketch>
void run_single_pass_esca(Sketch& sketch, const EscaConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t_wall_start = Clock::now();

    BinaryStreamReader reader(cfg.stream_path);
    const StreamHeader hdr = reader.header();
    const uint32_t K = hdr.K;
    const uint32_t V = hdr.V;
    const uint32_t target_docs = (cfg.max_docs > 0 && cfg.max_docs < hdr.M) ? cfg.max_docs : hdr.M;

    const double k_alpha = static_cast<double>(K) * cfg.alpha;
    const double v_beta = static_cast<double>(V) * cfg.beta;

    // Contador sombra pasivo (desactivado automáticamente para el Baseline Exacto)
    constexpr bool is_exact = std::is_same_v<Sketch, ExactTable>;
    std::unique_ptr<ExactTable> shadow;
    if (!is_exact && cfg.use_shadow) {
        shadow = std::make_unique<ExactTable>(V, K);
    }

    // Estructuras de estado global en streaming
    std::vector<uint64_t> wt(K, 0);
    std::vector<double> gamma(K, 1.0); // Factor de inflación de masa para PPL normalizada
    sketch_utils::Xoshiro256SS rng(cfg.seed ^ 0x517CC1B727220A95ULL);

    // Trackers precuenciales
    TopKTopicTracker top_k_tracker(K, cfg.top_t);
    NmiWindowTracker nmi_tracker(K);
    NpmiWindowTracker npmi_tracker(V);

    uint32_t total_docs = 0;
    uint64_t total_tokens = 0;
    uint32_t warmup_docs_actual = 0;
    double warmup_time_s = 0.0;

    // =========================================================================
    // Fase 0 (opcional): Warm-Start ESCA sobre micro-lote acotado B_0 (O(1))
    // Rompe la simetría usando el propio sketch antes del régimen de un pase
    // =========================================================================
    if (cfg.warmup_docs > 0 && cfg.warmup_iters > 0) {
        const auto t_wu0 = Clock::now();
        const uint32_t wu_target = std::min(cfg.warmup_docs, target_docs);

        std::vector<std::vector<uint32_t>> wu_docs;
        wu_docs.reserve(wu_target);
        uint16_t macro_tmp = 0;
        std::vector<uint32_t> tok_tmp;

        while (wu_docs.size() < wu_target && reader.read_next(macro_tmp, tok_tmp)) {
            if (tok_tmp.empty()) continue;
            total_tokens += tok_tmp.size();
            wu_docs.push_back(std::move(tok_tmp));
            tok_tmp.clear();
        }
        warmup_docs_actual = static_cast<uint32_t>(wu_docs.size());
        total_docs += warmup_docs_actual;

        if (warmup_docs_actual > 0) {
            std::vector<double> wu_tpd_r(static_cast<size_t>(warmup_docs_actual) * K, 0.0);
            std::vector<double> wu_tpd_w(static_cast<size_t>(warmup_docs_actual) * K, 0.0);
            std::vector<uint64_t> wt_w(K, 0);
            std::vector<double> est_k(K, 0.0);
            std::vector<double> inv_den(K, 0.0);
            std::vector<double> wu_cdf(K, 0.0);

            // Inicialización aleatoria uniforme en B_0
            sketch.clear();
            std::fill(wt.begin(), wt.end(), 0);
            for (size_t m = 0; m < wu_docs.size(); ++m) {
                double* tpd_m = &wu_tpd_r[m * K];
                for (uint32_t w : wu_docs[m]) {
                    const uint32_t z = static_cast<uint32_t>(rng.next() % K);
                    sketch.increment(w, z);
                    ++wt[z];
                    tpd_m[z] += 1.0;
                }
            }

            // Doble búfer temporal del propio sketch (se destruye al cerrar este bloque)
            Sketch sketch_w = sketch;
            for (uint32_t it = 0; it < cfg.warmup_iters; ++it) {
                const bool is_last = (it + 1 == cfg.warmup_iters);
                sketch_w.clear();
                std::fill(wt_w.begin(), wt_w.end(), 0);
                std::fill(wu_tpd_w.begin(), wu_tpd_w.end(), 0.0);

                for (uint32_t k = 0; k < K; ++k) {
                    inv_den[k] = 1.0 / (static_cast<double>(wt[k]) + v_beta);
                }

                for (size_t m = 0; m < wu_docs.size(); ++m) {
                    const double* tpd_m_in = &wu_tpd_r[m * K];
                    double* tpd_m_out = &wu_tpd_w[m * K];

                    for (uint32_t w : wu_docs[m]) {
                        sketch.query_all_topics(w, est_k.data());
                        double sum = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            sum += (tpd_m_in[k] + cfg.alpha) * (est_k[k] + cfg.beta) * inv_den[k];
                            wu_cdf[k] = sum;
                        }
                        const double u = rng.next_unit() * sum;
                        uint32_t z = 0;
                        while (z + 1 < K && wu_cdf[z] < u) {
                            ++z;
                        }

                        sketch_w.increment(w, z);
                        ++wt_w[z];
                        tpd_m_out[z] += 1.0;

                        if (is_last) {
                            if (shadow) {
                                shadow->increment(w, z);
                            }
                            top_k_tracker.update(z, w, sketch_w.query(w, z));
                        }
                    }
                }

                std::swap(sketch, sketch_w);
                std::swap(wt, wt_w);
                std::swap(wu_tpd_r, wu_tpd_w);
            }

            // Calibramos gamma y fijamos los tópicos iniciales para evaluar NPMI desde la ventana 0
            update_mass_inflation(sketch, wt, V, K, gamma);
            npmi_tracker.set_topics(top_k_tracker.snapshot());
        }

        const auto t_wu1 = Clock::now();
        warmup_time_s = std::chrono::duration<double>(t_wu1 - t_wu0).count();
        if (!cfg.quiet) {
            std::cout << "[Warm-Start] B0=" << warmup_docs_actual
                      << " docs, iters=" << cfg.warmup_iters
                      << " completado en " << std::fixed << std::setprecision(2)
                      << warmup_time_s << "s\n";
        }
    }

    // Búferes locales reutilizables para el streaming (cero asignaciones por documento)
    std::vector<uint32_t> tokens;
    tokens.reserve(1024);
    std::vector<double> wpt_est;
    std::vector<double> phi_doc;
    std::vector<uint32_t> z_final;
    std::vector<double> tpd_a(K, 0.0);
    std::vector<double> tpd_b(K, 0.0);
    std::vector<double> cdf(K, 0.0);
    std::vector<double> theta_obs(K, 0.0);
    std::vector<double> inv_denom_raw(K, 0.0);
    std::vector<double> inv_denom_norm(K, 0.0);

    // Abrir CSV de salida por ventana
    std::ofstream csv(cfg.out_windows_csv);
    if (!csv) {
        throw std::runtime_error("No se pudo crear CSV de salida: " + cfg.out_windows_csv);
    }
    csv << "window_id,docs_seen,tokens_seen,ppl_norm,ppl_raw,mass_inflation,"
           "nmi,npmi,td,aae,are,active_pairs,"
           "ovf_l0,ovf_l1,ovf_l2,lvl0_frac,lvl1_frac,lvl2_frac,lvl3_frac,"
           "doc_latency_us,query_ns_op,incr_ns_op,throughput_tok_s,rss_mb\n";

    // Acumuladores por ventana y globales de streaming puro
    uint32_t win_id = 0;
    uint32_t win_docs = 0;
    uint64_t win_tokens = 0;
    uint64_t win_eval_tokens = 0;
    double win_log_lik_norm = 0.0;
    double win_log_lik_raw = 0.0;
    int64_t win_stream_ns = 0;
    int64_t win_query_ns = 0;
    int64_t win_incr_ns = 0;

    uint32_t stream_docs = 0;
    uint64_t stream_tokens = 0;
    int64_t total_stream_ns = 0;
    int64_t total_query_ns = 0;
    int64_t total_incr_ns = 0;

    // Estado de la última ventana para el JSON resumen
    double last_ppl_norm = 0.0, last_ppl_raw = 0.0, last_gamma = 1.0;
    double last_nmi = 0.0, last_npmi = 0.0, last_td = 0.0;
    bool last_has_npmi = false;
    ShadowStats last_shadow;
    std::vector<double> last_ovf(3, 0.0);
    std::vector<std::vector<uint32_t>> last_snap = top_k_tracker.snapshot();

    // Helper: ejecuta local_iters de ESCA con phi_doc congelado sobre tokens[0..len-1]
    auto run_local_esca = [&](size_t len, bool save_z) -> const std::vector<double>& {
        std::fill(tpd_a.begin(), tpd_a.end(), 0.0);
        double* tpd_r = tpd_a.data();
        double* tpd_w = tpd_b.data();

        for (uint32_t it = 0; it < cfg.local_iters; ++it) {
            std::fill(tpd_w, tpd_w + K, 0.0);
            const bool capture = save_z && (it + 1 == cfg.local_iters);

            for (size_t n = 0; n < len; ++n) {
                const double* phi_row = &phi_doc[n * K];
                double sum = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    sum += (tpd_r[k] + cfg.alpha) * phi_row[k];
                    cdf[k] = sum;
                }

                const double u = rng.next_unit() * sum;
                uint32_t z = 0;
                while (z + 1 < K && cdf[z] < u) {
                    ++z;
                }
                tpd_w[z] += 1.0;
                if (capture) {
                    z_final[n] = z;
                }
            }
            std::swap(tpd_r, tpd_w);
        }
        return (tpd_r == tpd_a.data()) ? tpd_a : tpd_b;
    };

    auto flush_window = [&]() {
        const double ppl_norm = (win_eval_tokens > 0)
            ? std::exp(-win_log_lik_norm / static_cast<double>(win_eval_tokens))
            : 0.0;
        const double ppl_raw = (win_eval_tokens > 0)
            ? std::exp(-win_log_lik_raw / static_cast<double>(win_eval_tokens))
            : 0.0;

        const double nmi = nmi_tracker.compute_nmi();
        double npmi = 0.0;
        const bool has_npmi = npmi_tracker.compute_npmi(npmi);

        last_snap = top_k_tracker.snapshot();
        const double td = top_k_tracker.compute_td(last_snap);

        ShadowStats sh;
        if constexpr (is_exact) {
            sh.level_fracs[0] = 1.0;
        } else if (shadow) {
            sh = evaluate_shadow_error(sketch, *shadow, V, K);
        }

        auto ovf = sketch.overflow_rates();
        while (ovf.size() < 3) ovf.push_back(0.0);

        update_mass_inflation(sketch, wt, V, K, gamma);
        const double mean_gamma = std::accumulate(gamma.begin(), gamma.end(), 0.0) / static_cast<double>(K);

        const double doc_lat_us = (win_docs > 0)
            ? (static_cast<double>(win_stream_ns) / 1e3) / static_cast<double>(win_docs)
            : 0.0;
        const double query_ns_op = (win_tokens > 0)
            ? static_cast<double>(win_query_ns) / static_cast<double>(win_tokens)
            : 0.0;
        const double incr_ns_op = (win_tokens > 0)
            ? static_cast<double>(win_incr_ns) / static_cast<double>(win_tokens)
            : 0.0;
        const double throughput = (win_stream_ns > 0)
            ? static_cast<double>(win_tokens) / (static_cast<double>(win_stream_ns) / 1e9)
            : 0.0;

        const MemoryRSS rss = read_process_rss_mb();

        csv << win_id << "," << total_docs << "," << total_tokens << ","
            << std::fixed << std::setprecision(4) << ppl_norm << ","
            << ppl_raw << "," << mean_gamma << ","
            << std::setprecision(6) << nmi << ",";
        if (has_npmi) {
            csv << npmi;
        } else {
            csv << "NaN";
        }
        csv << "," << td << ","
            << std::setprecision(4) << sh.aae << ","
            << std::setprecision(6) << sh.are << "," << sh.active_pairs << ","
            << ovf[0] << "," << ovf[1] << "," << ovf[2] << ","
            << sh.level_fracs[0] << "," << sh.level_fracs[1] << ","
            << sh.level_fracs[2] << "," << sh.level_fracs[3] << ","
            << std::setprecision(2) << doc_lat_us << ","
            << query_ns_op << "," << incr_ns_op << ","
            << std::setprecision(1) << throughput << ","
            << std::setprecision(2) << rss.current_mb << "\n";
        csv.flush();

        if (!cfg.quiet) {
            std::ostringstream npmi_str;
            if (has_npmi) {
                npmi_str << std::fixed << std::setprecision(4) << std::setw(7) << npmi;
            } else {
                npmi_str << "   N/A ";
            }
            std::cout << "[Win " << std::setw(2) << win_id
                      << " | docs=" << std::setw(7) << total_docs << "] "
                      << "PPL=" << std::fixed << std::setprecision(1) << std::setw(7) << ppl_norm
                      << " (raw=" << std::setw(7) << ppl_raw << ", g=" << std::setprecision(2) << mean_gamma << ")"
                      << " | NMI=" << std::setprecision(4) << nmi
                      << " | NPMI=" << npmi_str.str()
                      << " | TD=" << std::setprecision(3) << td
                      << " | ARE=" << std::setprecision(3) << sh.are
                      << " | lat=" << std::setprecision(1) << doc_lat_us << "us"
                      << " | " << std::setprecision(0) << (throughput / 1e3) << "k tok/s\n";
        }

        last_ppl_norm = ppl_norm;
        last_ppl_raw = ppl_raw;
        last_gamma = mean_gamma;
        last_nmi = nmi;
        last_npmi = npmi;
        last_has_npmi = has_npmi;
        last_td = td;
        last_shadow = sh;
        last_ovf = ovf;

        npmi_tracker.set_topics(last_snap);
        nmi_tracker.reset();
        win_docs = 0;
        win_tokens = 0;
        win_eval_tokens = 0;
        win_log_lik_norm = 0.0;
        win_log_lik_raw = 0.0;
        win_stream_ns = 0;
        win_query_ns = 0;
        win_incr_ns = 0;
        ++win_id;
    };

    // =========================================================================
    // Fase 1: Streaming estricto de un solo pase (Test-then-Train)
    // =========================================================================
    uint16_t macro_id = 0;
    while (total_docs < target_docs && reader.read_next(macro_id, tokens)) {
        const size_t n_tok = tokens.size();
        if (n_tok == 0) continue;

        if (wpt_est.size() < n_tok * K) {
            wpt_est.resize(n_tok * K);
            phi_doc.resize(n_tok * K);
        }
        if (z_final.size() < n_tok) {
            z_final.resize(n_tok);
        }

        // 1) Consulta congelada al sketch para todas las palabras del abstract
        const auto t_q0 = Clock::now();
        for (size_t n = 0; n < n_tok; ++n) {
            sketch.query_all_topics(tokens[n], &wpt_est[n * K]);
        }
        const auto t_q1 = Clock::now();
        const int64_t q_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_q1 - t_q0).count();

        for (uint32_t k = 0; k < K; ++k) {
            const double wt_k = static_cast<double>(wt[k]);
            inv_denom_raw[k] = 1.0 / (wt_k + v_beta);
            inv_denom_norm[k] = 1.0 / (gamma[k] * wt_k + v_beta);
        }
        for (size_t n = 0; n < n_tok; ++n) {
            const double* est_row = &wpt_est[n * K];
            double* phi_row = &phi_doc[n * K];
            for (uint32_t k = 0; k < K; ++k) {
                phi_row[k] = (est_row[k] + cfg.beta) * inv_denom_raw[k];
            }
        }

        // 2) Fase TEST (Precuencial, fuera del cronómetro de streaming puro)
        if (n_tok >= 2) {
            const size_t n_obs = n_tok / 2;
            const auto& tpd_obs = run_local_esca(n_obs, false);
            const double inv_obs = 1.0 / (static_cast<double>(n_obs) + k_alpha);
            for (uint32_t k = 0; k < K; ++k) {
                theta_obs[k] = (tpd_obs[k] + cfg.alpha) * inv_obs;
            }

            for (size_t n = n_obs; n < n_tok; ++n) {
                const double* phi_row = &phi_doc[n * K];
                const double* est_row = &wpt_est[n * K];
                double p_raw = 0.0;
                double p_norm = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    const double th = theta_obs[k];
                    p_raw += th * phi_row[k];
                    p_norm += th * (est_row[k] + cfg.beta) * inv_denom_norm[k];
                }
                win_log_lik_raw += std::log(std::max(p_raw, 1e-300));
                win_log_lik_norm += std::log(std::max(p_norm, 1e-300));
                ++win_eval_tokens;
            }
        }

        // 3) Fase TRAIN (Single-Pass ESCA local + Commit único en sketch)
        const auto t_tr0 = Clock::now();
        const auto& tpd_full = run_local_esca(n_tok, true);
        const auto t_inc0 = Clock::now();
        for (size_t n = 0; n < n_tok; ++n) {
            const uint32_t z = z_final[n];
            sketch.increment(tokens[n], z);
            ++wt[z];
        }
        const auto t_inc1 = Clock::now();

        const int64_t inc_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_inc1 - t_inc0).count();
        const int64_t tr_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_inc1 - t_tr0).count();
        const int64_t doc_stream_ns = q_ns + tr_ns;

        win_query_ns += q_ns;
        win_incr_ns += inc_ns;
        win_stream_ns += doc_stream_ns;
        total_query_ns += q_ns;
        total_incr_ns += inc_ns;
        total_stream_ns += doc_stream_ns;

        // 4) Telemetría post-inferencia (NMI, NPMI, Heavy Hitters y Sombra)
        uint16_t y_hat = 0;
        double best_tpd = tpd_full[0];
        for (uint32_t k = 1; k < K; ++k) {
            if (tpd_full[k] > best_tpd) {
                best_tpd = tpd_full[k];
                y_hat = static_cast<uint16_t>(k);
            }
        }
        nmi_tracker.observe(macro_id, y_hat);
        npmi_tracker.observe_doc(tokens);

        for (size_t n = 0; n < n_tok; ++n) {
            const uint32_t w = tokens[n];
            const uint32_t z = z_final[n];
            if (shadow) {
                shadow->increment(w, z);
            }
            top_k_tracker.update(z, w, sketch.query(w, z));
        }

        ++win_docs;
        ++stream_docs;
        ++total_docs;
        win_tokens += n_tok;
        stream_tokens += n_tok;
        total_tokens += n_tok;

        if (!is_exact && warmup_docs_actual == 0 && (stream_docs == 5000 || stream_docs == 20000)) {
            update_mass_inflation(sketch, wt, V, K, gamma);
        }

        if (win_docs >= cfg.window_size) {
            flush_window();
        }
    }

    if (win_docs > 0) {
        flush_window();
    }

    const auto t_wall_end = Clock::now();
    const double wall_s = std::chrono::duration<double>(t_wall_end - t_wall_start).count();
    const double stream_s = static_cast<double>(total_stream_ns) / 1e9;
    const MemoryRSS rss = read_process_rss_mb();

    const size_t wpt_bytes = sketch.memory_bytes();
    const double wpt_mb = static_cast<double>(wpt_bytes) / 1e6;
    const double exact_mb = static_cast<double>(static_cast<size_t>(V) * K * sizeof(uint32_t)) / 1e6;
    const double compression = exact_mb / std::max(wpt_mb, 1e-9);
    const size_t shadow_bytes = shadow ? shadow->memory_bytes() : 0;

    std::vector<std::string> vocab;
    try {
        vocab = load_text_lines(cfg.vocab_path);
    } catch (...) {
        vocab.clear();
    }

    // Exportar JSON de resumen final
    std::ofstream js(cfg.out_summary_json);
    if (!js) {
        throw std::runtime_error("No se pudo crear JSON de resumen: " + cfg.out_summary_json);
    }
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"config\": {\n"
       << "    \"sketch\": \"" << cfg.sketch_type << "\",\n"
       << "    \"name\": \"" << sketch.name() << "\",\n"
       << "    \"d\": " << cfg.d << ",\n"
       << "    \"log2_w\": " << cfg.log2_w << ",\n"
       << "    \"w\": " << (size_t(1) << cfg.log2_w) << ",\n"
       << "    \"base\": " << cfg.base << ",\n"
       << "    \"alpha\": " << cfg.alpha << ",\n"
       << "    \"beta\": " << cfg.beta << ",\n"
       << "    \"warmup_docs\": " << warmup_docs_actual << ",\n"
       << "    \"warmup_iters\": " << cfg.warmup_iters << ",\n"
       << "    \"local_iters\": " << cfg.local_iters << ",\n"
       << "    \"window_size\": " << cfg.window_size << ",\n"
       << "    \"top_t\": " << cfg.top_t << ",\n"
       << "    \"seed\": " << cfg.seed << ",\n"
       << "    \"shadow_enabled\": " << (shadow ? "true" : "false") << "\n"
       << "  },\n";

    js << "  \"corpus\": {\n"
       << "    \"M_processed\": " << total_docs << ",\n"
       << "    \"M_warmup\": " << warmup_docs_actual << ",\n"
       << "    \"M_stream\": " << stream_docs << ",\n"
       << "    \"V\": " << V << ",\n"
       << "    \"K\": " << K << ",\n"
       << "    \"total_tokens\": " << total_tokens << ",\n"
       << "    \"stream_tokens\": " << stream_tokens << "\n"
       << "  },\n";

    js << "  \"memory\": {\n"
       << "    \"wpt_bytes\": " << wpt_bytes << ",\n"
       << "    \"wpt_mb\": " << wpt_mb << ",\n"
       << "    \"exact_baseline_mb\": " << exact_mb << ",\n"
       << "    \"compression_ratio\": " << compression << ",\n"
       << "    \"shadow_bytes\": " << shadow_bytes << ",\n"
       << "    \"rss_current_mb\": " << rss.current_mb << ",\n"
       << "    \"rss_peak_mb\": " << rss.peak_mb << "\n"
       << "  },\n";

    const double avg_doc_us = (stream_docs > 0)
        ? (static_cast<double>(total_stream_ns) / 1e3) / static_cast<double>(stream_docs)
        : 0.0;
    const double avg_q_ns = (stream_tokens > 0)
        ? static_cast<double>(total_query_ns) / static_cast<double>(stream_tokens)
        : 0.0;
    const double avg_i_ns = (stream_tokens > 0)
        ? static_cast<double>(total_incr_ns) / static_cast<double>(stream_tokens)
        : 0.0;
    const double thr_tok = (stream_s > 0.0) ? static_cast<double>(stream_tokens) / stream_s : 0.0;
    const double thr_doc = (stream_s > 0.0) ? static_cast<double>(stream_docs) / stream_s : 0.0;

    js << "  \"performance\": {\n"
       << "    \"wall_time_s\": " << wall_s << ",\n"
       << "    \"warmup_time_s\": " << warmup_time_s << ",\n"
       << "    \"stream_time_s\": " << stream_s << ",\n"
       << "    \"doc_latency_us\": " << avg_doc_us << ",\n"
       << "    \"query_ns_per_op\": " << avg_q_ns << ",\n"
       << "    \"incr_ns_per_op\": " << avg_i_ns << ",\n"
       << "    \"throughput_tok_s\": " << thr_tok << ",\n"
       << "    \"throughput_doc_s\": " << thr_doc << "\n"
       << "  },\n";

    js << "  \"final_window\": {\n"
       << "    \"windows_total\": " << win_id << ",\n"
       << "    \"ppl_norm\": " << last_ppl_norm << ",\n"
       << "    \"ppl_raw\": " << last_ppl_raw << ",\n"
       << "    \"mass_inflation\": " << last_gamma << ",\n"
       << "    \"nmi\": " << last_nmi << ",\n"
       << "    \"npmi\": " << (last_has_npmi ? std::to_string(last_npmi) : "null") << ",\n"
       << "    \"td\": " << last_td << ",\n"
       << "    \"aae\": " << last_shadow.aae << ",\n"
       << "    \"are\": " << last_shadow.are << ",\n"
       << "    \"active_pairs\": " << last_shadow.active_pairs << ",\n"
       << "    \"overflow_rates\": [" << last_ovf[0] << ", " << last_ovf[1] << ", " << last_ovf[2] << "],\n"
       << "    \"resolved_level_fracs\": ["
       << last_shadow.level_fracs[0] << ", " << last_shadow.level_fracs[1] << ", "
       << last_shadow.level_fracs[2] << ", " << last_shadow.level_fracs[3] << "]\n"
       << "  },\n";

    js << "  \"top_words\": [\n";
    for (uint32_t k = 0; k < K; ++k) {
        js << "    {\"topic\": " << k << ", \"wt\": " << wt[k] << ", \"words\": [";
        if (k < last_snap.size()) {
            for (size_t i = 0; i < last_snap[k].size(); ++i) {
                if (i > 0) js << ", ";
                const uint32_t wid = last_snap[k][i];
                if (wid < vocab.size()) {
                    js << "\"" << json_escape(vocab[wid]) << "\"";
                } else {
                    js << "\"id_" << wid << "\"";
                }
            }
        }
        js << "]}" << (k + 1 < K ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";
    js.close();

    if (!cfg.quiet) {
        std::cout << "\n=== Resumen (" << sketch.name() << ") ===\n"
                  << "  wpt = " << std::setprecision(2) << wpt_mb << " MB ("
                  << compression << "x) | Peak RSS = " << rss.peak_mb << " MB\n"
                  << "  Wall = " << wall_s << "s (Warm-Start = " << warmup_time_s
                  << "s) | Stream puro = " << stream_s << "s ("
                  << std::setprecision(0) << (thr_tok / 1e3) << "k tok/s)\n"
                  << "  Query = " << std::setprecision(1) << avg_q_ns << " ns/op | Incr = "
                  << avg_i_ns << " ns/op\n"
                  << "  Guardado: " << cfg.out_windows_csv << " y " << cfg.out_summary_json << "\n";
    }
}