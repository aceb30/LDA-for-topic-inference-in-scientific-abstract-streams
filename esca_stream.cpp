#include "include/cm_cr.h"
#include "include/cm_cr_cu.h"
#include "include/esca_engine.h"
#include "include/exact_table.h"
#include "include/ts_cr.h"
#include "include/ts_cr_cu.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

/*
 Tests
 mkdir -p results
g++ -O3 -march=native -std=c++17 -Wall -Wextra esca_stream.cpp -o esca_stream

# Smoke test 1: Baseline Exacto (100k docs, ventanas de 25k)
./esca_stream --sketch exact --max-docs 100000 --window-size 25000 \
  --out-csv results/smoke_exact.csv --out-json results/smoke_exact.json

# Smoke test 2: TowerSketch CR+CU (b=1.08, log2(w)=15)
./esca_stream --sketch ts_cr_cu --log2-w 15 --base 1.08 --max-docs 100000 --window-size 25000 \
  --out-csv results/smoke_ts.csv --out-json results/smoke_ts.json
*/

static void print_usage(const char* prog) {
    std::cerr
        << "Uso: " << prog << " [opciones]\n"
        << "  --sketch <exact|cm_cr|cm_cr_cu|ts_cr|ts_cr_cu>  (default: cm_cr)\n"
        << "  --log2-w <int>         Ancho log2(w) en bytes/nivel (default: 15)\n"
        << "  --d <int>              Niveles del sketch (default: 3)\n"
        << "  --base <float>         Base de Morris b (default: 1.08)\n"
        << "  --alpha <float>        Prior Dirichlet theta (default: 0.1)\n"
        << "  --beta <float>         Prior Dirichlet phi (default: 0.01)\n"
        << "  --local-iters <int>    Iteraciones locales ESCA por abstract (default: 10)\n"
        << "  --window-size <int>    Documentos por ventana precuencial (default: 50000)\n"
        << "  --top-t <int>          Palabras Top-T para NPMI/TD (default: 10)\n"
        << "  --seed <uint64>        Semilla determinista (default: 42)\n"
        << "  --max-docs <int>       Límite de documentos para pruebas rápidas (0 = todos)\n"
        << "  --no-shadow            Desactiva el contador exacto sombra (mide RSS puro)\n"
        << "  --quiet                Reduce la salida por consola\n"
        << "  --stream <path>        Archivo binario (default: data/arxiv_stream.bin)\n"
        << "  --vocab <path>         Archivo vocab.txt (default: data/vocab.txt)\n"
        << "  --out-csv <path>       CSV de evolución por ventana\n"
        << "  --out-json <path>      JSON de resumen final\n";
}

int main(int argc, char** argv) {
    try {
        EscaConfig cfg;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto need_val = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("Falta valor para " + flag);
                }
                return argv[++i];
            };

            if (arg == "--sketch")           cfg.sketch_type = need_val(arg);
            else if (arg == "--log2-w")      cfg.log2_w = static_cast<uint32_t>(std::stoul(need_val(arg)));
            else if (arg == "--d")           cfg.d = static_cast<uint32_t>(std::stoul(need_val(arg)));
            else if (arg == "--base")        cfg.base = std::stod(need_val(arg));
            else if (arg == "--alpha")       cfg.alpha = std::stod(need_val(arg));
            else if (arg == "--beta")        cfg.beta = std::stod(need_val(arg));
            else if (arg == "--local-iters") cfg.local_iters = static_cast<uint32_t>(std::stoul(need_val(arg)));
            else if (arg == "--warmup-docs")  cfg.warmup_docs = static_cast<uint32_t>(std::stoul(need_val(arg)));
            else if (arg == "--warmup-iters") cfg.warmup_iters = static_cast<uint32_t>(std::stoul(need_val(arg)));
            else if (arg == "--window-size") cfg.window_size = static_cast<uint32_t>(std::stoul(need_val(arg)));
            else if (arg == "--top-t")       cfg.top_t = static_cast<uint32_t>(std::stoul(need_val(arg)));
            else if (arg == "--seed")        cfg.seed = std::stoull(need_val(arg));
            else if (arg == "--max-docs")    cfg.max_docs = static_cast<uint32_t>(std::stoul(need_val(arg)));
            else if (arg == "--stream")      cfg.stream_path = need_val(arg);
            else if (arg == "--vocab")       cfg.vocab_path = need_val(arg);
            else if (arg == "--out-csv")     cfg.out_windows_csv = need_val(arg);
            else if (arg == "--out-json")    cfg.out_summary_json = need_val(arg);
            else if (arg == "--no-shadow")   cfg.use_shadow = false;
            else if (arg == "--quiet")       cfg.quiet = true;
            else if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else {
                throw std::invalid_argument("Argumento desconocido: " + arg);
            }
        }

        // Leer cabecera para instanciar K y V antes de construir el sketch
        StreamHeader hdr{};
        {
            BinaryStreamReader probe(cfg.stream_path);
            hdr = probe.header();
        }
        const size_t w = size_t(1) << cfg.log2_w;

        if (cfg.sketch_type == "exact") {
            ExactTable table(hdr.V, hdr.K);
            run_single_pass_esca(table, cfg);
        } else if (cfg.sketch_type == "cm_cr") {
            CM_CR sk(hdr.K, cfg.d, w, cfg.base, cfg.seed);
            run_single_pass_esca(sk, cfg);
        } else if (cfg.sketch_type == "cm_cr_cu") {
            CM_CR_CU sk(hdr.K, cfg.d, w, cfg.base, cfg.seed);
            run_single_pass_esca(sk, cfg);
        } else if (cfg.sketch_type == "ts_cr") {
            TS_CR sk(hdr.K, cfg.d, w, cfg.base, cfg.seed);
            run_single_pass_esca(sk, cfg);
        } else if (cfg.sketch_type == "ts_cr_cu") {
            TS_CR_CU sk(hdr.K, cfg.d, w, cfg.base, cfg.seed);
            run_single_pass_esca(sk, cfg);
        } else {
            throw std::invalid_argument("Tipo de sketch inválido: " + cfg.sketch_type);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}