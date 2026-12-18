#include "include/cm_cr.h"
#include "include/cm_cr_cu.h"
#include "include/ts_cr.h"
#include "include/ts_cr_cu.h"
#include "include/exact_table.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <iomanip>

// Compilación y ejecución:
// g++ -O3 -std=c++17 -Wall -Wextra test_sketches.cpp -o test_sketches && ./test_sketches

template <typename Sketch>
void run_check(const std::string& label, double b) {
    const uint32_t K = 38, d = 3;
    const size_t w = 1ULL << 15; // 32768
    Sketch sk(K, d, w, b, 42);

    assert(sk.memory_bytes() == 3ULL * w * K); // 3,735,552 bytes exactos

    // Insertar 3 perfiles: cola (f=2), medio (f=20), heavy hitter (f=5000)
    for (int i = 0; i < 2; ++i)    sk.increment(10, 0);
    for (int i = 0; i < 20; ++i)   sk.increment(20, 0);
    for (int i = 0; i < 5000; ++i) sk.increment(30, 0);

    // Verificar consistencia entre query() y query_all_topics()
    double all[K] = {};
    sk.query_all_topics(30, all);
    assert(std::abs(all[0] - sk.query(30, 0)) < 1e-12);

    auto ovf = sk.overflow_rates();
    std::cout << std::left << std::setw(18) << label
              << " mem=" << sk.memory_bytes() << " B"
              << " | Q(2)=" << std::fixed << std::setprecision(1) << std::setw(6) << sk.query(10, 0)
              << " Q(20)=" << std::setw(7) << sk.query(20, 0)
              << " Q(5000)=" << std::setw(8) << sk.query(30, 0)
              << " | lvl(2,20,5000)=("
              << sk.query_resolved_level(10, 0) << ","
              << sk.query_resolved_level(20, 0) << ","
              << sk.query_resolved_level(30, 0) << ")"
              << " | ovf0=" << std::setprecision(6) << ovf[0] << "\n";
}

int main() {
    ExactTable exact(982604, 38);
    std::cout << "Exact mem = " << exact.memory_bytes() << " B ("
              << exact.memory_bytes() / 1e6 << " MB)\n";

    run_check<CM_CR>("CM-CR (b=1.08)", 1.08);
    run_check<CM_CR_CU>("CM-CR-CU (b=1.08)", 1.08);
    run_check<TS_CR>("TS-CR (b=1.08)", 1.08);
    run_check<TS_CR_CU>("TS-CR-CU (b=1.08)", 1.08);

    run_check<CM_CR>("CM-CR (b=2.0)", 2.0);
    run_check<CM_CR_CU>("CM-CR-CU (b=2.0)", 2.0);
    run_check<TS_CR>("TS-CR (b=2.0)", 2.0);
    run_check<TS_CR_CU>("TS-CR-CU (b=2.0)", 2.0);
    return 0;
}