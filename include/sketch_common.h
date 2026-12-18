#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sketch_utils {

// SplitMix64 para inicializar semillas de forma determinista y sin correlación
inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// PRNG xoshiro256**: alta calidad estadística y ~1.5 ns por llamada
class Xoshiro256SS {
public:
    explicit Xoshiro256SS(uint64_t seed = 42) {
        uint64_t st = seed;
        for (int i = 0; i < 4; ++i) {
            s_[i] = splitmix64(st);
        }
    }

    inline uint64_t next() {
        const uint64_t result = rotl(s_[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    // Uniforme en [0, 1) con 53 bits de precisión (nunca devuelve 1.0)
    inline double next_unit() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }

private:
    uint64_t s_[4];

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }
};

// Función hash universal 2-independiente (Dietzfelbinger multiply-shift)
// Mapea uint32_t -> [0, 2^log2_range)
struct MultiplyShiftHash {
    uint64_t a;
    uint64_t c;
    uint32_t shift;

    MultiplyShiftHash() : a(1), c(0), shift(64) {}

    MultiplyShiftHash(uint64_t& seed_state, uint32_t log2_range) {
        if (log2_range == 0 || log2_range > 32) {
            throw std::invalid_argument("log2_range debe estar en [1, 32]");
        }
        a = splitmix64(seed_state) | 1ULL; // impar para biyección en Z_{2^64}
        c = splitmix64(seed_state);
        shift = 64 - log2_range;
    }

    inline size_t operator()(uint32_t x) const {
        return static_cast<size_t>((a * static_cast<uint64_t>(x) + c) >> shift);
    }
};

// Verifica potencia de 2 y devuelve log2(w)
inline uint32_t exact_log2(size_t w) {
    if (w == 0 || (w & (w - 1)) != 0) {
        throw std::invalid_argument("El ancho w debe ser una potencia de 2 positiva");
    }
    uint32_t p = 0;
    while ((size_t(1) << p) < w) ++p;
    return p;
}

// Tablas precalculadas para contadores aproximados de Morris (hasta 8 bits)
struct MorrisCodec {
    double base;
    bool is_base2;
    double phi_lut[256];      // phi(v) = (b^v - 1) / (b - 1)
    double inv_pow_lut[256];  // b^{-v}

    explicit MorrisCodec(double b = 1.08) : base(b), is_base2(std::abs(b - 2.0) < 1e-12) {
        if (b <= 1.0) {
            throw std::invalid_argument("La base de Morris b debe ser > 1");
        }
        phi_lut[0] = 0.0;
        inv_pow_lut[0] = 1.0;

        if (is_base2) {
            for (int v = 1; v < 256; ++v) {
                phi_lut[v] = (v < 63)
                    ? static_cast<double>((1ULL << v) - 1ULL)
                    : (std::ldexp(1.0, v) - 1.0);
                inv_pow_lut[v] = std::ldexp(1.0, -v);
            }
        } else {
            double denom = b - 1.0;
            for (int v = 1; v < 256; ++v) {
                phi_lut[v] = (std::pow(b, static_cast<double>(v)) - 1.0) / denom;
                inv_pow_lut[v] = std::pow(b, -static_cast<double>(v));
            }
        }
    }

    inline double decode(uint8_t v) const {
        return phi_lut[v];
    }

    // Para base 2: u < 2^{64-v} equivale a tener >= v ceros a la izquierda en u
    static inline uint8_t leading_zeros_u64(uint64_t u) {
        return (u == 0) ? 64 : static_cast<uint8_t>(__builtin_clzll(u));
    }
};

} // namespace sketch_utils