#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct StreamHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t M;
    uint32_t V;
    uint32_t K;
    uint32_t seed;
    uint64_t total_tokens;
};

static_assert(sizeof(StreamHeader) == 32, "StreamHeader debe ocupar exactamente 32 bytes");

class BinaryStreamReader {
public:
    static constexpr uint32_t EXPECTED_MAGIC = 0x41525856U; // "ARXV"
    static constexpr uint32_t EXPECTED_VERSION = 1U;

    explicit BinaryStreamReader(const std::string& path)
        : io_buf_(4 * 1024 * 1024), docs_read_(0) {
        file_.rdbuf()->pubsetbuf(io_buf_.data(), static_cast<std::streamsize>(io_buf_.size()));
        file_.open(path, std::ios::binary);
        if (!file_) {
            throw std::runtime_error("No se pudo abrir el stream binario: " + path);
        }

        file_.read(reinterpret_cast<char*>(&header_), sizeof(StreamHeader));
        if (!file_) {
            throw std::runtime_error("Error leyendo la cabecera de " + path);
        }
        if (header_.magic != EXPECTED_MAGIC || header_.version != EXPECTED_VERSION) {
            throw std::runtime_error("Cabecera inválida o versión incompatible en " + path);
        }
    }

    bool read_next(uint16_t& macro_id, std::vector<uint32_t>& tokens) {
        if (docs_read_ >= header_.M) {
            return false;
        }
        uint16_t doc_hdr[2] = {0, 0};
        file_.read(reinterpret_cast<char*>(doc_hdr), sizeof(doc_hdr));
        if (!file_) {
            return false;
        }
        macro_id = doc_hdr[0];
        const uint16_t n_tokens = doc_hdr[1];
        tokens.resize(n_tokens);
        if (n_tokens > 0) {
            file_.read(reinterpret_cast<char*>(tokens.data()),
                       static_cast<std::streamsize>(n_tokens * sizeof(uint32_t)));
            if (!file_) {
                throw std::runtime_error("Fin de archivo inesperado al leer tokens");
            }
        }
        ++docs_read_;
        return true;
    }

    const StreamHeader& header() const { return header_; }
    uint32_t docs_read() const { return docs_read_; }

private:
    std::vector<char> io_buf_;
    std::ifstream file_;
    StreamHeader header_{};
    uint32_t docs_read_;
};

inline std::vector<std::string> load_text_lines(const std::string& path) {
    std::vector<std::string> lines;
    if (path.empty()) return lines;
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("No se pudo abrir archivo de texto: " + path);
    }
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(std::move(line));
    }
    return lines;
}