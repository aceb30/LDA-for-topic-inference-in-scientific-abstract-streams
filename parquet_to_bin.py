#!/usr/bin/env python3
#Ejecución:
# python3 parquet_to_bin.py --input arxiv_preprocessed.parquet --out-dir data --seed 42
"""
Convierte arxiv_preprocessed.parquet en un flujo binario secuencial (arxiv_stream.bin)
barajado de forma determinista, junto con vocab.txt y macros.txt.

Layout binario (little-endian, alineado a 4 bytes):
  Header (32 bytes):
    uint32 magic        = 0x41525856 ("ARXV")
    uint32 version      = 1
    uint32 M            = número de documentos
    uint32 V            = tamaño del vocabulario
    uint32 K            = número de macro-categorías
    uint32 seed         = semilla de barajado
    uint64 total_tokens = total de tokens en el flujo

  Por cada documento (M registros consecutivos):
    uint16 macro_id
    uint16 n_tokens
    uint32 tokens[n_tokens]
"""

import argparse
import os
import struct
import sys
import time
from array import array

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm

MAGIC = 0x41525856  # 'ARXV'
VERSION = 1
HEADER_STRUCT = struct.Struct("<IIIIIIQ")  # 6*4 + 8 = 32 bytes


def verify_binary(bin_path: str, vocab_path: str, macros_path: str) -> None:
    """Verifica la cabecera y decodifica los primeros 2 documentos."""
    with open(macros_path, "r", encoding="utf-8") as f:
        macros = [line.strip() for line in f]
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = [line.strip() for line in f]

    with open(bin_path, "rb") as f:
        magic, version, M, V, K, seed, total_tokens = HEADER_STRUCT.unpack(
            f.read(HEADER_STRUCT.size)
        )
        assert magic == MAGIC, f"Magic inválido: {hex(magic)}"
        assert version == VERSION, f"Versión inesperada: {version}"
        assert V == len(vocab), f"Discrepancia V: header={V}, vocab.txt={len(vocab)}"
        assert K == len(macros), f"Discrepancia K: header={K}, macros.txt={len(macros)}"

        print("\n[Verificación OK]")
        print(f"  M = {M:,} | V = {V:,} | K = {K} | tokens = {total_tokens:,} | seed = {seed}")
        print(f"  Tamaño binario: {os.path.getsize(bin_path) / (1024**2):.2f} MB")

        doc_hdr = struct.Struct("<HH")
        for idx in range(2):
            macro_id, n_tokens = doc_hdr.unpack(f.read(4))
            tok_ids = array("I")
            tok_ids.fromfile(f, n_tokens)
            preview = " ".join(vocab[t] for t in tok_ids[:12])
            print(f"  Doc {idx}: [{macros[macro_id]}] ({n_tokens} tokens) -> {preview} ...")


def main() -> None:
    assert sys.byteorder == "little", "Este script asume arquitectura little-endian."

    parser = argparse.ArgumentParser(description="Convierte Parquet preprocesado a flujo binario para C++.")
    parser.add_argument("--input", default="arxiv_preprocessed.parquet", help="Archivo Parquet de entrada.")
    parser.add_argument("--out-dir", default="data", help="Directorio de salida (ignorado en .gitignore).")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para barajar el flujo.")
    parser.add_argument("--batch-size", type=int, default=16_384, help="Documentos por lote de escritura.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    bin_path = os.path.join(args.out_dir, "arxiv_stream.bin")
    vocab_path = os.path.join(args.out_dir, "vocab.txt")
    macros_path = os.path.join(args.out_dir, "macros.txt")

    t0 = time.perf_counter()
    print(f"Leyendo {args.input} (solo columnas macro_category y tokens)...")
    table = pq.read_table(args.input, columns=["macro_category", "tokens"])
    n_rows = table.num_rows
    print(f"Leídos {n_rows:,} documentos en {time.perf_counter() - t0:.1f}s.")

    # Mapeo determinista de macro-categorías (orden alfabético)
    unique_macros = sorted(set(table.column("macro_category").to_pylist()))
    macro_to_id = {m: i for i, m in enumerate(unique_macros)}
    K = len(unique_macros)
    assert K <= 65535

    # Barajado determinista en memoria nativa de Arrow (simula flujo continuo mezclado)
    print(f"Barajando flujo con seed={args.seed}...")
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_rows)
    table = table.take(pa.array(perm, type=pa.int64()))
    del perm

    vocab: dict[str, int] = {}
    vocab_get = vocab.get
    total_tokens = 0
    written_docs = 0
    max_doc_len = 0

    print(f"Escribiendo {bin_path}...")
    with open(bin_path, "wb") as fout:
        # Cabecera temporal (se sobreescribe al final con V y total_tokens exactos)
        fout.write(b"\x00" * HEADER_STRUCT.size)

        pbar = tqdm(total=n_rows, unit="doc", desc="Empaquetando")
        for batch in table.to_batches(max_chunksize=args.batch_size):
            macros_col = batch.column("macro_category").to_pylist()
            tokens_col = batch.column("tokens").to_pylist()

            # Empaquetamos el lote entero en un solo buffer uint32:
            # En little-endian, (n_tokens << 16) | macro_id == struct.pack("<HH", macro_id, n_tokens)
            buf = array("I")
            buf_append = buf.append

            for macro_str, toks in zip(macros_col, tokens_col):
                n_tok = len(toks)
                if n_tok == 0:
                    continue
                if n_tok > 65535:
                    raise ValueError(f"Documento excede uint16_t: {n_tok} tokens")

                if n_tok > max_doc_len:
                    max_doc_len = n_tok

                m_id = macro_to_id[macro_str]
                buf_append((n_tok << 16) | m_id)

                for tok in toks:
                    tid = vocab_get(tok)
                    if tid is None:
                        tid = len(vocab)
                        vocab[tok] = tid
                    buf_append(tid)

                total_tokens += n_tok
                written_docs += 1

            buf.tofile(fout)
            pbar.update(len(macros_col))
        pbar.close()

        # Escribimos cabecera definitiva
        V = len(vocab)
        fout.seek(0)
        fout.write(HEADER_STRUCT.pack(MAGIC, VERSION, written_docs, V, K, args.seed, total_tokens))

    print(f"Escribiendo {vocab_path} ({V:,} palabras) y {macros_path} ({K} categorías)...")
    with open(macros_path, "w", encoding="utf-8") as f:
        f.write("\n".join(unique_macros) + "\n")

    # En Python 3.7+, dict preserva el orden de inserción (0, 1, ..., V-1)
    with open(vocab_path, "w", encoding="utf-8") as f:
        f.write("\n".join(vocab.keys()) + "\n")

    print(f"Longitud máxima de abstract: {max_doc_len} tokens.")
    print(f"Completado en {time.perf_counter() - t0:.1f}s.")

    verify_binary(bin_path, vocab_path, macros_path)


if __name__ == "__main__":
    main()