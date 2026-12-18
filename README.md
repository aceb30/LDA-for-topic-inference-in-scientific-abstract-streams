# Inferencia de tópicos en streams de textos científicos

Implementación y evaluación experimental de **Single-Pass ESCA** (*Exponential Stochastic Cellular Automata*) acoplado a *sketches* probabilísticos (**Count-Min** y **TowerSketch** con contadores aproximados de Morris y *Conservative Update*) para el modelado continuo de tópicos (LDA) sobre el flujo de *abstracts* de arXiv.

## Estructura del repositorio

```text
.
├── esca_stream.cpp          # Punto de entrada CLI del motor en C++17
├── include/                 # Implementación de ESCA, ExactTable, CM y TowerSketch
│   ├── esca_engine.h
│   ├── exact_table.h
│   ├── cm_cr.h / cm_cr_cu.h
│   └── ts_cr.h / ts_cr_cu.h
├── preprocess.py            # Descarga de arXiv, limpieza léxica y exportación a binario
├── experiments.ipynb        # Orquestador de las 25 configuraciones, benchmark RSS y gráficos
├── data/                    # Generado por el preprocesamiento (arxiv_stream.bin, vocab.txt)
└── results/                 # Salidas CSV/JSON, tabla LaTeX y figuras
```

---

## Requisitos

* **Compilador C++17:** `g++` (probado en Linux/WSL con `-O3 -march=native`).
* **Python 3.10+** con las dependencias de preprocesamiento y análisis:

```bash
pip install datasets nltk numpy pandas matplotlib seaborn scipy jupyter
```

---

## 1. Descarga y preprocesamiento de datos

El script de preprocesamiento descarga el dataset `gfissore/arxiv-abstracts-2021` desde Hugging Face ($1{,}999{,}486$ registros), limpia *stopwords* estándar (`NLTK`) y académicas, lematiza preservando términos con guion, baraja determinísticamente el flujo (`seed=42`) y genera el archivo binario plano utilizado por el motor en C++.

```bash
mkdir -p data results
python3 preprocess.py
```

**Salidas esperadas en `data/`:**
* `data/arxiv_stream.bin` ($\sim 582{,}8\text{ MB}$): flujo binario con $M = 1{,}988{,}918$ *abstracts* ($\ge 10$ tokens), $150{,}794{,}598$ tokens y $K = 38$ macro-categorías primarias.
* `data/vocab.txt`: vocabulario único de $V = 982{,}604$ términos.

---

## 2. Compilación del motor (`esca_stream`)

```bash
g++ -O3 -march=native -std=c++17 -Wall -Wextra esca_stream.cpp -o esca_stream
```

Para ver todas las opciones disponibles:

```bash
./esca_stream --help
```

---

## 3. Pruebas rápidas (*Smoke Tests*)

Antes de lanzar la grilla completa sobre los $1{,}99\text{M}$ de documentos, se pueden ejecutar pruebas rápidas sobre $110{,}000$ documentos ($10{,}000$ de *Warm-Start* en $B_0$ + $100{,}000$ en régimen estricto de un solo pase):

### Baseline Exacto
```bash
./esca_stream --sketch exact \
  --max-docs 110000 --window-size 25000 \
  --warmup-docs 10000 --warmup-iters 25 \
  --out-csv results/smoke_exact.csv \
  --out-json results/smoke_exact.json
```

### Count-Min CR+CU (ganador de Pareto: $b = 1{,}08$, $\log_2 w = 16$, $7{,}47\text{ MB}$)
```bash
./esca_stream --sketch cm_cr_cu --log2-w 16 --base 1.08 \
  --max-docs 110000 --window-size 25000 \
  --warmup-docs 10000 --warmup-iters 25 \
  --out-csv results/smoke_cm.csv \
  --out-json results/smoke_cm.json
```

### TowerSketch CR+CU ($b = 1{,}08$, $\log_2 w = 15$, $3{,}74\text{ MB}$)
```bash
./esca_stream --sketch ts_cr_cu --log2-w 15 --base 1.08 \
  --max-docs 110000 --window-size 25000 \
  --warmup-docs 10000 --warmup-iters 25 \
  --out-csv results/smoke_ts.csv \
  --out-json results/smoke_ts.json
```

*(Nota: Se puede agregar `--no-shadow` para desactivar el contador exacto sombra y medir el **Peak RSS** puro del proceso.)*

---

## 4. Reproducción de la grilla completa (25 configuraciones)

La evaluación factorial completa (1 *Baseline Exacto* + 24 configuraciones de *sketches* cruzando arquitectura `cm`/`ts`, actualización `cr`/`cr_cu`, base $b \in \{1{,}08,\, 2{,}0\}$ y ancho $\log_2 w \in \{15, 16, 17\}$) se orquesta desde `experiments.ipynb`:

```bash
jupyter notebook experiments.ipynb
```

El notebook ejecuta automáticamente:
1. **Celda 1:** Verificación/compilación del binario y definición de la grilla de 25 configuraciones.
2. **Celda 2A:** Corrida completa sobre los $1{,}988{,}918$ documentos en paralelo (`MAX_WORKERS = 4`, resumible con `SKIP_EXISTING = True`).
3. **Celda 2B:** Benchmark secuencial aislado (`--no-shadow`, $110{,}000$ documentos) para medir *Peak RSS*, latencia y *throughput* sin contención de caché.
4. **Celdas 3–7:** Generación de la tabla maestra (`results/grid/master_summary.csv` y `tabla_maestra.tex`), correlaciones, inspección cualitativa de tópicos y exportación de todas las figuras en `results/figures/` (PNG y PDF).

---

## Principales argumentos CLI

| Argumento | Descripción | Valor por defecto |
|---|---|---|
| `--sketch` | `exact`, `cm_cr`, `cm_cr_cu`, `ts_cr`, `ts_cr_cu` | `cm_cr` |
| `--log2-w` | Ancho $\log_2(w)$ en bytes por nivel | `15` |
| `--d` | Número de niveles del *sketch* | `3` |
| `--base` | Base $b$ de los contadores de Morris | `1.08` |
| `--alpha` / `--beta` | Priors de Dirichlet ($\theta$ y $\phi$) | `0.1` / `0.01` |
| `--warmup-docs` / `--warmup-iters` | Tamaño de $B_0$ e iteraciones de *Warm-Start* | `10000` / `25` |
| `--window-size` | Documentos por ventana precuencial | `50000` |
| `--max-docs` | Límite de documentos (`0` = corpus completo) | `0` |
| `--no-shadow` | Desactiva la tabla sombra para medir RSS puro | *(activo)* |
