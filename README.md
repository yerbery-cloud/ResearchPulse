# ResearchPulse

ResearchPulse is an AI-powered research intelligence pipeline for collecting, filtering, summarizing, searching, and benchmarking academic content.

The project combines a practical research-paper workflow with local LLM inference and Efficient AI experiments, with a focus on inference efficiency, quantization, and reproducible benchmarking.

## Local streaming serving

ResearchPulse can send paper summaries to a local llama.cpp backend through a
bounded FIFO gateway. The gateway exposes streaming `/v1/chat/completions`,
separately records admission wait, and tags requests as interactive or
background. llama.cpp owns the model and performs inference.

Start the backend and gateway in separate terminals:

```bash
llama-server -m /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --alias qwen-local --host 127.0.0.1 --port 8081 -t 6 -c 4096 -np 4 -ngl 0 \
  --no-webui -sps 0
```

```bash
python -m serving.gateway --backend http://127.0.0.1:8081 --port 8080 --slots 4
```

Run the paper pipeline with local summaries. Install `feedparser` and
`requests` for the RSS collector. The gateway and benchmark use the Python
standard library.

```bash
python main.py --backend local --summary-limit 3 --search inference
python -m serving.benchmark --profile mixed --rate 1.3 --count 24 \
  --output results/serving-smoke.json
python -m unittest discover -s tests -p test_serving_baseline.py -v
```

The local backend does not require cloud credentials. The default DeepSeek
workflow only needs its own provider settings. The gateway binds to loopback.

### CPU serving baseline

On an i5-13420H with six inference threads, Qwen2.5-0.5B-Instruct
completed all **576 requests across 30 runs**. At 1.3 offered mixed requests/s,
interactive P95 time to first content increased from 4.40 to 27.61 seconds
for Q4_K_M and from 2.55 to 20.46 seconds for Q8_0, compared with the
paired foreground-only trace. The foreground papers and arrivals were
identical within each pair.

![Interactive P95 TTFT and background batch completion](benchmarks/serving/results/cpu-serving.png)

[Experiment protocol, limitations and reproduction commands](benchmarks/serving/README.md) ·
[Per-run results](benchmarks/serving/results/cpu-summary.csv) ·
[Raw per-request archive](benchmarks/serving/results/cpu-runs.json.gz)

## Admission scheduling

The gateway supports `--policy fifo`, `--policy priority` and
`--policy dynamic`. FIFO is the default. Priority normally serves the
interactive queue first and promotes aged background jobs. Dynamic applies
the same ordering and reserves more backend slots for foreground traffic after
interactive queue delay crosses a threshold. The gateway records the active
policy and background limit on each successful admission.

```bash
python -m serving.gateway --backend http://127.0.0.1:8081 --slots 4 --policy dynamic
python -m unittest discover -s tests -p 'test_scheduling.py' -v
```

The Q8_0 CPU experiment completed all 504 requests across 21 runs.
Dynamic admission reduced interactive P95 TTFT by 17–45% across the five
held-out comparisons, including the reverse-order replay. Combined goodput
fell in all five. In the burst replay, interactive priority yielded
0.169 SLO-compliant requests/s versus 0.080 under FIFO.

[Scheduling experiment, raw traces and policy interface](benchmarks/serving/SCHEDULING.md)

## Overview

ResearchPulse currently supports the following workflow:

```text
RSS / arXiv Sources
        ↓
Article Collection
        ↓
Cleaning & Deduplication
        ↓
Relevance Scoring
        ↓
SQLite Storage
        ↓
AI Summarization
        ↓
Search / Ranking
        ↓
Inference Benchmarking
```

The project also includes experiments on local LLM inference using:

- PyTorch FP32
- PyTorch Dynamic INT8
- llama.cpp
- GGUF Q8_0
- GGUF Q4_K_M

The current local model used for benchmarking is:

```text
Qwen2.5-0.5B-Instruct
```

---

## Features

### Research Pipeline

- RSS-based research article collection
- Article cleaning and deduplication
- Relevance scoring and ranking
- SQLite-based persistent storage
- Search over collected articles
- Top-article retrieval
- AI-generated paper summaries

### Cloud LLM Integration

ResearchPulse currently supports OpenAI-compatible APIs including:

- DeepSeek
- MiniMax

The system records benchmark metadata such as:

- Provider
- Model
- Precision
- Latency
- Token usage
- Cost
- Output summary
- Status

### Local LLM Inference

ResearchPulse supports local inference experiments using:

- Hugging Face Transformers
- PyTorch
- llama.cpp
- GGUF quantized models

### Quality Evaluation

The project includes experimental quality evaluation utilities for:

- Human evaluation
- Blind comparison
- LLM-as-a-judge evaluation

These components are retained as research experiments rather than the primary production pipeline.

---

## Efficient AI Benchmark

The local inference benchmark compares different inference configurations of Qwen2.5-0.5B-Instruct.

| Configuration | Runtime | Model Size | Prompt Processing | Text Generation | Quality |
|---|---|---:|---:|---:|---|
| FP32 | PyTorch | 1884.6 MiB* | — | 10.86 tok/s | Pass |
| Q8_0 | llama.cpp | 638.74 MiB | 222.11 ± 9.51 tok/s | 58.29 ± 6.25 tok/s | Pass |
| Q4_K_M | llama.cpp | 462.96 MiB | 184.91 ± 15.52 tok/s | 66.55 ± 3.00 tok/s | Pass |

\* The FP32 value represents estimated parameter memory and is not directly equivalent to GGUF file size.

### llama.cpp Benchmark Configuration

Q8_0 and Q4_K_M were benchmarked under the same configuration:

```text
CPU threads:       6
Prompt tokens:     128
Generated tokens:  100
Repetitions:       5
llama.cpp build:   b11946
```

A fixed paper summarization prompt was also used for qualitative validation.

Detailed benchmark data is available in:

```text
benchmarks/
```

---

## Experimental Findings

### PyTorch Dynamic INT8

Dynamic INT8 quantization was initially tested using PyTorch eager-mode quantization.

Although memory usage decreased, the generated summaries showed substantial semantic degradation and off-topic content.

Two variants were tested:

1. Dynamic quantization of eligible Linear layers
2. Selective quantization excluding `lm_head`

Neither produced sufficiently reliable summary quality.

The project therefore moved to:

```text
llama.cpp + GGUF
```

with Q8_0 and Q4_K_M quantization.

This produced much more stable summary quality while significantly reducing model size.

More details are available in:

```text
benchmarks/EXPERIMENT_NOTES.md
```

---

## Project Structure

```text
ResearchPulse/
├── benchmarks/
│   ├── prompts/
│   ├── results/
│   ├── scripts/
│   ├── README.md
│   └── EXPERIMENT_NOTES.md
│
├── evaluation/
│   ├── scripts/
│   ├── evaluator.py
│   ├── judge.py
│   └── analyze_quality.py
│
├── experiments/
│   └── dynamic_int8/
│
├── tests/
│
├── collector.py
├── config.py
├── database.py
├── filter.py
├── summarizer.py
├── local_summarizer.py
├── benchmark.py
├── main.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Local runtime artifacts are intentionally excluded from Git:

```text
data/
models/
results/
.env
.venv/
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yerbery-cloud/ResearchPulse.git
cd ResearchPulse
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example file:

```bash
cp .env.example .env
```

Then configure your API credentials in:

```text
.env
```

Example variables include:

```text
LLM_API_KEY
LLM_BASE_URL
LLM_MODEL

MINIMAX_API_KEY
MINIMAX_BASE_URL
MINIMAX_MODEL
```

---

## Running ResearchPulse

Run the main pipeline from the project root:

```bash
python main.py
```

This runs the default DeepSeek pipeline. The local streaming workflow is described above.

---

## Benchmark Data

Reproducible benchmark artifacts are stored in:

```text
benchmarks/results/
```

The machine-readable summary is:

```text
benchmarks/results/benchmark_summary.csv
```

The fixed summarization prompt used for qualitative comparison is stored in:

```text
benchmarks/prompts/paper_summary_prompt.txt
```

---

## Current Status

Completed:

- Research article collection
- Cleaning and deduplication
- SQLite storage
- Relevance ranking
- Cloud LLM summarization
- Benchmark result storage
- Quality evaluation experiments
- PyTorch FP32 local inference
- PyTorch Dynamic INT8 experiments
- llama.cpp Q8_0 benchmark
- llama.cpp Q4_K_M benchmark
- Local streaming gateway and mixed-workload CPU serving benchmark

In progress:

- Unified benchmark visualization
- Web dashboard
- Better local inference integration
- Search and paper exploration interface

---

## Roadmap

Planned improvements include:

- Web-based research dashboard
- Benchmark visualization
- Vector search and embeddings
- Automatic local/cloud model selection
- More reproducible inference experiments
- Better profiling for latency and memory usage

---

## Project Motivation

ResearchPulse was built as both a practical research assistant and an Efficient AI / AI Systems learning project.

The project focuses not only on calling language models, but also on understanding the systems questions behind local inference:

- How does quantization affect model size?
- How does inference runtime affect throughput?
- What is the trade-off between compression and summary quality?
- How do different deployment backends behave on CPU hardware?
- How should inference experiments be measured reproducibly?

The goal is to gradually evolve ResearchPulse from a research-paper pipeline into a small but reproducible research intelligence and inference benchmarking system.