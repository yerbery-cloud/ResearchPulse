# Mixed-workload serving benchmark

[Admission scheduling comparison](SCHEDULING.md) uses this workload and FIFO baseline.

The benchmark pairs an interactive paper-summary workload with background summaries
from a simulated RSS refresh. The FIFO gateway admits at most four in-flight
requests. llama.cpp performs tokenization, prefill, continuous batching and decode.

## Reproduce

Run from the repository root with Python 3.11+, llama.cpp b11946
(commit `8ca4060b7`) and the Qwen2.5-0.5B-Instruct GGUF files. The suite
starts both localhost processes and shuts them down after each model.

```bash
python -m serving.suite \
  --server /path/to/llama-server \
  --weights /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --weights /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --output results/cpu-suite

python -m pip install matplotlib
python -m serving.report results/cpu-suite results/serving --plot
```

The plotting command can also rebuild the table and figure directly from the
checked-in archive.

```bash
python -m serving.report benchmarks/serving/results/cpu-runs.json.gz results/rebuilt --plot
```

For one run against an already running gateway:

```bash
python -m serving.benchmark --profile mixed --count 24 --rate 1.3 \
  --split even --seed 97 --background-burst 4 --output results/burst.json
```

Use a custom JSONL corpus with `--dataset`. Each row needs a unique `id`,
`title` and `abstract`. Omitting the split makes the whole corpus eligible.
The suite uses the repository corpus for a fixed, comparable protocol.

## Experimental design

- **Inputs.** `papers.jsonl` is a snapshot of the 62 public arXiv titles and abstracts already collected by ResearchPulse, ordered by arXiv ID. The ID resolves on `https://arxiv.org/abs/<id>`. The corpus preserves source labels and excludes local summaries, credentials and operational logs. Even and odd row indices form two disjoint 31-paper cohorts. Seeds 97 and 179 sample requests within the cohorts.
- **Closed loop.** Submit 16 interactive requests at each of 1, 4 and 8 client streams, with one outstanding request per stream.
- **Open loop.** For each cohort, replay 24 requests at 0.65, 1.3 and 2.6 offered requests/s, alternating foreground and background. At 1.3 requests/s also release background jobs in groups of four while keeping the foreground trace fixed. At 1.3 and 2.6 the paired control retains identical foreground papers and timestamps and omits the background jobs. Its actual arrival rate is half the labeled mixed-trace rate. The registered cohorts sweep rates in opposite orders.
- **Inference settings.** Cap foreground outputs at 24 tokens and background outputs at 48. Fix model family, six CPU threads, four backend slots, total context of 4096 tokens and greedy decoding. Send `cache_prompt=false` on measured requests and disable slot selection by prompt similarity. Exclude a short warm-up before each run. File names and SHA-256 fingerprints identify the exact weights in the raw artifact. The experiment includes queue drain in throughput denominators.
- **Success and latency.** A successful stream must contain visible content and end with SSE `[DONE]`. TTFT measures client send to first visible content, including gateway wait; gateway wait is measured separately. TTFT minus gateway wait still includes local transport, gateway overhead and any backend wait. TPOT divides first-to-last visible content time by reported completion tokens minus one when measurable. It is an approximation when SSE chunks and tokens differ. Dispatch lag records client start relative to schedule. The foreground SLO is scheduled arrival to first content within 2.5 seconds. The background SLO is scheduled arrival to completion within 20 seconds. Goodput counts requests meeting those targets over the whole run. Failures count against SLO attainment.
- **Batch finish.** The background finish time runs from the first scheduled background arrival to the last background response. It is reported only when all background requests finish successfully. Per-run P95 uses nearest rank. With just 12 samples in a mixed cohort it equals the maximum. The figure pools the two cohorts for each foreground P95 and shows separate cohort traces for background finish.

The snapshot spans one domain, one CPU host and two quantizations of the same
model. The arrival trace and SLO thresholds are experimental choices, and the
output caps make this a serving benchmark rather than an assessment of complete
summary quality. P99 is available for inspection but the sample size is too
small to interpret it as a stable capacity estimate.

## Results

The 2027-01-01 run on the Intel Core i5-13420H under WSL2 completed **288
requests per quantization, 576 total across 30 runs**, with no failed streams
or missing token counts. Measured requests used 248–466 prompt tokens.
Client dispatch lag stayed below 10 ms across the matrix.

| Weights | Closed-loop output tok/s at 1 / 4 / 8 streams | Interactive P95 TTFT at 1.3 rps, control → mixed | Mixed P95 gateway wait at 1.3 rps |
|---|---:|---:|---:|
| Q4_K_M | 12.10 / 12.59 / 13.47 | 4.40 s → 27.61 s | 25.94 s |
| Q8_0 | 13.60 / 16.24 / 15.54 | 2.55 s → 20.46 s | 19.27 s |

Both quantizations showed substantial queueing at 1.3 offered mixed
requests/s. In the lowest tested mixed trace, 0.65 requests/s, interactive
P95 was 10.42 s for Q4_K_M and 2.95 s for Q8_0. The lowest offered rate did
not include a paired control. The reported points therefore bracket the
tested operating conditions without establishing an exact saturation rate.
On a fresh Q4_K_M service, a separate rerun replayed the even-cohort 1.3 rps
pair. All 36 requests completed. Mixed P95 was 37.46 s versus 24.66 s in
the first even-cohort run, and paired-control P95 was 4.89 s versus 4.41 s.
The background effect persisted, with substantial variation in the mixed
tail. The first matrix ran on a shared WSL host, and tooling setup overlapped
part of the first Q4 sweep. Treat the measurements as observed ranges on this
host. These are too few runs to isolate the causes of the variation.

The older decode microbenchmark favored Q4_K_M. In these end-to-end serving
runs Q8_0 led on closed-loop output throughput at each tested concurrency.

## GuideLLM interoperability check

GuideLLM 0.9.0 completed 12 synthetic requests at each of one and four
streams against the Q4 gateway. P95 time to first output was 0.87 s and
2.32 s respectively, and output throughput was 23.44 and 31.02 tok/s.
This uses shorter synthetic inputs, GuideLLM's metric definitions, and the
backend's default prompt caching. Run it separately from the paper matrix.

```bash
guidellm run \
  --backend kind=openai_http,target=http://127.0.0.1:8080,model=qwen-local,http2=false \
  --tokenizer kind=huggingface_auto,model=/path/to/Qwen2.5-0.5B-Instruct-tokenizer \
  --data kind=synthetic_text,prompt_tokens=128,output_tokens=24 \
  --profile kind=concurrent --override profile.streams 1,4 \
  --constraint kind=max_requests,count=12 \
  --output kind=json,path=results/guidellm.json
```

The tokenizer used revision `7ae557604adf67be50417f59c2c2f167def9a775`. See
[GuideLLM run documentation](https://vllm-project.github.io/guidellm/stable/getting-started/benchmark/).

## Artifacts

- [Results by run and traffic class](results/cpu-summary.csv)
- [Per-request measurements, run configurations and environment](results/cpu-runs.json.gz)
- [Independent Q4 pair rerun](results/q4-repeat.json.gz)
- [Latency and batch completion figure](results/cpu-serving.png)
- [GuideLLM interoperability metrics](results/guidellm-q4.csv)
