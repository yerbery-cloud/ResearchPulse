# Admission scheduling experiment

The gateway controls which request enters llama.cpp next. A dispatched stream
keeps its slot until completion. Every policy keeps FIFO order within each
request class and uses the same bounded queue and timeout.

| Policy | Admission rule |
|---|---|
| `fifo` | Choose the oldest queued request across both classes. |
| `priority` | Choose interactive work first. An eligible background head takes precedence after eight seconds of queueing. A job still needs a free slot. |
| `dynamic` | Apply the priority rule and cap in-flight background work. With four slots, allow up to three background streams in a quiet period and up to two when the oldest foreground request has waited at least 250 ms or a recent foreground admission reached that wait within two seconds. The controller keeps the latest 16 foreground admissions. Aged background work still respects the cap. A lower cap applies to future admissions; existing streams finish normally. |

## Reproduce the comparison

Use Python 3.11+, the stage-one llama.cpp build `b11946` and the
Qwen2.5-0.5B-Instruct Q8_0 GGUF. Run from the repository root. Both phases
start their own backend. Each replay starts a fresh gateway, uses the same
excluded warm-up request, and disables prompt caching. llama.cpp stays loaded
between policy trials in a phase. The held-out runner checks that the model
fingerprint, runtime and source hashes match the finished development run.

```bash
python -m serving.scheduling_suite --phase development \
  --server /path/to/llama-server --weights /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --output results/scheduling

python -m serving.scheduling_suite --phase heldout \
  --server /path/to/llama-server --weights /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --output results/scheduling

python -m pip install "matplotlib>=3.7"
python -m serving.scheduling_report results/scheduling results/scheduling-report --plot
```

Each replay has 12 interactive requests capped at 24 output tokens and 12
background requests capped at 48. The development phase uses the even papers
and seed 97 at 1.3 offered requests/s in steady and burst modes. The held-out
phase uses the odd papers and seed 179 at 0.65, 1.3 and 2.6 offered requests/s,
plus the 1.3 background burst. The protocol repeats the 1.3 steady trace in
reverse policy order to check variation. The policies share paper IDs, classes,
scheduled arrival times, generation settings and SLOs within each comparison.
The two paper groups are disjoint for this scheduling experiment. Both groups
have published FIFO observations from stage one. The holdout is for policy
evaluation within this experiment.

P95 TTFT uses nearest-rank client time to first visible content on completed
interactive requests and includes gateway wait. A 12-request P95 is the
largest observation, so the exact repeat matters. Background batch time runs
from the first scheduled background arrival to the last background completion
and is available when all background requests succeed. Goodput adds
interactive requests reaching first content within **2.5 s** and background
requests completing within **20 s**, measured from scheduled arrival, then
divides by elapsed wall time through queue drain. Failures contribute zero to
the numerator. The CSV also records the foreground and background SLO counts
and goodput separately.

## Measured results

All **504 requests** finished on one i5-13420H WSL2 host using Q8_0 at six
inference threads. This includes six development runs and 15 held-out runs.
The two phases replayed 24 different papers each. The policy configurations
and measured code were frozen before held-out runs.

| Held-out 1.3 rps | Policy | Interactive P95 TTFT | Background batch time | Combined goodput |
|---|---|---:|---:|---:|
| First pass | FIFO | 27.12 s | 46.21 s | 0.130 req/s |
| First pass | Interactive priority | 34.40 s | 45.38 s | 0.039 req/s |
| First pass | Dynamic | 16.33 s | 48.18 s | 0.062 req/s |
| Reverse-order replay | FIFO | 28.07 s | 47.21 s | 0.127 req/s |
| Reverse-order replay | Interactive priority | 32.84 s | 41.86 s | 0.103 req/s |
| Reverse-order replay | Dynamic | 17.95 s | 50.83 s | 0.039 req/s |

![Held-out policy comparison](scheduling-results/scheduling-heldout.png)

Dynamic cut interactive P95 by 17–45% relative to FIFO across the five
held-out comparisons and recorded both background caps. It increased batch
time and lowered combined goodput in all five. In the 1.3 rps pair and its
repeat, none of the interactive requests met the 2.5 s target under any
policy. Interactive priority shortened the background batch in four of five
comparisons. Its combined goodput exceeded FIFO in the heavy and burst
scenarios and fell below FIFO in the other three. In the burst case,
interactive priority finished the background batch in 32.79 s and reached
0.169 goodput req/s, versus 42.66 s and 0.080 under FIFO.

These are paired observations from one model, quantization and shared CPU host.
Payloads and prompt token counts matched in each comparison. Some response
hashes varied between runs despite fixed settings and identical aggregate
output-token counts. The experiment measures serving behavior; output quality
was outside the evaluation.

## Interface for policy experiments

A policy implements `Policy.decide(Snapshot) -> Decision` in
`serving/policies.py`. The immutable snapshot exposes time, slots, active
counts, queue-head ages and recent foreground admissions. The result specifies
the eligible queue head, background cap and any timed recheck. The admission
queue owns HTTP-independent request state, caps, capacity, timeouts, and
release. The agent-facing experiment hooks can supply a candidate policy at
gateway construction and use `serving.scheduling_report.score_run(run)` to
score its replay. Fixtures, SLOs, raw results and environment live outside the
policy. The gateway needs only the class and admission state; it never passes
paper text to the policy.

## Artifacts

- [Per-run metrics](scheduling-results/scheduling-summary.csv)
- [Request traces and manifests](scheduling-results/scheduling-runs.json.gz)
- [Held-out comparison figure](scheduling-results/scheduling-heldout.png)

Rebuild the CSV and figure from the committed raw archive:

```bash
python -m serving.scheduling_report   benchmarks/serving/scheduling-results/scheduling-runs.json.gz results/scheduling-rebuilt --plot
```
