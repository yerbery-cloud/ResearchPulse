"""Replay paper requests against a streaming OpenAI-compatible endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
import math
from pathlib import Path
import random
import time
from urllib.error import HTTPError

from serving.client import paper_messages, stream_chat


def quantile(values, percentile):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[math.ceil(len(ordered) * percentile) - 1], 3)


def summarize(rows, ttft_slo_ms, background_deadline_ms):
    elapsed = max(row["finished_s"] for row in rows)
    classes = {}
    for traffic in ("interactive", "background"):
        cohort = [row for row in rows if row["traffic_class"] == traffic]
        if not cohort:
            continue
        ok = [row for row in cohort if row["status"] == "ok"]
        metrics = {}
        for key in ("dispatch_lag_ms", "ttft_ms", "queue_ms", "ttft_excluding_queue_ms",
                    "end_to_end_ms", "scheduled_end_to_end_ms", "tpot_ms"):
            source = cohort if key == "dispatch_lag_ms" else ok
            values = [row[key] for row in source if row.get(key) is not None]
            metrics[key] = {f"p{p}": quantile(values, p / 100) for p in (50, 95, 99)}
        if traffic == "interactive":
            met = sum(row["scheduled_ttft_ms"] <= ttft_slo_ms for row in ok)
        else:
            met = sum(row["scheduled_end_to_end_ms"] <= background_deadline_ms for row in ok)
        classes[traffic] = {
            "offered": len(cohort), "succeeded": len(ok), "failed": len(cohort) - len(ok),
            "slo_met": met, "goodput_rps": round(met / elapsed, 3), **metrics,
        }
    successes = [row for row in rows if row["status"] == "ok"]
    tokens = [row["output_tokens"] for row in successes if row.get("output_tokens") is not None]
    background = [row for row in rows if row["traffic_class"] == "background"]
    return {
        "elapsed_s": round(elapsed, 3), "requests": len(rows),
        "success_rps": round(len(successes) / elapsed, 3),
        "output_tok_s": round(sum(tokens) / elapsed, 3)
        if successes and len(tokens) == len(successes) else None,
        "background_finish_s": round(max(row["finished_s"] for row in background)
                                     - min(row["scheduled_s"] for row in background), 3)
        if background and all(row["status"] == "ok" for row in background) else None,
        "classes": classes,
    }


def planned_requests(papers, args):
    rng = random.Random(args.seed)
    indices = list(range(len(papers)))
    if args.count > len(indices):
        raise ValueError("request count exceeds selected corpus; use a larger corpus or fewer requests")
    selected = rng.sample(indices, args.count)
    trace = []
    for index, paper_index in enumerate(selected):
        traffic = "background" if args.profile in {"mixed", "control"} and index % 2 == 0 else "interactive"
        if args.profile == "control" and traffic == "background":
            continue
        scheduled = None
        if args.profile != "closed":
            scheduled = index / args.rate
            if traffic == "background" and args.background_burst > 1:
                batch = index // (2 * args.background_burst)
                scheduled = batch * 2 * args.background_burst / args.rate
        trace.append((index, scheduled, traffic, papers[paper_index]))
    return trace


def replay(trace, args):
    origin = time.perf_counter() + 0.1

    def send(job, scheduled):
        index, _, traffic, paper = job
        if scheduled > time.perf_counter():
            time.sleep(scheduled - time.perf_counter())
        sent = time.perf_counter()
        lag = max(0, (sent - scheduled) * 1000)
        row = {"id": index, "paper_id": paper["id"], "traffic_class": traffic,
               "scheduled_s": scheduled - origin, "dispatch_lag_ms": lag}
        try:
            result = stream_chat(args.endpoint, {
                "model": args.model, "messages": paper_messages(paper["title"], paper["abstract"]),
                "max_tokens": args.output_tokens if traffic == "interactive" else args.background_tokens,
                "temperature": 0, "seed": args.seed, "cache_prompt": False,
            }, timeout=args.timeout, traffic_class=traffic)
        except HTTPError as error:
            error.close()
            row.update(status="error", error=f"HTTP {error.code}")
        except (HTTPException, OSError, ValueError) as error:
            row.update(status="error", error=str(error))
        else:
            text = result.pop("text")
            row.update(status="ok", output_sha256=hashlib.sha256(text.encode()).hexdigest(), **result)
            row["scheduled_ttft_ms"] = result["ttft_ms"] + lag
            row["scheduled_end_to_end_ms"] = result["end_to_end_ms"] + lag
        row["finished_s"] = time.perf_counter() - origin
        return row

    if args.profile == "closed":
        def stream(jobs):
            return [send(job, max(origin, time.perf_counter())) for job in jobs]

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            workers = [pool.submit(stream, trace[index::args.concurrency])
                       for index in range(args.concurrency)]
            return [row for worker in workers for row in worker.result()]

    # Schedule independently of response completions. Any client-side delay is recorded.
    with ThreadPoolExecutor(max_workers=min(len(trace), args.client_workers)) as pool:
        futures = []
        for job in sorted(trace, key=lambda item: item[1]):
            target = origin + job[1]
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            futures.append(pool.submit(send, job, target))
        return [future.result() for future in futures]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/serving/papers.jsonl"))
    parser.add_argument("--split", choices=("all", "even", "odd"), default="all")
    parser.add_argument("--profile", choices=("closed", "interactive", "mixed", "control"), required=True)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--rate", type=float, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--client-workers", type=int, default=96)
    parser.add_argument("--output-tokens", type=int, default=24)
    parser.add_argument("--background-tokens", type=int, default=48)
    parser.add_argument("--background-burst", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--ttft-slo-ms", type=float, default=2500)
    parser.add_argument("--background-deadline-ms", type=float, default=20000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (min(args.count, args.concurrency, args.client_workers, args.output_tokens,
            args.background_tokens, args.background_burst) < 1
            or any(not math.isfinite(value) or value <= 0 for value in
                   (args.rate, args.timeout, args.ttft_slo_ms, args.background_deadline_ms))):
        parser.error("benchmark limits must be finite and positive")
    raw = args.dataset.read_bytes()
    papers = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len({paper["id"] for paper in papers}) != len(papers):
        parser.error("paper IDs must be unique")
    if args.profile == "control" and args.count < 2:
        parser.error("paired control requires at least two trace entries")
    if args.split != "all":
        papers = papers[int(args.split == "odd")::2]
    try:
        trace = planned_requests(papers, args)
    except ValueError as error:
        parser.error(str(error))
    rows = sorted(replay(trace, args), key=lambda row: row["id"])
    report = {
        "schema_version": 1,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items() if key != "output"},
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "summary": summarize(rows, args.ttft_slo_ms, args.background_deadline_ms),
        "requests": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
