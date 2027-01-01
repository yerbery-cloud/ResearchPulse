"""Aggregate complete suite runs and plot paired serving results."""

import argparse
import csv
import gzip
from itertools import cycle
import json
from pathlib import Path

from serving.benchmark import quantile, summarize


def load_suite(source):
    if source.is_file():
        with gzip.open(source, "rt", encoding="utf-8") as file:
            archive = json.load(file)
        if archive["schema_version"] != 1:
            raise ValueError("unsupported suite archive version")
        models = archive["models"]
    else:
        models = {
            directory.name: {
                "environment": json.loads((directory / "environment.json").read_text()),
                "runs": {path.stem: json.loads(path.read_text())
                         for path in sorted(directory.glob("*.json")) if path.stem != "environment"},
            }
            for directory in sorted(source.iterdir()) if directory.is_dir()
        }
    if not models:
        raise ValueError("suite directory contains no completed model runs")
    for name, model in models.items():
        runs = model["runs"]
        if len(runs) != 15:
            raise ValueError(f"{name} has {len(runs)} of 15 expected runs")
        for scenario, run in runs.items():
            config = run["config"]
            if run["summary"] != summarize(
                run["requests"], config["ttft_slo_ms"], config["background_deadline_ms"]
            ):
                raise ValueError(f"inconsistent summary in {name}/{scenario}")
        for split in ("even", "odd"):
            for rate in ("1.3", "2.6"):
                def foreground(name):
                    return [(row["id"], row["paper_id"], round(row["scheduled_s"], 6))
                            for row in runs[name]["requests"] if row["traffic_class"] == "interactive"]

                if foreground(f"{split}-mixed-{rate}") != foreground(f"{split}-control-{rate}"):
                    raise ValueError(f"mismatched foreground trace at {split}/{rate}")
    return models


def get_rows(models):
    for name, model in models.items():
        for run, data in model["runs"].items():
            stats = data["summary"]
            for traffic, group in stats["classes"].items():
                yield {
                    "weights": name, "run": run, "class": traffic, "offered": group["offered"],
                    "succeeded": group["succeeded"], "slo_met": group["slo_met"],
                    "ttft_p95_ms": group["ttft_ms"]["p95"], "queue_p95_ms": group["queue_ms"]["p95"],
                    "e2e_p95_ms": group["end_to_end_ms"]["p95"],
                    "dispatch_lag_p95_ms": group["dispatch_lag_ms"]["p95"],
                    "class_goodput_rps": group["goodput_rps"], "run_success_rps": stats["success_rps"],
                    "run_output_tok_s": stats["output_tok_s"],
                    "background_finish_s": stats["background_finish_s"],
                }


def plot(models, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (foreground, background) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    mixed_rates = (0.65, 1.3, 2.6)
    for (name, model), color in zip(models.items(), cycle(plt.cm.tab10.colors)):
        label = name.removeprefix("qwen2.5-0.5b-instruct-").upper()
        runs = model["runs"]
        for profile, rates, style in (("mixed", mixed_rates, "-"), ("control", mixed_rates[1:], "--")):
            points = []
            for rate in rates:
                values = [row["ttft_ms"] for split in ("even", "odd")
                          for row in runs[f"{split}-{profile}-{rate}"]["requests"]
                          if row["traffic_class"] == "interactive" and row["status"] == "ok"]
                points.append(quantile(values, 0.95))
            foreground.plot(rates, [p / 1000 if p is not None else float("nan") for p in points],
                            style, marker="o", color=color, label=f"{label} {profile}")

        for profile, rates, style in (("mixed", mixed_rates, "-"), ("burst", (1.3,), ":")):
            points = [[runs[f"{split}-{profile}-{rate}"]["summary"]["background_finish_s"]
                       for rate in rates] for split in ("even", "odd")]
            label_with_profile = f"{label} {profile}"
            for index, values in enumerate(points):
                background.plot(rates, [v if v is not None else float("nan") for v in values],
                                style, marker="o" if profile == "mixed" else "D", color=color,
                                alpha=0.9 if index == 0 else 0.4,
                                label=label_with_profile if index == 0 else None)
    foreground.axhline(2.5, color="#777777", linestyle=":", linewidth=1, label="TTFT target")
    foreground.set(title="Interactive P95 time to first content", ylabel="Seconds")
    background.set(title="Time to finish all 12 background requests", ylabel="Seconds")
    for axis in (foreground, background):
        axis.set(xlabel="Offered mixed-trace rate (requests/s)", xticks=mixed_rates)
        axis.grid(axis="y", alpha=0.2)
        axis.legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    models = load_suite(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"schema_version": 1, "models": models}, ensure_ascii=False, separators=(",", ":"))
    (args.output / "cpu-runs.json.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
    rows = list(get_rows(models))
    with (args.output / "cpu-summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.plot:
        plot(models, args.output / "cpu-serving.png")


if __name__ == "__main__":
    main()
