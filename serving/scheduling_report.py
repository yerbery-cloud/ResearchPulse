"""Validate paired scheduling runs, export scores, and plot held-out results."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from serving.benchmark import summarize


def trace(run):
    return [(row["id"], row["paper_id"], row["traffic_class"], round(row["scheduled_s"], 6))
            for row in run["requests"]]


def score_run(run):
    """Return policy evaluation metrics from a request log and its fixed SLOs."""
    settings = run["config"]
    stats = summarize(run["requests"], settings["ttft_slo_ms"], settings["background_deadline_ms"])
    if run["summary"] != stats:
        raise ValueError("summary differs from per-request data")
    foreground = stats["classes"]["interactive"]
    background = stats["classes"]["background"]
    satisfied = foreground["slo_met"] + background["slo_met"]
    elapsed = max(row["finished_s"] for row in run["requests"])
    return {
        "offered": stats["requests"], "failed": foreground["failed"] + background["failed"],
        "foreground_ttft_p95_ms": foreground["ttft_ms"]["p95"],
        "foreground_queue_p95_ms": foreground["queue_ms"]["p95"],
        "background_finish_s": stats["background_finish_s"],
        "foreground_slo_met": foreground["slo_met"], "background_slo_met": background["slo_met"],
        "foreground_goodput_rps": foreground["goodput_rps"],
        "background_goodput_rps": background["goodput_rps"],
        "goodput_rps": round(satisfied / elapsed, 3),
        "elapsed_s": stats["elapsed_s"], "throughput_rps": stats["success_rps"],
        "output_tok_s": stats["output_tok_s"],
        "foreground_dispatch_p95_ms": foreground["dispatch_lag_ms"]["p95"],
        "background_dispatch_p95_ms": background["dispatch_lag_ms"]["p95"],
    }


def load_runs(source):
    if source.is_file():
        with gzip.open(source, "rt", encoding="utf-8") as file:
            archive = json.load(file)
        if archive["schema_version"] != 1:
            raise ValueError("unsupported scheduling archive version")
        return archive
    phases = {}
    for phase in ("development", "heldout"):
        directory = source / phase
        manifest = json.loads((directory / "manifest.json").read_text())
        phases[phase] = {
            "manifest": manifest,
            "runs": {entry["file"]: json.loads((directory / entry["file"]).read_text())
                     for entry in manifest["runs"]},
        }
    return {"schema_version": 1, "phases": phases}


def evaluate(archive):
    phases = archive["phases"]
    development = phases["development"]["manifest"]
    heldout = phases["heldout"]["manifest"]
    for key in ("policies", "sources_sha256", "environment"):
        if development[key] != heldout[key]:
            raise ValueError(f"{key} changed after development")
    results, identities, digests = [], {}, set()
    for phase, bundle in phases.items():
        manifest = bundle["manifest"]
        if not manifest["complete"]:
            raise ValueError(f"{phase} replay did not finish")
        identities[phase] = set()
        names = set(manifest["policies"])
        for scenario in manifest["scenarios"]:
            matching = [entry for entry in manifest["runs"] if entry["scenario"] == scenario["name"]]
            if len(matching) != len(names) or {entry["policy"] for entry in matching} != names:
                raise ValueError(f"{phase}/{scenario['name']} does not contain exactly one of each policy")
            signature = None
            for entry in matching:
                run = bundle["runs"][entry["file"]]
                config = run["config"]
                if any(config[key] != scenario[key] for key in ("split", "seed", "rate")):
                    raise ValueError("run did not use the registered trace settings")
                if config["profile"] != "mixed" or config["background_burst"] != scenario["burst"]:
                    raise ValueError("run did not use the registered mixed profile")
                row_trace = trace(run)
                pair = (row_trace, config, run["dataset_sha256"])
                if signature is not None and pair != signature:
                    raise ValueError(f"{phase}/{scenario['name']} trace or config mismatch")
                signature = pair
                if len(row_trace) != config["count"]:
                    raise ValueError("replay omitted requests")
                identities[phase].update(row[1] for row in row_trace)
                digests.add(run["dataset_sha256"])
                for request in run["requests"]:
                    if request["status"] != "ok":
                        continue
                    if request.get("admission_policy") != entry["policy"]:
                        raise ValueError("gateway reported a different admission policy")
                    if request["traffic_class"] == "background" and (
                        request["active_background_at_admission"] > request["background_limit"]
                    ):
                        raise ValueError("background admission exceeded its policy limit")
                results.append({"phase": phase, "scenario": scenario["name"], "policy": entry["policy"],
                                **score_run(run)})
    if len(digests) != 1 or identities["development"] & identities["heldout"]:
        raise ValueError("dataset changed or development and held-out papers overlap")
    heldout_runs = phases["heldout"]["runs"]
    for policy in heldout["policies"]:
        if trace(heldout_runs[f"regular-{policy}.json"]) != trace(
            heldout_runs[f"regular-repeat-{policy}.json"]
        ):
            raise ValueError("repeat changed the held-out trace")
    return results


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = {(row["scenario"], row["policy"]): row for row in rows if row["phase"] == "heldout"}
    scenarios = ["light", "regular", "heavy", "burst", "regular-repeat"]
    labels = ["0.65", "1.3", "2.6", "Burst 1.3", "1.3 repeat"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for axis, (key, title, ylabel, scale) in zip(axes, [
        ("foreground_ttft_p95_ms", "Interactive P95 first token", "Seconds", 0.001),
        ("background_finish_s", "Background batch completion", "Seconds", 1),
        ("goodput_rps", "Combined SLO goodput", "Requests per second", 1),
    ]):
        for index, (policy, color) in enumerate(zip(("fifo", "priority", "dynamic"),
                                                   ("#6b7280", "#2878ad", "#bc641b"))):
            values = [cells[scenario, policy][key] for scenario in scenarios]
            axis.bar([n + (index - 1) * 0.24 for n in range(len(scenarios))],
                     [value * scale if value is not None else float("nan") for value in values],
                     width=0.23, label=policy, color=color)
        axis.set(title=title, ylabel=ylabel, xticks=range(len(scenarios)), xticklabels=labels)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelrotation=22)
    handles, policy_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, policy_labels, loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel("Held-out mixed replay (offered requests/s)")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    archive = load_runs(args.source)
    rows = evaluate(archive)
    args.output.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(archive, ensure_ascii=False, separators=(",", ":")).encode()
    with (args.output / "scheduling-runs.json.gz").open("wb") as file:
        with gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed:
            compressed.write(contents)
    with (args.output / "scheduling-summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.plot:
        plot(rows, args.output / "scheduling-heldout.png")


if __name__ == "__main__":
    main()
