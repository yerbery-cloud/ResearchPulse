"""Run paired admission-policy trials with a frozen development/held-out protocol."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from serving.suite import cpu_environment, cpu_server_args, process, wait_ready, warm_up


POLICIES = {
    "fifo": [],
    "priority": ["--background-aging-s", "8"],
    "dynamic": ["--background-aging-s", "8", "--foreground-target-s", "0.25",
                "--recovery-s", "2", "--reserved-slots", "1", "--pressured-reserved-slots", "2"],
}


@dataclass(frozen=True)
class Scenario:
    name: str
    split: str
    seed: int
    rate: float
    burst: int = 1


SCENARIOS = {
    "development": (
        Scenario("regular", "even", 97, 1.3),
        Scenario("burst", "even", 97, 1.3, 4),
    ),
    "heldout": (
        Scenario("light", "odd", 179, 0.65),
        Scenario("regular", "odd", 179, 1.3),
        Scenario("heavy", "odd", 179, 2.6),
        Scenario("burst", "odd", 179, 1.3, 4),
        Scenario("regular-repeat", "odd", 179, 1.3),
    ),
}


def manifest_path(output, phase):
    return output / phase / "manifest.json"


def run(args):
    directory = args.output / args.phase
    scenarios = SCENARIOS[args.phase]
    endpoint = f"http://127.0.0.1:{args.port}"
    server_args = cpu_server_args(args.threads, args.port + 1)
    gateway_args = ["--port", str(args.port), "--backend", f"http://127.0.0.1:{args.port + 1}",
                    "--slots", "4"]
    environment = cpu_environment(args.server, args.weights, server_args, gateway_args)
    sources = {
        file: hashlib.sha256((Path(__file__).parent / file).read_bytes()).hexdigest()
        for file in ("admission.py", "policies.py", "gateway.py", "benchmark.py", "client.py",
                     "scheduling_suite.py", "suite.py")
    }
    if args.phase == "heldout":
        development = json.loads(manifest_path(args.output, "development").read_text())
        if (development["policies"] != POLICIES or development["environment"] != environment
            or development["sources_sha256"] != sources or not development["complete"]):
            raise ValueError("held-out replay requires a completed development run with the same settings")
    directory.mkdir(parents=True)
    manifest = {
        "phase": args.phase, "environment": environment, "policies": POLICIES, "sources_sha256": sources,
        "scenarios": [asdict(scenario) for scenario in scenarios], "runs": [], "complete": False,
    }
    manifest_file = manifest_path(args.output, args.phase)

    with process([str(args.server), "-m", str(args.weights), *server_args], directory / "llama.log") as engine:
        for index, scenario in enumerate(scenarios):
            names = list(POLICIES)
            rotation = (index + (args.phase == "heldout")) % len(names)
            # Rotate which strategy goes first within a phase.
            order = names[rotation:] + names[:rotation]
            if scenario.name == "regular-repeat":
                order.reverse()
            for policy in order:
                label = f"{scenario.name}-{policy}"
                flags = [*gateway_args, "--policy", policy, *POLICIES[policy]]
                with process([sys.executable, "-m", "serving.gateway", *flags],
                             directory / f"{label}-gateway.log") as gateway:
                    wait_ready(endpoint, engine, gateway)
                    warm_up(endpoint)
                    subprocess.run([
                        sys.executable, "-m", "serving.benchmark", "--endpoint", endpoint,
                        "--profile", "mixed", "--count", "24", "--split", scenario.split,
                        "--seed", str(scenario.seed), "--rate", str(scenario.rate),
                        "--background-burst", str(scenario.burst), "--output", str(directory / f"{label}.json"),
                    ], check=True)
                manifest["runs"].append({"scenario": scenario.name, "policy": policy, "file": f"{label}.json"})
                manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
                print(f"{args.phase}/{label}", flush=True)
    manifest["complete"] = True
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=SCENARIOS, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--port", type=int, default=8080)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
