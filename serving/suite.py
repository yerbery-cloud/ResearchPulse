"""Run the documented CPU experiment against one or more llama.cpp weights."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from urllib.request import urlopen

from serving.client import stream_chat


@contextmanager
def process(command, log):
    with log.open("w") as stdout:
        child = subprocess.Popen(command, stdout=stdout, stderr=subprocess.STDOUT)
        try:
            yield child
        finally:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def wait_ready(endpoint, *children):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if any(child.poll() is not None for child in children):
            raise RuntimeError("server exited before readiness; inspect the suite logs")
        try:
            with urlopen(endpoint + "/health", timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError("server readiness timed out")


def cpu_server_args(threads, upstream_port):
    return [
        "--alias", "qwen-local", "-t", str(threads), "-c", "4096", "-np", "4",
        "-ngl", "0", "--host", "127.0.0.1", "--port", str(upstream_port),
        "--no-webui", "-sps", "0",
    ]


def cpu_environment(server, model, server_args, gateway_args):
    with model.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {
        "llama_version": subprocess.check_output([str(server), "--version"], stderr=subprocess.STDOUT,
                                                 text=True).strip(),
        "weights": model.name, "weights_sha256": digest,
        "platform": platform.platform(), "python": platform.python_version(),
        "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name")), "unknown") if Path("/proc/cpuinfo").exists() else "unknown",
        "server_args": server_args, "gateway_args": gateway_args,
    }


def warm_up(endpoint):
    stream_chat(endpoint, {"model": "qwen-local", "messages": [
        {"role": "user", "content": "List three colors."}],
        "temperature": 0, "max_tokens": 8, "cache_prompt": False,
    }, timeout=30, traffic_class="interactive")


def run_model(server, model, label, output, threads, port):
    model_output = output / label
    model_output.mkdir()
    upstream_port = port + 1
    endpoint = f"http://127.0.0.1:{port}"
    server_args = cpu_server_args(threads, upstream_port)
    gateway_args = ["--port", str(port), "--backend", f"http://127.0.0.1:{upstream_port}", "--slots", "4"]
    environment = cpu_environment(server, model, server_args, gateway_args)
    (model_output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    with (
        process([str(server), "-m", str(model), *server_args], model_output / "llama.log") as engine,
        process([sys.executable, "-m", "serving.gateway", *gateway_args],
                model_output / "gateway.log") as gateway,
    ):
        wait_ready(endpoint, engine, gateway)

        def run(name, *options):
            # The same unrelated warm-up request is excluded from each reported run.
            warm_up(endpoint)
            subprocess.run([
                sys.executable, "-m", "serving.benchmark", "--endpoint", endpoint, *options,
                "--output", str(model_output / f"{name}.json"),
            ], check=True)
            print(f"{label}/{name}", flush=True)

        for concurrency in (1, 4, 8):
            run(f"closed-c{concurrency}", "--profile", "closed", "--count", "16",
                "--concurrency", str(concurrency))
        for split, seed, rates in (("even", "97", ("0.65", "1.3", "2.6")),
                                   ("odd", "179", ("2.6", "1.3", "0.65"))):
            common = ("--split", split, "--seed", seed, "--count", "24")
            for rate in rates:
                run(f"{split}-mixed-{rate}", *common, "--profile", "mixed", "--rate", rate)
            run(f"{split}-burst-1.3", *common, "--profile", "mixed", "--rate", "1.3",
                "--background-burst", "4")
            for rate in ("1.3", "2.6"):
                run(f"{split}-control-{rate}", *common, "--profile", "control", "--rate", rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--weights", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for model in args.weights:
        run_model(args.server.resolve(), model.resolve(), model.stem, args.output, args.threads, args.port)


if __name__ == "__main__":
    main()
