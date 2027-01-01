"""Streaming OpenAI chat client shared by the CLI and load generator."""

from http.client import HTTPException
import json
import time
from urllib.request import Request, urlopen


def paper_messages(title, abstract):
    return [
        {"role": "system", "content": "Summarize the paper using only the supplied facts."},
        {"role": "user", "content": f"Title: {title}\n\nAbstract:\n{abstract}\n\nGive a concise summary."},
    ]


def sse_data(lines):
    data = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))


def stream_chat(endpoint, payload, *, timeout, traffic_class):
    request = Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps({
            **payload, "stream": True, "stream_options": {"include_usage": True},
        }).encode(),
        headers={"Content-Type": "application/json", "X-Traffic-Class": traffic_class},
    )
    started = time.perf_counter()
    content_times = []
    content = []
    usage = {}
    finished = False
    telemetry = {}
    with urlopen(request, timeout=timeout) as response:
        if policy := response.headers.get("X-Admission-Policy"):
            telemetry = {
                "admission_policy": policy,
                "background_limit": int(response.headers["X-Background-Limit"]),
                "active_background_at_admission": int(response.headers["X-Active-Background"]),
            }
        queue_ms = response.headers.get("X-Queue-Ms")
        for data in sse_data(response):
            if data == "[DONE]":
                finished = True
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError("upstream returned a streaming error")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {}).get("content")
                if delta:
                    content.append(delta)
                    content_times.append(time.perf_counter())
    ended = time.perf_counter()
    if not finished or not content_times:
        raise ValueError("stream ended without a complete content response")
    queue_ms = float(queue_ms) if queue_ms is not None else None
    first_content_ms = (content_times[0] - started) * 1000
    return {
        "text": "".join(content),
        **telemetry,
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "ttft_ms": first_content_ms,
        "queue_ms": queue_ms,
        "ttft_excluding_queue_ms": max(0, first_content_ms - queue_ms) if queue_ms is not None else None,
        "end_to_end_ms": (ended - started) * 1000,
        "tpot_ms": (content_times[-1] - content_times[0]) * 1000 / (usage["completion_tokens"] - 1)
        if usage.get("completion_tokens", 0) > 1 and len(content_times) > 1 else None,
    }


def summarize_local_server(title, abstract, endpoint, model):
    result = {
        "summary": None, "model": model, "latency": 0, "status": "skipped",
        "error": None, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "cost": None,
    }
    if not abstract:
        return result
    started = time.perf_counter()
    try:
        stream = stream_chat(endpoint, {
            "model": model, "messages": paper_messages(title, abstract),
            "max_tokens": 96, "temperature": 0,
        }, timeout=120, traffic_class="background")
        prompt = stream["prompt_tokens"] or 0
        output = stream["output_tokens"] or 0
        result.update(summary=stream["text"], status="success", prompt_tokens=prompt,
                      completion_tokens=output, total_tokens=prompt + output)
    except (HTTPException, OSError, ValueError) as error:
        result.update(status="failed", error=str(error))
    result["latency"] = round(time.perf_counter() - started, 3)
    return result
