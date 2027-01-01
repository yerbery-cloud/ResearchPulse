import argparse
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch

import database
from serving.benchmark import planned_requests, summarize
from serving.client import stream_chat
from serving.gateway import AdmissionQueue, QueueFull


class DatabaseTests(unittest.TestCase):
    def test_fresh_and_legacy_database(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as directory:
                db = Path(directory) / "papers.db"
                with patch.object(database, "DB_PATH", db):
                    paper = dict(id="paper", title="Test", published="", link="", summary="Abstract",
                                 source="fixture", score=1, tags=[])
                    database.save_to_database([paper])
                    if legacy:
                        with sqlite3.connect(db) as conn:
                            conn.execute("ALTER TABLE articles DROP COLUMN cache_hit_tokens")
                            conn.execute("ALTER TABLE articles DROP COLUMN cache_miss_tokens")
                            conn.execute("ALTER TABLE benchmark_results DROP COLUMN created_at")
                    database.save_to_database([paper])
                    result = dict(summary="Summary", model="fixture", latency=0.1, status="success",
                                  error=None, prompt_tokens=4, completion_tokens=2, total_tokens=6,
                                  cost=None, cache_hit_tokens=1, cache_miss_tokens=3)
                    database.update_ai_summary("paper", result)
                    database.save_benchmark_result("paper", result, "llama.cpp", "GGUF")
                    with sqlite3.connect(db) as conn:
                        self.assertEqual(conn.execute(
                            "SELECT ai_summary, cache_hit_tokens, cache_miss_tokens FROM articles"
                        ).fetchall(), [("Summary", 1, 3)])
                        self.assertIsNotNone(conn.execute(
                            "SELECT created_at FROM benchmark_results"
                        ).fetchone()[0])


class QueueTests(unittest.TestCase):
    def test_fifo_queue_full_and_release(self):
        admission = AdmissionQueue(slots=1, capacity=2, timeout=1)
        order = []

        def wait_for_slot(label):
            with admission.acquire():
                order.append(label)

        children = [Thread(target=wait_for_slot, args=(label,)) for label in ("first", "second")]
        with admission.acquire():
            for index, child in enumerate(children, start=1):
                child.start()
                deadline = time.monotonic() + 0.5
                with admission.changed:
                    while len(admission.waiting["interactive"]) < index and time.monotonic() < deadline:
                        admission.changed.wait(timeout=0.01)
                    self.assertEqual(len(admission.waiting["interactive"]), index)
            with self.assertRaises(QueueFull), admission.acquire():
                self.fail("unexpected admission")
        for child in children:
            child.join(timeout=1)
            self.assertFalse(child.is_alive())
        self.assertEqual(order, ["first", "second"])
        self.assertEqual(admission.active, 0)

    def test_timeout_reclaims_queue_slot(self):
        admission = AdmissionQueue(slots=1, capacity=1, timeout=0.02)
        expired = Event()

        def time_out():
            try:
                with admission.acquire():
                    return
            except TimeoutError:
                expired.set()

        with admission.acquire():
            child = Thread(target=time_out)
            child.start()
            self.assertTrue(expired.wait(timeout=1))
            child.join()
            self.assertFalse(admission.waiting["interactive"])
        with admission.acquire():
            self.assertEqual(admission.active, 1)


class BenchmarkTests(unittest.TestCase):
    def test_paired_foreground_control(self):
        papers = [{"id": str(paper)} for paper in range(30)]
        args = argparse.Namespace(seed=97, count=24, rate=1.3, background_burst=4, profile="mixed")
        mixed = planned_requests(papers, args)
        args.profile = "control"
        self.assertEqual(planned_requests(papers, args),
                         [row for row in mixed if row[2] == "interactive"])
        self.assertEqual(sum(row[1] == 0 for row in mixed), 4)

    def test_failure_is_not_counted_as_goodput(self):
        common = dict(traffic_class="background", scheduled_s=0, dispatch_lag_ms=0)
        rows = [
            dict(common, finished_s=1, status="ok", output_tokens=10, scheduled_end_to_end_ms=1000),
            dict(common, finished_s=2, status="error"),
        ]
        report = summarize(rows, ttft_slo_ms=100, background_deadline_ms=1500)
        self.assertEqual(report["classes"]["background"]["goodput_rps"], 0.5)
        self.assertEqual(report["output_tok_s"], 5)
        self.assertIsNone(report["background_finish_s"])

    def test_stream_requires_done_and_counts_usage(self):
        chunk = json.dumps({"choices": [{"delta": {"content": "sample"}}]}).encode()
        usage = b'data: {"usage":{"prompt_tokens": 3,"completion_tokens": 1}}\n\n'

        class Response(io.BytesIO):
            headers = {"X-Queue-Ms": "0"}

        def call(wire):
            with patch("serving.client.urlopen", return_value=Response(wire)):
                return stream_chat("http://localhost:8080", {}, timeout=1, traffic_class="interactive")

        wire = b"data: " + chunk + b"\n\n" + usage
        with self.assertRaisesRegex(ValueError, "complete content"):
            call(wire)
        result = call(wire + b"data: [DONE]\n\n")
        self.assertEqual((result["text"], result["prompt_tokens"], result["output_tokens"]), ("sample", 3, 1))


if __name__ == "__main__":
    unittest.main()
