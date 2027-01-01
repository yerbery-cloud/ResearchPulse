from dataclasses import replace
from threading import Event, Thread
import unittest

from serving.admission import AdmissionQueue, QueueFull
from serving.policies import (
    AdmissionSample, Decision, DynamicBackgroundLimit, FIFO, InteractivePriority, QueueHead, Snapshot,
)


def snapshot(**changes):
    state = Snapshot(now=10, slots=4, active_interactive=0, active_background=0,
                     interactive=QueueHead(2, 0.1), background=QueueHead(1, 1),
                     recent_interactive=())
    return replace(state, **changes)


class PolicyTests(unittest.TestCase):
    def test_fifo_and_priority_disagree_only_until_background_ages(self):
        self.assertEqual(FIFO().decide(snapshot()).traffic, "background")
        priority = InteractivePriority()
        self.assertEqual(priority.decide(snapshot()).traffic, "interactive")
        overdue = snapshot(background=QueueHead(1, 8))
        self.assertEqual(priority.decide(overdue).traffic, "background")

    def test_dynamic_tightens_and_recovers_after_queue_delay(self):
        policy = DynamicBackgroundLimit()
        self.assertEqual(policy.decide(snapshot()).background_limit, 3)
        busy = snapshot(interactive=QueueHead(2, 0.25))
        self.assertEqual(policy.decide(busy).background_limit, 2)
        cooling = snapshot(interactive=None, active_background=2,
                           recent_interactive=(AdmissionSample(9, 0.3),))
        decision = policy.decide(cooling)
        self.assertIsNone(decision.traffic)
        self.assertEqual(decision.retry_after_s, 1)
        recovered = policy.decide(replace(cooling, now=11))
        self.assertEqual((recovered.traffic, recovered.background_limit), ("background", 3))

    def test_aging_cannot_bypass_dynamic_cap_and_one_slot_can_make_progress(self):
        policy = DynamicBackgroundLimit()
        over_cap = snapshot(background=QueueHead(1, 30), active_background=3)
        self.assertEqual(policy.decide(over_cap).traffic, "interactive")
        solo = snapshot(slots=1, interactive=None)
        self.assertEqual((policy.decide(solo).traffic, policy.decide(solo).background_limit),
                         ("background", 1))

    def test_quiet_background_cap_reserves_slot_for_new_foreground(self):
        queue = AdmissionQueue(2, capacity=0, timeout=1, policy=DynamicBackgroundLimit())
        with queue.acquire("background") as first:
            self.assertEqual(first.background_limit, 1)
            with self.assertRaises(QueueFull), queue.acquire("background"):
                self.fail("background crossed its limit")
            with queue.acquire("interactive") as foreground:
                self.assertEqual((foreground.active_background, queue.active), (1, 2))
        self.assertEqual(queue.active, 0)

    def test_invalid_candidate_cannot_reserve_a_slot(self):
        class Invalid:
            name = "invalid"

            def decide(self, state):
                return Decision("background", state.slots + 1)

        queue = AdmissionQueue(1, capacity=1, timeout=1, policy=Invalid())
        with self.assertRaisesRegex(ValueError, "invalid background limit"), queue.acquire():
            self.fail("invalid decision was admitted")
        self.assertEqual(queue.active, 0)
        self.assertFalse(queue.waiting["interactive"])

    def test_releases_slot_on_interrupted_stream(self):
        queue = AdmissionQueue(1, capacity=0, timeout=1, policy=FIFO())
        with self.assertRaisesRegex(RuntimeError, "interrupted"), queue.acquire("background"):
            raise RuntimeError("interrupted")
        with queue.acquire("interactive") as admission:
            self.assertEqual(admission.active_background, 0)

    def test_full_fifo_waits_when_all_active_requests_are_background(self):
        queue = AdmissionQueue(1, capacity=1, timeout=2)
        accepted = Event()

        def wait():
            with queue.acquire("background"):
                accepted.set()

        with queue.acquire("background"):
            waiting = Thread(target=wait)
            waiting.start()
            with queue.changed:
                self.assertTrue(queue.changed.wait_for(lambda: queue.waiting["background"], 1))
                self.assertFalse(accepted.is_set())
        waiting.join(timeout=1)
        self.assertTrue(accepted.is_set())
        self.assertEqual(queue.active, 0)


if __name__ == "__main__":
    unittest.main()
