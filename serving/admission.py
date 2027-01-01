"""Bounded admission and class accounting shared by all gateway policies."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count
import math
from threading import Condition
import time

from serving.policies import (
    AdmissionSample, Decision, FIFO, QueueHead, Snapshot, TRAFFIC_CLASSES, Traffic,
)


class QueueFull(Exception):
    pass


@dataclass(frozen=True)
class Ticket:
    sequence: int
    joined_at: float


@dataclass(frozen=True)
class Admission:
    queue_ms: float
    background_limit: int
    active_background: int


class AdmissionQueue:
    def __init__(self, slots, capacity, timeout, policy=None):
        if slots < 1 or capacity < 0 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid admission limits")
        self.slots = slots
        self.capacity = capacity
        self.timeout = timeout
        self.policy = policy if policy is not None else FIFO()
        self.running = dict.fromkeys(TRAFFIC_CLASSES, 0)
        self.waiting = {traffic: deque() for traffic in TRAFFIC_CLASSES}
        self.recent_interactive = deque(maxlen=16)
        self.changed = Condition()
        self.sequence = count()

    @property
    def active(self):
        return sum(self.running.values())

    def decide(self, now):
        def head(traffic):
            queue = self.waiting[traffic]
            while queue and now - queue[0].joined_at >= self.timeout:
                queue.popleft()
            return QueueHead(queue[0].sequence, now - queue[0].joined_at) if queue else None

        state = Snapshot(
            now=now, slots=self.slots, active_interactive=self.running["interactive"],
            active_background=self.running["background"],
            interactive=head("interactive"), background=head("background"),
            recent_interactive=tuple(self.recent_interactive),
        )
        if self.active >= self.slots:
            return Decision(None, self.slots)
        decision = self.policy.decide(state)
        if not 1 <= decision.background_limit <= self.slots:
            raise ValueError("policy returned an invalid background limit")
        if decision.traffic is not None and (
            decision.traffic not in TRAFFIC_CLASSES or not self.waiting[decision.traffic]
            or decision.traffic == "background"
            and state.active_background >= decision.background_limit
        ):
            raise ValueError("policy selected an ineligible queue")
        if decision.retry_after_s is not None and (
            not math.isfinite(decision.retry_after_s) or decision.retry_after_s <= 0
        ):
            raise ValueError("policy returned an invalid retry delay")
        return decision

    @contextmanager
    def acquire(self, traffic: Traffic = "interactive"):
        with self.changed:
            ticket = Ticket(next(self.sequence), time.monotonic())
            queue = self.waiting[traffic]
            queue.append(ticket)
            self.changed.notify_all()
            try:
                while True:
                    now = time.monotonic()
                    remaining = self.timeout - (now - ticket.joined_at)
                    if remaining <= 0:
                        raise TimeoutError
                    decision = self.decide(now)
                    if self.active < self.slots and decision.traffic == traffic and queue[0] is ticket:
                        queue.popleft()
                        self.running[traffic] += 1
                        waited = now - ticket.joined_at
                        if traffic == "interactive":
                            self.recent_interactive.append(AdmissionSample(now, waited))
                        admission = Admission(waited * 1000, decision.background_limit,
                                              self.running["background"])
                        break
                    if sum(map(len, self.waiting.values())) > self.capacity:
                        raise QueueFull
                    if decision.retry_after_s is not None and self.active < self.slots:
                        remaining = min(remaining, decision.retry_after_s)
                    self.changed.wait(timeout=remaining)
            finally:
                if ticket in queue:
                    queue.remove(ticket)
                self.changed.notify_all()
        try:
            yield admission
        finally:
            with self.changed:
                self.running[traffic] -= 1
                self.changed.notify_all()
