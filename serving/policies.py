"""Pure admission policies. The gateway owns queues, clocks, and in-flight slots."""

from dataclasses import dataclass
import math
from typing import Literal, Protocol


Traffic = Literal["interactive", "background"]
TRAFFIC_CLASSES = ("interactive", "background")


@dataclass(frozen=True)
class QueueHead:
    sequence: int
    age_s: float


@dataclass(frozen=True)
class AdmissionSample:
    admitted_at: float
    wait_s: float


@dataclass(frozen=True)
class Snapshot:
    now: float
    slots: int
    active_interactive: int
    active_background: int
    interactive: QueueHead | None
    background: QueueHead | None
    recent_interactive: tuple[AdmissionSample, ...]


@dataclass(frozen=True)
class Decision:
    traffic: Traffic | None
    background_limit: int
    retry_after_s: float | None = None


class Policy(Protocol):
    name: str

    def decide(self, state: Snapshot) -> Decision:
        """Choose an eligible queue head from a read-only snapshot."""
        ...


class FIFO:
    name = "fifo"

    def decide(self, state: Snapshot) -> Decision:
        heads = [(head.sequence, traffic) for head, traffic in
                 zip((state.interactive, state.background), TRAFFIC_CLASSES) if head is not None]
        return Decision(min(heads)[1] if heads else None, state.slots)


@dataclass(frozen=True)
class InteractivePriority:
    max_background_wait_s: float = 8
    name = "priority"

    def __post_init__(self):
        if not math.isfinite(self.max_background_wait_s) or self.max_background_wait_s <= 0:
            raise ValueError("background aging threshold must be finite and positive")

    def choose(self, state: Snapshot, limit: int) -> Traffic | None:
        eligible = state.background is not None and state.active_background < limit
        if eligible and state.background.age_s >= self.max_background_wait_s:
            return "background"
        if state.interactive is not None:
            return "interactive"
        return "background" if eligible else None

    def decide(self, state: Snapshot) -> Decision:
        return Decision(self.choose(state, state.slots), state.slots)


@dataclass(frozen=True)
class DynamicBackgroundLimit(InteractivePriority):
    foreground_target_s: float = 0.25
    recovery_s: float = 2
    reserved_slots: int = 1
    pressured_reserved_slots: int = 2
    name = "dynamic"

    def __post_init__(self):
        super().__post_init__()
        if any(not math.isfinite(value) or value <= 0
               for value in (self.foreground_target_s, self.recovery_s)):
            raise ValueError("foreground target and recovery must be finite and positive")
        if not 0 <= self.reserved_slots <= self.pressured_reserved_slots:
            raise ValueError("background reservations must be nonnegative and ordered")

    def decide(self, state: Snapshot) -> Decision:
        recent_delay = max(
            (sample.admitted_at + self.recovery_s - state.now for sample in state.recent_interactive
             if sample.wait_s >= self.foreground_target_s),
            default=0,
        )
        waiting = state.interactive is not None and state.interactive.age_s >= self.foreground_target_s
        reserved = self.pressured_reserved_slots if waiting or recent_delay > 0 else self.reserved_slots
        limit = max(1, state.slots - reserved)
        return Decision(self.choose(state, limit), limit, recent_delay if recent_delay > 0 else None)
