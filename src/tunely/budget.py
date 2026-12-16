"""Hard limits on time and spend.

The guarantee ("automation never exceeds time and spend limits") is enforced
here, below the automation agent, so that no policy, user op or bug in a
strategy can break it:

  * **Spend.** Every paid action reserves its worst-case cost *before* it
    happens (an LLM call reserves prompt tokens + ``max_tokens`` at list price;
    a GPU chunk reserves its projected seconds at the GPU hourly rate). If the
    reservation does not fit in what is left, it is refused and the action
    never runs. After the action the reservation is settled at the actual cost,
    which is never above the reservation.
  * **Time.** The scheduler only starts a chunk if its projected duration fits
    in the time left, and every task gets a ``should_stop`` hook that fires at
    the deadline, so long-running chunks are cut short.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass


class BudgetExhausted(Exception):
    """An action was refused because it could exceed a hard limit."""


@dataclass
class Budget:
    max_cost_usd: float | None = None
    max_minutes: float | None = None
    #: price of the compute you are running on, if spend should include it
    #: (e.g. 0.35 for a rented T4). RAG API spend is metered per call regardless.
    compute_usd_per_hour: float = 0.0

    @property
    def max_seconds(self) -> float | None:
        return None if self.max_minutes is None else self.max_minutes * 60.0

    def to_dict(self) -> dict:
        return asdict(self)


class Reservation:
    __slots__ = ("amount", "settled")

    def __init__(self, amount: float):
        self.amount = amount
        self.settled = False


class BudgetGuard:
    def __init__(self, budget: Budget | None = None, already_spent: float = 0.0,
                 already_elapsed: float = 0.0):
        self.budget = budget or Budget()
        self._lock = threading.Lock()
        self.spent = already_spent
        self.reserved = 0.0
        self._t0 = time.monotonic() - already_elapsed

    # ------------------------------------------------------------------ time

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def time_left(self) -> float | None:
        limit = self.budget.max_seconds
        return None if limit is None else max(0.0, limit - self.elapsed)

    def out_of_time(self) -> bool:
        left = self.time_left()
        return left is not None and left <= 0

    # ------------------------------------------------------------------ money

    def money_left(self) -> float | None:
        limit = self.budget.max_cost_usd
        if limit is None:
            return None
        with self._lock:
            return max(0.0, limit - self.spent - self.reserved)

    def reserve(self, amount: float) -> Reservation:
        """Reserve ``amount`` USD or raise ``BudgetExhausted``."""
        amount = max(0.0, float(amount))
        with self._lock:
            limit = self.budget.max_cost_usd
            if limit is not None and self.spent + self.reserved + amount > limit + 1e-12:
                raise BudgetExhausted(
                    f"spend limit ${limit:.4f}: spent ${self.spent:.4f}, reserved ${self.reserved:.4f}, "
                    f"next action needs up to ${amount:.4f}"
                )
            self.reserved += amount
            return Reservation(amount)

    def settle(self, reservation: Reservation, actual: float) -> float:
        """Release a reservation and record the actual spend (capped at the reservation)."""
        with self._lock:
            if reservation.settled:
                return 0.0
            reservation.settled = True
            self.reserved -= reservation.amount
            charged = min(max(0.0, float(actual)), reservation.amount)
            self.spent += charged
            return charged

    def charge_free(self, actual: float) -> None:
        """Record spend that needed no reservation (only allowed with no spend limit)."""
        with self._lock:
            if self.budget.max_cost_usd is not None and actual > 0:
                raise BudgetExhausted("unreserved spend is not allowed under a spend limit")
            self.spent += max(0.0, actual)

    def force_charge(self, actual: float) -> None:
        """Record spend that already happened outside a reservation (reported, never hidden)."""
        with self._lock:
            self.spent += max(0.0, actual)

    # ------------------------------------------------------------------ scheduling

    def can_start(self, projected_seconds: float | None) -> tuple[bool, str]:
        if self.out_of_time():
            return False, "time limit reached"
        left = self.time_left()
        if left is not None and projected_seconds is not None and projected_seconds > left:
            return False, (f"next chunk is projected to take {projected_seconds:.1f}s "
                           f"but only {left:.1f}s are left")
        money = self.money_left()
        if money is not None and money <= 0:
            return False, "spend limit reached"
        return True, ""

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "spent_usd": self.spent,
                "reserved_usd": self.reserved,
                "elapsed_s": self.elapsed,
                "max_cost_usd": self.budget.max_cost_usd,
                "max_seconds": self.budget.max_seconds,
            }


class TaskMeter:
    """The budget as one task sees it: reserves through the shared guard and
    remembers how much this task actually spent."""

    def __init__(self, guard: BudgetGuard):
        self.guard = guard
        self.spent = 0.0
        self._lock = threading.Lock()

    def reserve(self, amount: float) -> Reservation:
        return self.guard.reserve(amount)

    def settle(self, reservation: Reservation, actual: float) -> float:
        charged = self.guard.settle(reservation, actual)
        excess = max(0.0, float(actual) - reservation.amount)
        if excess > 1e-12:
            # Should not happen (reservations are worst-case), but never hide real spend.
            import logging

            logging.getLogger("tunely").warning(
                "an action cost $%.6f more than its worst-case reservation; recording the real amount", excess)
            self.guard.force_charge(excess)
            charged += excess
        with self._lock:
            self.spent += charged
        return charged

    def metered(self, max_cost: float, action, cost_of=lambda result: 0.0):
        """Run ``action()`` under a reservation of ``max_cost``; settle with ``cost_of(result)``.
        If the action raises, the reservation is released at zero spend (it is the
        caller's job to report a failed-but-billed call as billed)."""
        res = self.reserve(max_cost)
        try:
            result = action()
        except BaseException:
            self.settle(res, 0.0)
            raise
        self.settle(res, cost_of(result))
        return result

    def time_left(self) -> float | None:
        return self.guard.time_left()

    def money_left(self) -> float | None:
        return self.guard.money_left()
