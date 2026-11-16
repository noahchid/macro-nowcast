"""Wall-clock budgets for the nowcast's network work.

The daily job has a fixed time limit and sends the email after the nowcast, so every
refresh runs against a deadline: ``compute.refresh_sources`` has one overall budget, and
each refresher gets what is left of it. A refresher checks its ``Deadline`` before each
request and caps each request's timeout at the time remaining. Running out of time is an
error for that source (it is then stale), never an exception out of the run.
"""
from __future__ import annotations

import math
import time

import requests


class BudgetExceeded(Exception):
    """A refresh's time budget is spent."""


class Deadline:
    """``seconds`` from now on ``clock`` (``None``: no deadline)."""

    def __init__(self, seconds: float | None, clock=time.monotonic):
        self.clock = clock
        self.at = None if seconds is None else clock() + float(seconds)

    def remaining(self) -> float:
        return math.inf if self.at is None else self.at - self.clock()

    def expired(self) -> bool:
        return self.remaining() <= 0

    def check(self, what: str = "refresh") -> None:
        if self.expired():
            raise BudgetExceeded(f"{what}: time budget spent")

    def timeout(self, cap: float, what: str = "refresh") -> float:
        """A request timeout: ``cap``, cut to the time remaining (at least 1 s)."""
        self.check(what)
        return max(1.0, min(float(cap), self.remaining()))


class DeadlineSession:
    """A ``requests.Session`` stand-in for ``shared.vintage.PaginatedALFRED``: each ``get``
    checks the deadline and caps its timeout at the time remaining."""

    def __init__(self, deadline: Deadline, session=None):
        self.deadline = deadline
        self.session = session or requests.Session()

    def get(self, *args, timeout: float = 90, **kwargs):
        return self.session.get(*args, timeout=self.deadline.timeout(timeout, "ALFRED"), **kwargs)


class DeadlineFred:
    """Wraps an ALFRED client: ``get_series_all_releases`` raises ``BudgetExceeded`` once the
    deadline has passed; every other attribute (``api_key``, ``last_audit``) is the client's."""

    def __init__(self, fred, deadline: Deadline):
        self._fred, self._deadline = fred, deadline

    def get_series_all_releases(self, series_id):
        self._deadline.check("ALFRED")
        return self._fred.get_series_all_releases(series_id)

    def __getattr__(self, name):
        return getattr(self._fred, name)
