"""
Lets a running engine job stop early once it is cancelled.

The engine's worker installs a check for the job it is running. Adapters call raise_if_cancelled() from their
per-step hooks (sampler callbacks, optimisation loops, token stopping criteria), so a cancelled job stops at its
next step instead of running to the end and holding up the queue. Outside a job the call does nothing.
"""
import contextvars
from typing import Callable


class JobCancelled(Exception):
    """Raised inside a running job once it has been cancelled, to stop it at its next step."""


_cancel_check: contextvars.ContextVar[Callable[[], bool] | None] = contextvars.ContextVar(
    "job_cancel_check", default=None
)


def set_cancel_check(check: Callable[[], bool] | None) -> None:
    """Installs the check for the job running in the current context (None outside a job)."""
    _cancel_check.set(check)


def raise_if_cancelled() -> None:
    """Raises JobCancelled if the current job has been cancelled."""
    check = _cancel_check.get()
    if check is not None and check():
        raise JobCancelled("The job was cancelled.")
