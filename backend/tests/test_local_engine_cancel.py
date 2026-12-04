import asyncio
import queue
import sys
import threading
import time
import unittest
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from engine.cancellation import JobCancelled, raise_if_cancelled, set_cancel_check
from engine.local_engine import LocalEngine


class _BlockingEngine(LocalEngine):
    """A LocalEngine with only its job queue set up (no encoders) and an operation the test controls."""

    def __init__(self):
        self.job_queue = queue.Queue()
        self.job_statuses = {}
        self.job_status_lock = threading.Lock()
        self.is_sleeping = False
        self.idle_timeout = 60
        self.started = threading.Event()
        self.release = threading.Event()
        self.fail = False
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

    async def _block_logic(self, **kwargs):
        self._report_stage("Loading weights...")
        self.started.set()
        self.release.wait(timeout=5)
        if self.fail:
            raise RuntimeError("boom")
        return "result"

    async def _steps_logic(self, **kwargs):
        """Runs many short steps, checking for cancellation after each like an adapter's sampler callback."""
        self.steps_run = 0
        self.started.set()
        for _ in range(500):
            raise_if_cancelled()
            self.steps_run += 1
            time.sleep(0.01)
        return "result"


class TestLocalEngineCancel(unittest.TestCase):
    def setUp(self):
        self.engine = _BlockingEngine()

    def _run(self, job_id):
        asyncio.run(self.engine.execute("block", job_id=job_id))

    def _status(self, job_id):
        return asyncio.run(self.engine.get_job_status(job_id))

    def _finish(self):
        self.engine.release.set()
        self.engine.job_queue.join()

    def test_completes_normally(self):
        self._run("job")
        self._finish()
        status = self._status("job")
        # The engine reports its compute time, which the host records on the artifacts
        self.assertGreaterEqual(status.pop("elapsed_seconds"), 0)
        self.assertEqual(status, {"status": "completed", "result": "result"})

    def test_running_job_reports_its_stage(self):
        self._run("job")
        self.assertTrue(self.engine.started.wait(timeout=5))
        self.assertEqual(
            self._status("job"), {"status": "running", "progress": {"description": "Loading weights..."}}
        )
        self._finish()

    def test_stage_reported_outside_a_job_is_ignored(self):
        self.engine._report_stage("Loading weights...")
        self.assertEqual(self.engine.job_statuses, {})

    def test_cancelled_while_running_stays_cancelled(self):
        self._run("job")
        self.assertTrue(self.engine.started.wait(timeout=5))
        asyncio.run(self.engine.cancel_job("job"))
        self._finish()
        self.assertEqual(self._status("job"), {"status": "cancelled"})

    def test_failure_after_cancel_stays_cancelled(self):
        self.engine.fail = True
        self._run("job")
        self.assertTrue(self.engine.started.wait(timeout=5))
        asyncio.run(self.engine.cancel_job("job"))
        self._finish()
        self.assertEqual(self._status("job"), {"status": "cancelled"})

    def test_cancelled_while_queued_never_runs(self):
        self._run("first")
        self.assertTrue(self.engine.started.wait(timeout=5))
        self._run("second")
        asyncio.run(self.engine.cancel_job("second"))
        self.engine.started.clear()
        self._finish()
        self.assertFalse(self.engine.started.is_set())
        self.assertEqual(self._status("first")["status"], "completed")
        self.assertEqual(self._status("second"), {"status": "cancelled"})

    def test_cancel_interrupts_a_running_job_at_its_next_step(self):
        asyncio.run(self.engine.execute("steps", job_id="job"))
        self.assertTrue(self.engine.started.wait(timeout=5))
        asyncio.run(self.engine.cancel_job("job"))
        started = time.perf_counter()
        self.engine.job_queue.join()
        # The 500 steps would take about 5 s; the job stops within a step or two of the cancel
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertLess(self.engine.steps_run, 500)
        self.assertEqual(self._status("job"), {"status": "cancelled"})

    def test_next_job_is_not_affected_by_a_cancelled_one(self):
        asyncio.run(self.engine.execute("steps", job_id="first"))
        self.assertTrue(self.engine.started.wait(timeout=5))
        self._run("second")
        asyncio.run(self.engine.cancel_job("first"))
        self._finish()
        self.assertEqual(self._status("first"), {"status": "cancelled"})
        self.assertEqual(self._status("second")["status"], "completed")


class TestRaiseIfCancelled(unittest.TestCase):
    def tearDown(self):
        set_cancel_check(None)

    def test_does_nothing_outside_a_job(self):
        set_cancel_check(None)
        raise_if_cancelled()

    def test_raises_once_the_check_reports_cancelled(self):
        cancelled = False
        set_cancel_check(lambda: cancelled)
        raise_if_cancelled()
        cancelled = True
        with self.assertRaises(JobCancelled):
            raise_if_cancelled()


if __name__ == "__main__":
    unittest.main()
