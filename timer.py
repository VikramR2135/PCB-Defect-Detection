"""
utils/timer.py
---------------
Small context manager to measure elapsed wall-clock time for any stage
of the pipeline (preprocessing, detection, hybrid analysis, ...). Used
to populate the "Processing time" metric shown in the UI and PDF report.
"""

import time


class Timer:
    """
    Usage:
        with Timer() as t:
            do_something()
        print(t.elapsed_seconds)
    """

    def __enter__(self):
        self._start = time.perf_counter()
        self.elapsed_seconds = 0.0
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_seconds = time.perf_counter() - self._start
        return False  # don't suppress exceptions

    @property
    def elapsed_ms(self) -> float:
        return self.elapsed_seconds * 1000.0
