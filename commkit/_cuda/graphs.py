"""CUDA-graph replay of repeated GPU work (private).

Warm up once, capture, then replay.

Used by the block equalizers (one graph per kind of block) and the fiber
solver (one graph per span).  :class:`GraphRunner` owns a non-blocking
stream that every step runs on, eager or replayed, so a captured graph and
the eager work around it stay in order.  Per key, the first
:meth:`GraphRunner.run` runs the body eagerly (priming cuFFT plans and the
memory pool, so the capture allocates nothing), the second captures it and
every later call replays it: one launch instead of one per kernel.  A failed
capture raises: it means the body is not capturable (it allocates,
synchronizes or reads from the host), which is a bug to fix, not a
condition to run around.

The stream is one per device and thread, reused across runs: CuPy's memory
pool caches freed blocks per stream, so a fresh stream per call would grow
the pool by a run's working set on every call.

A body is capturable only if it reads and writes fixed buffers: a replay
repeats the captured addresses, so per-call inputs are staged into those
buffers outside the graph, or read at an offset the body takes from a
device buffer and advances itself (the block equalizers' block index).
Temporaries the body allocates during the capture are held until the runner
drops its graphs: freed back to CuPy's pool, their blocks would go to later
allocations that every replay then overwrites.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Hashable
from typing import Any

_local = threading.local()


def _stream() -> Any:
    """This thread's non-blocking stream on the current device."""
    import cupy as cp

    streams = _local.__dict__.setdefault("streams", {})
    device = cp.cuda.Device().id
    if device not in streams:
        streams[device] = cp.cuda.Stream(non_blocking=True)
    return streams[device]


class GraphRunner:
    """Runner of keyed bodies, eagerly or from captured CUDA graphs.

    Use it as a context manager around all the work of one run: entering
    orders the work queued so far before the runner's stream and makes that
    stream current; leaving synchronizes it.

    Parameters
    ----------
    name : str
        Prefix of the capture-failure error.
    enabled : bool
        Capture and replay; ``False`` runs every body eagerly on the current
        stream.
    """

    def __init__(self, name: str, enabled: bool) -> None:
        self.name = name
        self.enabled = enabled
        self._stream: Any = None
        self._entered = False
        self._graphs: dict[Hashable, Any] = {}
        # Per key, every allocation made while capturing it (see the module
        # docstring): kept from the pool for as long as the graph replays.
        self._held: dict[Hashable, list[Any]] = {}
        self._warmed: set[Hashable] = set()
        if enabled:
            self._stream = _stream()

    def __enter__(self) -> GraphRunner:
        if self._stream is not None:
            import cupy as cp

            ready = cp.cuda.Event()
            ready.record()  # on the caller's stream
            self._stream.wait_event(ready)
            self._stream.__enter__()
        self._entered = True
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            if self._stream is not None:
                try:
                    # Drain before leaving the stream so async buffers freed during
                    # unwinding are never reused on the restored caller stream.
                    if exc[0] is None:
                        self._stream.synchronize()
                    else:
                        with contextlib.suppress(Exception):
                            self._stream.synchronize()
                finally:
                    self._stream.__exit__(*exc)
        finally:
            self._entered = False

    def run(self, key: Hashable, body: Callable[[], Any]) -> Any:
        """Run ``body()`` for ``key``; ``None`` or ``False`` runs it eagerly.

        Returns what ``body`` returns, or ``None`` when a graph was replayed.
        """
        if not self.enabled or key is None or key is False:
            return body()
        if not self._entered:
            raise RuntimeError(
                f"{self.name}: GraphRunner must be entered with a 'with' statement"
            )
        if key in self._graphs:
            self._graphs[key].launch()
            return None
        if key not in self._warmed:
            self._warmed.add(key)
            return body()
        import cupy as cp

        allocate = cp.cuda.get_allocator()
        held: list[Any] = []

        def hold(size: int) -> Any:
            memory = allocate(size)
            held.append(memory)
            return memory

        self._stream.begin_capture()
        try:
            with cp.cuda.using_allocator(hold):
                out = body()
            graph = self._stream.end_capture()
        except Exception as exc:
            with contextlib.suppress(Exception):
                self._stream.end_capture()
            raise RuntimeError(
                f"{self.name}: CUDA-graph capture failed; the captured body must "
                "only launch work on fixed buffers"
            ) from exc
        except BaseException:
            with contextlib.suppress(Exception):
                self._stream.end_capture()
            raise
        self._graphs[key] = graph
        self._held[key] = held
        graph.launch()
        return out

    def disable(self) -> None:
        """Drop the captured graphs and run every later body eagerly."""
        self._graphs.clear()
        self._held.clear()
        self.enabled = False
