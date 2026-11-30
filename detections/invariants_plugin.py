# invariants_plugin.py
"""
vLLM general plugin that installs the detection layer.
Registered in pyproject.toml under [project.entry-points."vllm.general_plugins"].

vLLM calls register() in every process it starts (API server, engine core, GPU
workers). Only the engine-core process hosts the scheduler and the KV cache manager,
so that is the only process where the prefix-cache detector is actually wired and
emits events. Everywhere else register() installs a no-op observer.

This file contains NO invariant logic. The purpose of this file is to:
    1. Patche the vLLM methods that mark consistency points.
    2. Forwards observations to the detector modules (invariants_*.py)

Ordering vs. the injection plugin:
Detection must see the post-injection return value of get_computed_blocks. Because
both plugins wrap the same class method, the last on einstalled wraps the first. The
detection entry point must therefore be listed after the injection entry point in
pyproject.toml. If the order is wrong the failure is visible and benign. e.g. in an
injected run, PC02 will not fire because it reads the pre-injection value. Fix by
reordering the entry-point table.

Environment variables (read at lazy init):
DETECTION_LOG_PATH - JSONL output (default ./detection_events.jsonl)
DETECTION_STATE_CHECK_INTERVAL - run PC03 / PC04 every N steps (default N=1)

How to add the next subsystem
-----------------------------
1. Add invariants_<subsystem>.py exporting a <Subsystem>Detector class
   with the same two-method contract (note_* + on_step_boundary).
2. In this file, add one _patched_* wrapper that calls note_*, and one
   _ensure_<subsystem>_detector() helper. Append the instance to
   _detectors. _patched_schedule already fans out to every detector.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
import traceback

from .invariants_prefix_cache import PrefixCacheDetector, _block_size_of

# Plugin state -------------------------- ...
_installed = False
_install_lock = threading.Lock()

# Only entry per active detector, in stall order.
# _patched_schedule fans out on_step_boundary() to all of them at every step boundary.
_detectors = []
_prefix_cache_detect = None # Optional[PrefixCacheDetector]

_ORIGINAL_GCB = None
_ORIGINAL_SCHEDULE = None

_reported = set()

def _report_once(where, exception):
    sig = (where, type(exception).__name__)
    if sig in _reported:
        return
    _reported.add(sig)
    tb = "".join(traceback.format_exception_only(type(exception), exception)).strip()
    print(f"[invariants_plugin.py] {where} failed pid={os.getpid()} (reported once): {tb}",
          file=sys.stderr, flush=True)
    detector = _prefix_cache_detect
    if detector is not None:
        try:
            detector._record_error(f"plugin:{where}", exception)
        except Exception:
            pass

# Entry point
def register():
    """
    Called by vLLM in every process it starts.
    Always attemp to install: detection is meant to be on in clean and injected runs
    alike, so unlike the injection plugin it does not consult FAULT_MODE. If install
    fails (e.g. a worker process without the scheduler), log and move on.
    Detection must NEVER break serving.
    """
    global _installed
    if _installed:
        return
    with _install_lock:
        if _installed:
            return
        try:
            _install()
            _installed = True
        except Exception as e:
            print(
                f"[invariants_plugin.py] install skipped pid={os.getpid()} "
                f"({type(e).__name__}: {e})",
                flush=True,
            )

# Install: patch the consistency points
def _install():
    global _ORIGINAL_GCB, _ORIGINAL_SCHEDULE
    import vllm.v1.core.kv_cache_manager as kvm

    # consistency point 1: prefix-cache lookup (hot path)
    _ORIGINAL_GCB = kvm.KVCacheManager.get_computed_blocks
    kvm.KVCacheManager.get_computed_blocks = _patched_get_computed_blocks

    # consistency point 2: end of scheduler step
    Scheduler = None
    try:
        from vllm.v1.core.sched.scheduler import Scheduler # noqa: F811
    except Exception:
        Scheduler = None
    if Scheduler is not None and hasattr(Scheduler, "schedule"):
        _ORIGINAL_SCHEDULE = Scheduler.schedule
        Scheduler.schedule = _patched_schedule

    print(
        f"[invariants_plugin.py] detection installed pid={os.getpid()}",
        flush=True,
    )

# Patched methods: forward to teh detectors
def _patched_get_computed_blocks(self, *args, **kwargs):
    """
    Wrap the real get_computed_blocks so detection sees its result.

    Calls the wrapped function first, then forwards (request, blocks, n_computed) to
    the prefix-cache detector. This function never raises; any failure here is swallowed
    so serving continues.
    """
    result = _ORIGINAL_GCB(self, *args, **kwargs)
    try:
        det = _ensure_prefix_cache_detector(self)
        request = args[0] if args else kwargs.get("request")
        blocks, n_computed = result[0], result[1]
        boundary = result[2] if len(result) > 2 else None
        det.note_lookup(request, blocks, n_computed, shared_prefix_boundary=boundary)
    except Exception as e:
        _report_once("get_computed_blocks", e)
    return result

def _fan_out(aborted=None):
    for det in list(_detectors):
        try:
            det.on_step_boundary(aborted=aborted)
        except Exception as e:
            _report_once("on_step_boundary", e)

def _patched_schedule(self, *args, **kwargs):
    """
    Wrap Scheduler.schedule so detectors run at the step boundary.

    The boundary is after the scheduler has finished its state update, which is exactly
    when invariants may be checked safely. Fan out to every active detector so a future
    subsystem does not have to add its own schedule wrapper.
    """
    try:
        out = _ORIGINAL_SCHEDULE(self, *args, **kwargs)
    except BaseException as e:
        _fan_out(aborted=f"{type(e).__name__}: {e}")
        raise
    _fan_out()
    return out

# Lazy detector construction
def _shutdown(detector):
    try:
        detector.finalize()
    except Exception:
        pass
    try:
        detector.sink.close()
    except Exception:
        pass

def _ensure_prefix_cache_detector(manager):
    """
    Create the prefix-cache detector on first use.

    The detector needs the manager instance (for live hash-map state) and the block
    size, neither of which exists at plugin install time. The first get_computed_blocks
    call is the earliest point where both are available and a scheduler step is about
    to run.
    """
    global _prefix_cache_detect
    if _prefix_cache_detect is not None:
        return _prefix_cache_detect
    with _install_lock:
        if _prefix_cache_detect is None:
            detector = PrefixCacheDetector(
                manager,
                _block_size_of(manager),
                state_check_interval=int(os.environ.get("DETECTION_STATE_CHECK_INTERVAL", "1")),
                coverage_interval=int(os.environ.get("DETECTION_COVERAGE_INTERVAL", "100")),
            )
            _detectors.append(detector)
            atexit.register(_shutdown, detector)
            _prefix_cache_detect = detector
    return _prefix_cache_detect
