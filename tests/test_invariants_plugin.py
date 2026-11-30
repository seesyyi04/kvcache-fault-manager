# tests/test_invariants_plugin.py
"""
Wiring tests for the plugin. The plugin has almost no branches. This file verifies:
    1. The detector invariants patche the right class methods.
    2. The wrappers forward to detectors.
    3. The fan-out at the schedule boundary works.
    4. Every failure path is swallowed so serving never breaks.

A fake vllm module tree is installed in sys.modules so _install() runs without the
real vLLM or a GPU.
"""

import importlib
import sys
import types
import pytest

TEST_BLOCK_SIZE = 64

# helpers

class CallRecorder:
    """
    Counts calls.
    """
    def __init__(self):
        self.calls = 0
    def __call__(self, *a, **k):
        self.calls += 1

def raise_runtime_boom(*a, **k):
    """
    Stand-in for a failing collaborator.
    """
    raise RuntimeError("boom")

# Dummies

class DummyKVCacheManager:
    """
    Minimal stand-in for vllm's KVCacheManager.

    __init__ takes the (blocks, n_computed) the real manager would have computed, so
    the test can control what get_computed_blocks returns.
    """
    block_size = TEST_BLOCK_SIZE
    kv_cache_config = None

    def __init__(self, blocks=(), n_computed=TEST_BLOCK_SIZE):
        self._blocks = list(blocks)
        self._n_computed = n_computed

    def get_computed_blocks(self, request=None, *a, **k):
        return list(self._blocks), self._n_computed

class DummyScheduler:
    """
    Minimal stand-in for vllm's Scheduler; schedule() returns a sentinel.
    """
    def schedule(self, *a, **k):
        return ["scheduled"]

# Pristine method references, captured before any test patches the classes.
_OG_GCB = DummyKVCacheManager.get_computed_blocks
_OG_SCHEDULE = DummyScheduler.schedule

def injecting_get_computed_blocks(self, request=None, *a, **k):
    """
    Simulates an injection plugin's warper on get_computed_blocks.

    The real injector wraps the pristine method and returns a wrong n_computed
    (over/under/misaligned). Here we add one block's worth to model over-aligned,
    which is enough to distinguish pre- from post-injection at the detector.
    """
    blocks, n = _OG_GCB(self, request, *a, **k)
    return blocks, n + self.block_size

# builders

def build_vllm_modules(monkeypatch):
    """
    Install a minimal vllm module tree in sys.modules.

    Returns the fake classes. Parent module attributes are wired so 'import
    vllm.v1.core.x as y' resolves.
    """
    for name in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    kvm = types.ModuleType("vllm.v1.core.kv_cache_manager")
    sched = types.ModuleType("vllm.v1.core.sched.scheduler")
    kvm.KVCacheManager = DummyKVCacheManager
    sched.Scheduler = DummyScheduler
    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_manager", kvm)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", sched)
    sys.modules["vllm"].v1 = sys.modules["vllm.v1"]
    sys.modules["vllm.v1"].core = sys.modules["vllm.v1.core"]
    sys.modules["vllm.v1.core"].sched = sys.modules["vllm.v1.core.sched"]
    sys.modules["vllm.v1.core"].kv_cache_manager = kvm
    sys.modules["vllm.v1.core.sched"].scheduler = sched
    return DummyKVCacheManager, DummyScheduler

def restore_dummies():
    """
    Un-patche the fake classes' methods.

    The plugin patches by direct assignment inside _install(), which monkeypatch does not track.
    Restoring here huarateees a test that called _install() does not contaminate the next test with
    a stale wrapper.
    """
    DummyKVCacheManager.get_computed_blocks = _OG_GCB
    DummyScheduler.schedule = _OG_SCHEDULE

# fixtures

@pytest.fixture
def clean_dummies():
    """
    Every test starts and ends with the fake classes un-patched.
    """
    restore_dummies()
    yield
    restore_dummies()

@pytest.fixture
def dummy_vllm(clean_dummies, monkeypatch):
    """
    Install a vllm module tree;
    rreturns (DummyKVCacheManager, DummyScheduler).
    """
    return build_vllm_modules(monkeypatch)

@pytest.fixture
def plugin(dummy_vllm):
    """
    Fresh copy of the plugin module per test (resets module globals).
    """
    import detections.invariants_plugin
    importlib.reload(detections.invariants_plugin)
    yield detections.invariants_plugin
    importlib.reload(detections.invariants_plugin)

# install

def test_install_patches_both_consistency_points(plugin, dummy_vllm):
    DummyKVM, DummySched = dummy_vllm
    plugin._install()
    assert plugin._ORIGINAL_GCB is not None
    assert plugin._ORIGINAL_SCHEDULE is not None
    assert DummyKVM.get_computed_blocks.__name__ == "_patched_get_computed_blocks"
    assert DummySched.schedule.__name__ == "_patched_schedule"

def test_install_succeeds_without_scheduler_module(plugin, dummy_vllm, monkeypatch):
    monkeypatch.delitem(sys.modules, "vllm.v1.core.sched.scheduler", raising=False)
    monkeypatch.setitem(
        sys.modules, "vllm.v1.core.sched", types.ModuleType("vllm.v1.core.sched")
    )
    plugin._install() # must not raise
    assert plugin._ORIGINAL_GCB is not None
    assert plugin._ORIGINAL_SCHEDULE is None # no scheduler to patch

# forwarding

def test_patched_gcb_forwards_to_detector(plugin, dummy_vllm):
    DummyKVM, _ = dummy_vllm
    plugin._install()
    manager = DummyKVM(blocks=[object()], n_computed=TEST_BLOCK_SIZE)
    plugin._patched_get_computed_blocks(manager, request=object())
    detector = plugin._prefix_cache_detect
    assert detector is not None
    assert detector._pending and detector._pending[0][2] == TEST_BLOCK_SIZE

def test_patched_gcb_swallows_detector_errors(plugin, dummy_vllm, monkeypatch):
    DummyKVM, _ = dummy_vllm
    plugin._install()
    monkeypatch.setattr(
        plugin, "_ensure_prefix_cache_detector", raise_runtime_boom
    )
    manager = DummyKVM(blocks=[object()], n_computed=TEST_BLOCK_SIZE)
    result = plugin._patched_get_computed_blocks(manager, request=object())
    assert result is not None # original result still returned

def test_patched_schedule_fans_out_to_every_detector(plugin, dummy_vllm, monkeypatch):
    DummyKVM, DummySched = dummy_vllm
    plugin._install()
    manager = DummyKVM(blocks=[object()], n_computed=TEST_BLOCK_SIZE)
    plugin._patched_get_computed_blocks(manager, request=object())
    detector = plugin._prefix_cache_detect
    recorder = CallRecorder()
    monkeypatch.setattr(detector, "on_step_boundary", recorder)
    plugin._patched_schedule(DummySched())
    assert recorder.calls == 1

def test_patched_schedule_swallows_detector_errors(plugin, dummy_vllm, monkeypatch):
    DummyKVM, DummySched = dummy_vllm
    plugin._install()
    manager = DummyKVM(blocks=[object()], n_computed=TEST_BLOCK_SIZE)
    plugin._patched_get_computed_blocks(manager, request=object())
    monkeypatch.setattr(
        plugin._prefix_cache_detect, "on_step_boundary", raise_runtime_boom,
    )
    assert plugin._patched_schedule(DummySched()) == ["scheduled"] # must not raise

# ordering

def test_detector_sees_post_injection_value(plugin, dummy_vllm):
    """
    The central ordering contract.

    The injection plugin wraps get_computed_blocks first, then detection wraps second.
    Detection's wrapper must see the injection wrapper's return value, not the pristine
    one. Otherwise, PC02 is blind to over/under-aligned resume points in injected runs.
    """
    DummyKVM, _ = dummy_vllm
    # Injection plugin wraps first.
    DummyKVM.get_computed_blocks = injecting_get_computed_blocks
    # Detection plugin wraps second.
    plugin._install()
    manager = DummyKVM(blocks=[object()], n_computed=TEST_BLOCK_SIZE) # clean: 1 block, 64
    plugin._patched_get_computed_blocks(manager, request=object())
    detector = plugin._prefix_cache_detect
    # Injecting wrapper adds one block; detector must see 128, not 64
    assert detector._pending[0][2] == TEST_BLOCK_SIZE * 2

# lifecycle

def test_ensure_detector_is_a_singleton(plugin, dummy_vllm):
    DummyKVM, _ = dummy_vllm
    plugin._install()
    manager = DummyKVM()
    assert plugin._ensure_prefix_cache_detector(manager) is \
           plugin._ensure_prefix_cache_detector(manager)

def test_register_is_idempotent(plugin, dummy_vllm):
    plugin.register()
    plugin.register()
    assert plugin._installed is True

def test_register_swallows_install_failure(plugin, monkeypatch):
    monkeypatch.setattr(plugin, "_install", raise_runtime_boom)
    plugin.register() # must not raise
    assert plugin._installed is False

def test_register_does_not_consult_fault_mode(plugin, dummy_vllm, monkeypatch):
    monkeypatch.setenv("FAULT_MODE", "clean") # injection would bail here
    plugin.register()
    assert plugin._installed is True # detection stays on