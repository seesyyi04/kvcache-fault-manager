# tests/test_e2e_vllm_v034.py
"""
Injection -> detection -> classification/scoping against the REAL vLLM v0.34
KVCacheManager / BlockPool / Request (CPU only, no model, no GPU).

The plugin unit tests use dummies that return a 2-tuple and a flat block list. Real
v0.34 returns (KVCacheBlocks, n, shared_prefix_boundary), which the old plugin could
not unpack; the error was swallowed and the detector never saw a lookup. These tests
exist so that class of mismatch fails loudly.

Skipped automatically if vLLM is not importable.
"""
import importlib
import json

import pytest

kvm_mod = pytest.importorskip("vllm.v1.core.kv_cache_manager")
torch = pytest.importorskip("torch")

from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec)
from vllm.v1.request import Request  # noqa: E402

try:
    from classification.classify import diagnose  # noqa: E402
except ModuleNotFoundError:  # classification not in the repo yet: test detection only
    diagnose = None

BS = 16
COMMON = [i for i in range(3) for _ in range(BS)]  # 3 full shared blocks = 48 tokens
_PRISTINE_GCB = KVCacheManager.get_computed_blocks


# helpers ------------------------------------------------------------------------------------
def make_manager(num_blocks=16):
    init_none_hash(sha256)
    cfg = KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], FullAttentionSpec(
            block_size=BS, num_kv_heads=1, head_size=1, dtype=torch.float32))])
    return KVCacheManager(cfg, max_model_len=8192, enable_caching=True,
                          hash_block_size=BS, scheduler_block_size=BS)


def make_request(rid, tokens):
    sp = SamplingParams(max_tokens=17)
    sp.update_from_generation_config({}, eos_token_id=100)
    return Request(request_id=rid, prompt_token_ids=tokens, mm_features=None,
                   sampling_params=sp, pooling_params=None, lora_request=None,
                   cache_salt=None, block_hasher=get_request_block_hasher(BS, sha256, 0))


def admit(manager, req):
    """What the scheduler does for a waiting request: lookup, then allocate."""
    blocks, n, _ = manager.get_computed_blocks(req)
    out = manager.allocate_slots(req, req.num_tokens - n, n, blocks)
    return n, out


def read_events(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


# Resume-point shift applied by injected_get_computed_blocks; tests set it with
# monkeypatch.setitem so it is restored after each test.
_INJECTION = {"delta": 0}


def injected_get_computed_blocks(self, request, *a, **k):
    """Stand-in for the FID01 injection plugin: shift the resume point by _INJECTION["delta"]."""
    blocks, n, boundary = _PRISTINE_GCB(self, request, *a, **k)
    if n > 0:
        n += _INJECTION["delta"]
    return blocks, n, boundary  # must stay a 3-tuple: the scheduler unpacks three


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("DETECTION_LOG_PATH", str(log))
    monkeypatch.setenv("DETECTION_COVERAGE_INTERVAL", "1")
    KVCacheManager.get_computed_blocks = _PRISTINE_GCB
    import detections.invariants_plugin as p
    importlib.reload(p)
    p.log_path = log
    yield p
    for det in list(p._detectors):
        p._shutdown(det)
    KVCacheManager.get_computed_blocks = _PRISTINE_GCB
    from vllm.v1.core.sched.scheduler import Scheduler
    if p._ORIGINAL_SCHEDULE is not None:
        Scheduler.schedule = p._ORIGINAL_SCHEDULE
    importlib.reload(p)


def finish(plugin):
    for det in list(plugin._detectors):
        plugin._shutdown(det)
    events = read_events(plugin.log_path)
    return events, (diagnose(events) if diagnose is not None else None)


def violations(events):
    return [e for e in events if e["record_type"] == "violation"]


# clean runs: zero violations is the bar -------------------------------------------------
def test_clean_run_has_full_coverage_and_no_violations(plugin):
    plugin._install()
    m = make_manager()
    r0 = make_request("r0", COMMON + [3] * 7)
    admit(m, r0)
    plugin._fan_out()
    r1 = make_request("r1", COMMON + [4] * 5)
    n, _ = admit(m, r1)
    assert n == 3 * BS  # a real prefix hit happened
    plugin._fan_out()
    # r0 finishes: its cached blocks drop to ref_cnt 0 and sit in the free queue.
    # That is legal lazy-eviction state; the old PC04 flagged it.
    m.free(r0)
    plugin._fan_out()

    events, diags = finish(plugin)
    assert violations(events) == []
    header = next(e for e in events if e["record_type"] == "run_header")
    assert all(header["capabilities"].values()), header["capabilities"]
    final = [e for e in events if e["record_type"] == "coverage" and e["final"]][-1]
    assert final["lookups_seen"] >= 1
    for c in ("PC03", "PC04"):
        assert final["checks"][c]["items"] > 0 and final["checks"][c]["errors"] == 0
    assert not [e for e in events if e["record_type"] == "detector_error"]
    if diags is None:
        return
    assert [d for d in diags if d["record_type"] == "diagnosis"] == []


# FID01-style resume-point faults ----------------------------------------------------------
@pytest.mark.parametrize("delta,mode,meaning", [
    (+BS, "over_claim", "assumed_cached_not_computed"),
    (-BS, "under_claim", "recomputed_unnecessarily"),
    (+1, "misaligned", "assumed_cached_not_computed"),
])
def test_resume_point_fault_e2e(plugin, monkeypatch, delta, mode, meaning):
    monkeypatch.setitem(_INJECTION, "delta", delta)
    KVCacheManager.get_computed_blocks = injected_get_computed_blocks  # injection wraps first
    plugin._install()                                          # detection wraps second
    m = make_manager()
    admit(m, make_request("r0", COMMON + [3] * 7))
    plugin._fan_out()

    r1 = make_request("r1", COMMON + [4] * 20)
    blocks, n, _ = m.get_computed_blocks(r1)
    assert n == 3 * BS + delta
    try:  # what vLLM does with the bad resume point is part of the fault's behaviour
        m.allocate_slots(r1, r1.num_tokens - n, n, blocks)
        raised = None
    except BaseException as e:  # noqa: BLE001
        raised = f"{type(e).__name__}: {e}"
    plugin._fan_out(aborted=raised)

    events, diags = finish(plugin)
    v = violations(events)
    assert v and v[0]["request_id"] == "r1"
    assert v[0]["evidence"]["kind"] == mode
    assert v[0]["evidence"]["schedule_raised"] is (raised is not None)
    if diags is None:
        return
    d = [x for x in diags if x["record_type"] == "diagnosis"]
    assert len(d) == 1
    d = d[0]
    assert (d["fault_class"], d["mode"]) == ("RESUME_POINT_FAULT", mode)
    assert d["scope"]["requests"] == ["r1"]
    tr = d["scope"]["token_ranges"][0]
    assert tr["meaning"] == meaning and {tr["start"], tr["end"]} == {3 * BS, 3 * BS + delta}
    print(f"\n[{mode}] allocate_slots -> {raised or 'accepted silently'}; "
          f"diagnosis={d['fault_class']}/{d['mode']} conf={d['confidence']} "
          f"failure_mode={d['failure_mode']} scope={d['scope']['token_ranges']}")


# premature free (block lifetime) ----------------------------------------------------------
@pytest.mark.parametrize("decrement,kind", [
    (True, "ref_cnt_below_holders"),   # freed: ref dropped to 0, still in r0's table
    (False, "referenced_but_free"),    # on the free queue while ref_cnt > 0
])
def test_premature_free_is_block_lifetime_fault(plugin, decrement, kind):
    plugin._install()
    m = make_manager()
    r0 = make_request("r0", COMMON + [3] * 7)
    admit(m, r0)
    plugin._fan_out()
    # Inject: drop r0's reference on its first block and put it on the free queue
    # while r0's block table still points at it.
    blk = m.coordinator.single_type_managers[0].req_to_blocks["r0"][0]
    if decrement:
        blk.ref_cnt -= 1
    m.block_pool.free_block_queue.append(blk)
    plugin._fan_out()
    plugin._fan_out()  # persists: should not re-emit every step

    events, diags = finish(plugin)
    v = violations(events)
    assert len(v) == 1 and v[0]["check_pc_id"] == "PC04"
    assert v[0]["evidence"]["kind"] == kind
    assert v[0]["evidence"]["holders"] == ["r0"] and v[0]["block_id"] == blk.block_id
    if diags is None:
        return
    d = [x for x in diags if x["record_type"] == "diagnosis"][0]
    assert d["fault_class"] == "BLOCK_LIFETIME_FAULT"
    assert d["scope"]["requests"] == ["r0"] and d["scope"]["blocks"] == [blk.block_id]
    assert d["persistence"] == "persistent"
    assert d["recovery_hint"] == "quarantine_blocks_and_recompute_holders"