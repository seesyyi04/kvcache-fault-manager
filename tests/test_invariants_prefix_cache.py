# tests/test_invariants_prefix_cache.py

import json
import pytest

from detections.invariants_prefix_cache import (
    PrefixCacheDetector, ViolationEvent, ViolationSink,
    _block_size_of, _sample,
)

TEST_BLOCK_SIZE = 64

# test doubles

class ListSink:
    """In-memory sink: the reason these tests need no files."""
    def __init__(self): self.events = []
    def emit(self, ev): self.events.append(ev)
    def close(self): pass

class DummyRequest:
    def __init__(self, r_id="r1", n_tokens=100):
        self.request_id = r_id
        self.prompt_token_ids = list(range(n_tokens))

class DummyBlock:
    def __init__(self, b_id, ref_cnt=1, block_hash=None):
        self.block_id = b_id
        self.ref_cnt = ref_cnt
        self.block_hash = block_hash

class DummyKVM:
    def __init__(self, hash_map=None, block_size=TEST_BLOCK_SIZE):
        self.cached_block_hash_to_block = hash_map or {}
        self.block_size = block_size

def make_detector(kvm=None, block_size=TEST_BLOCK_SIZE, interval=1):
    sink = ListSink()
    detector = PrefixCacheDetector(
        kvm or DummyKVM(block_size=block_size),
        block_size=block_size, sink=sink, state_check_interval=interval,
    )
    return detector, sink

def ids(sink):
    return [e.check_pc_id for e in sink.events]

# PC01

def test_pc1_clean_is_silent():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(0)], 64)  # 64 % 64 == 0
    detector.on_step_boundary()
    assert ids(sink) == []

def test_pc1_fires_on_mid_block_resume():
    detector, sink = make_detector()
    # 96 = 1.5 blocks: PC-1 fires; PC-2 is gated off on unaligned counts
    detector.note_lookup(DummyRequest(), [DummyBlock(0), DummyBlock(1)], 96)
    detector.on_step_boundary()
    assert ids(sink) == ["PC01"]
    ev = sink.events[0]
    assert ev.evidence["remainder"] == 32
    assert ev.evidence["block_size"] == 64
    assert ev.evidence["n_computed"] == 96
    assert ev.request_id == "r1"

# PC02

def test_pc2_clean_is_silent():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(0), DummyBlock(1)], 128)
    detector.on_step_boundary()
    assert ids(sink) == []

def test_pc2_fires_over_aligned_with_positive_delta():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(0)], 128)  # 1 block, claims 128
    detector.on_step_boundary()
    assert ids(sink) == ["PC02"]
    ev = sink.events[0]
    assert ev.evidence["delta_tokens"] == 64
    assert ev.evidence["direction_hint"] == "over_aligned"
    assert ev.evidence["expected_from_blocks"] == 64

def test_pc2_fires_under_aligned_with_negative_delta():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(0), DummyBlock(1)], 64)
    detector.on_step_boundary()
    ev = sink.events[0]
    assert ev.check_pc_id == "PC02"
    assert ev.evidence["delta_tokens"] == -64
    assert ev.evidence["direction_hint"] == "under_aligned"
    assert ev.request_id == "r1" # catches class-vs-instance

def test_pc2_block_ids_are_sampled_for_long_prompts():
    detector, sink = make_detector()
    blocks = [DummyBlock(i) for i in range(100)]
    detector.note_lookup(DummyRequest(), blocks, 0)
    detector.on_step_boundary()
    assert len(sink.events[0].evidence["block_ids"]) == 16 # k=8 default in _sample

# PC03

def test_pc3_clean_hash_map_is_silent():
    block = DummyBlock(0, block_hash="AAA")
    detector, sink = make_detector(DummyKVM({"AAA": block}))
    detector.on_step_boundary()
    assert ids(sink) == []

def test_pc3_fires_on_key_value_hash_mismatch():
    block = DummyBlock(0, block_hash="AAA")
    detector, sink = make_detector(DummyKVM({"BBB": block}))
    detector.on_step_boundary()
    assert ids(sink) == ["PC03"]
    ev = sink.events[0]
    assert ev.block_id == 0
    assert ev.evidence["map_key_hash"] == repr("BBB")
    assert ev.evidence["block_hash"] == repr("AAA")

def test_pc3_skips_block_without_a_hash():
    block = DummyBlock(0, block_hash=None)
    detector, sink = make_detector(DummyKVM({"AAA": block}))
    detector.on_step_boundary()
    assert ids(sink) == []

# PC04

def test_pc4_fires_on_unpinned_cached_block():
    block = DummyBlock(0, ref_cnt=0, block_hash="AAA")
    detector, sink = make_detector(DummyKVM({"AAA": block}))
    detector.on_step_boundary()
    assert ids(sink) == ["PC04"]
    assert sink.events[0].evidence["ref_cnt"] == 0

def test_pc4_clean_when_pinned():
    block = DummyBlock(0, ref_cnt=1, block_hash="AAA")
    detector, sink = make_detector(DummyKVM({"AAA": block}))
    detector.on_step_boundary()
    assert ids(sink) == []

# behavior

def test_cache_miss_is_not_buffered():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [], 0)
    assert detector._pending == []

def test_pending_is_drained_each_step():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(0)], 96) # 1.5 blocks
    detector.on_step_boundary()
    assert detector._pending == []
    detector.on_step_boundary()
    assert ids(sink) == ["PC01"] # not re-emitted

def test_state_checks_gated_by_interval():
    detector, sink = make_detector(interval=3)
    calls = []
    detector._check_hash_map = lambda: calls.append("pc3")
    detector._check_cache_pinning = lambda: calls.append("pc4")
    for _ in range(7): # steps 0..6
        detector.on_step_boundary()
    assert calls.count("pc3") == 3 # steps 0,3,6
    assert calls.count("pc4") == 3

def test_safe_swallows_check_exceptions():
    detector, sink = make_detector(DummyKVM({"AAA": DummyBlock(0, block_hash="AAA")}))
    detector._check_hash_map = lambda: 1 / 0 # simulated vLLM rename
    detector._check_cache_pinning = lambda: None
    detector.on_step_boundary() # must not raise
    assert ids(sink) == []

def test_event_serializes_to_valid_json():
    ev = ViolationEvent(
        check_pc_id="PC02",
        step=3,
        timestamp=1.0,
        evidence={"delta_tokens": -4},
    )
    parsed = json.loads(ev.to_json())
    assert parsed["check_pc_id"] == "PC02"
    assert parsed["evidence"]["delta_tokens"] == -4

def test_sink_writes_one_json_object_per_line(tmp_path):
    path = tmp_path / "evidence.jsonl"
    sink = ViolationSink(str(path))
    sink.emit(ViolationEvent(check_pc_id="PC01", step=0, timestamp=0.0))
    sink.emit(ViolationEvent(check_pc_id="PC02", step=1, timestamp=0.0))
    sink.close()
    lines = path.read_text().strip().split("\n")
    assert len(lines) == 2
    assert [json.loads(l)["check_pc_id"] for l in lines] == ["PC01", "PC02"]

# helpers

def test_block_size_of_reads_v034_default_64():
    """vLLM v0.34.0 changed the default block size from 16 to 64.
    _block_size_of must read it from config, not assume a number."""
    class Spec: block_size = 64
    class Group: kv_cache_spec = Spec()
    class Cfg: kv_cache_groups = [Group()]
    class KVM: kv_cache_config = Cfg(); block_size = 64
    assert _block_size_of(KVM()) == 64

def test_block_size_of_prefers_kv_cache_config():
    class Spec: block_size = 128
    class Group: kv_cache_spec = Spec()
    class Cfg: kv_cache_groups = [Group()]
    class KVM: kv_cache_config = Cfg(); block_size = 64
    assert _block_size_of(KVM()) == 128 # config wins over attr

def test_block_size_of_falls_back_to_attr():
    class KVM: kv_cache_config = None; block_size = 64
    assert _block_size_of(KVM()) == 64

def test_sample_keeps_head_and_tail():
    assert _sample(list(range(100))) == list(range(8)) + list(range(92, 100))
    assert _sample([1, 2, 3]) == [1, 2, 3]