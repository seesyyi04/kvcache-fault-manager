# tests/test_invariants_prefix_cache.py

import json
import pytest

from detections.invariants_prefix_cache import (
    PrefixCacheDetector, ViolationEvent, ViolationSink,
    _block_size_of, _flatten_blocks, _ids,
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

# Any non-None prev_free_block means "in the free queue" (v0.34 links members to sentinels).
FREE_QUEUE_SENTINEL = object()

class DummyBlock:
    def __init__(self, b_id, ref_cnt=1, block_hash=None, in_free=False):
        self.block_id = b_id
        self.ref_cnt = ref_cnt
        self.block_hash = block_hash
        self.is_null = False
        self.prev_free_block = FREE_QUEUE_SENTINEL if in_free else None

class DummyIndex:
    """
    Mirrors v0.34 BlockHashToBlockMap: one block id per key in _cache, every id of a
    duplicated key in _dup_ids. entries: {key: block_id or [block_id, ...]}.
    """
    def __init__(self, entries=None):
        self._cache = {}
        self._dup_ids = {}
        for key, b_ids in (entries or {}).items():
            b_ids = b_ids if isinstance(b_ids, list) else [b_ids]
            self._cache[key] = b_ids[0]
            if len(b_ids) > 1:
                self._dup_ids[key] = {b: None for b in b_ids}

    def contain(self, key, block_id):
        dup = self._dup_ids.get(key)
        if dup is not None:
            return block_id in dup
        return self._cache.get(key) == block_id

class DummyPool:
    """
    Mirrors v0.34 BlockPool: blocks indexed by block_id, the index, secondary hashes.
    """
    def __init__(self, blocks=(), index=None, secondary=None):
        self.blocks = list(blocks)
        self.cached_block_hash_to_block = index or DummyIndex()
        self.cached_block_hashes_by_block = secondary or {}

class DummySingleTypeManager:
    def __init__(self, req_to_blocks=None):
        self.req_to_blocks = req_to_blocks or {}

class DummyCoordinator:
    def __init__(self, managers):
        self.single_type_managers = managers

class DummyKVM:
    """
    v0.34 layout: kv_manager.block_pool and kv_manager.coordinator.single_type_managers.
    Defaults to an empty, consistent pool so PC01/PC02 tests see no state violations.
    """
    def __init__(self, blocks=(), index=None, req_to_blocks=None, secondary=None,
                 block_size=TEST_BLOCK_SIZE):
        self.block_pool = DummyPool(blocks, index, secondary)
        self.coordinator = DummyCoordinator([DummySingleTypeManager(req_to_blocks)])
        self.block_size = block_size

class DummyKVCacheBlocks:
    """v0.34 get_computed_blocks returns this shape: .blocks is one sequence per group."""
    def __init__(self, *groups):
        self.blocks = tuple(groups)

class CallRecorder:
    """Counts calls; accepts any arguments (the detector passes `seen`)."""
    def __init__(self):
        self.calls = 0
    def __call__(self, *a, **k):
        self.calls += 1

def raise_zero_division(*a, **k):
    """Stand-in for a check that breaks after a vLLM internal rename."""
    return 1 / 0

def make_detector(kvm=None, block_size=TEST_BLOCK_SIZE, interval=1, repeat_every=100):
    sink = ListSink()
    detector = PrefixCacheDetector(
        kvm or DummyKVM(block_size=block_size),
        block_size=block_size, sink=sink, state_check_interval=interval,
        repeat_every=repeat_every,
    )
    return detector, sink

def violations(sink):
    """The detector also emits dict records (run_header, coverage, ...); keep violations."""
    return [e for e in sink.events if isinstance(e, ViolationEvent)]

def ids(sink):
    return [e.check_pc_id for e in violations(sink)]

def kinds(sink):
    return [e.evidence["kind"] for e in violations(sink)]

def records(sink, record_type):
    return [e for e in sink.events if isinstance(e, dict) and e.get("record_type") == record_type]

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
    ev = violations(sink)[0]
    assert ev.evidence["kind"] == "misaligned"
    assert ev.evidence["remainder"] == 32
    assert ev.evidence["block_size"] == 64
    assert ev.evidence["n_computed"] == 96
    assert ev.request_id == "r1"
    assert ev.key == "PC01:r1:96"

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
    ev = violations(sink)[0]
    assert ev.evidence["kind"] == "over_claim"
    assert ev.evidence["delta_tokens"] == 64
    assert ev.evidence["direction_hint"] == "over_aligned"
    assert ev.evidence["expected_from_blocks"] == 64

def test_pc2_fires_under_aligned_with_negative_delta():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(0), DummyBlock(1)], 64)
    detector.on_step_boundary()
    ev = violations(sink)[0]
    assert ev.check_pc_id == "PC02"
    assert ev.evidence["kind"] == "under_claim"
    assert ev.evidence["delta_tokens"] == -64
    assert ev.evidence["direction_hint"] == "under_aligned"
    assert ev.request_id == "r1" # catches class-vs-instance

def test_pc2_block_ids_kept_in_full_up_to_cap():
    """Scoping needs every block id, so _sample was replaced by _ids (cap 256)."""
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(i) for i in range(100)], 0)
    detector.note_lookup(DummyRequest("r2"), [DummyBlock(i) for i in range(300)], 0)
    detector.on_step_boundary()
    short, long = violations(sink)
    assert short.evidence["block_ids"] == list(range(100))
    assert short.evidence["block_ids_truncated"] is False
    assert len(long.evidence["block_ids"]) == 256
    assert long.evidence["block_ids_truncated"] is True

def test_pc2_skipped_for_multi_group_geometry():
    detector, sink = make_detector()
    lookup = DummyKVCacheBlocks([DummyBlock(0)], [DummyBlock(1)])  # two KV-cache groups
    detector.note_lookup(DummyRequest(), lookup, 128)
    detector.on_step_boundary()
    assert ids(sink) == []
    assert detector._cov["PC02"]["skipped"] == 1

# PC03

def test_pc3_clean_hash_map_is_silent():
    block = DummyBlock(0, block_hash="AAA")
    detector, sink = make_detector(DummyKVM([block], DummyIndex({"AAA": 0})))
    detector.on_step_boundary()
    assert ids(sink) == []

def test_pc3_fires_on_key_value_hash_mismatch():
    # Index says "BBB" -> block 0, but block 0's hash is "AAA". Both directions break:
    # block 0 is not reachable under its own hash, and the entry's key is wrong.
    block = DummyBlock(0, block_hash="AAA")
    detector, sink = make_detector(DummyKVM([block], DummyIndex({"BBB": 0})))
    detector.on_step_boundary()
    assert ids(sink) == ["PC03", "PC03"]
    assert kinds(sink) == ["block_not_indexed", "index_key_mismatch"]
    ev = violations(sink)[1]
    assert ev.block_id == 0
    assert ev.evidence["map_key_hash"] == repr("BBB")
    assert ev.evidence["block_hash"] == repr("AAA")

def test_pc3_fires_on_index_entry_to_unhashed_block():
    """Changed: an index entry pointing at a block with no hash is now a violation."""
    block = DummyBlock(0, block_hash=None)
    detector, sink = make_detector(DummyKVM([block], DummyIndex({"AAA": 0})))
    detector.on_step_boundary()
    assert ids(sink) == ["PC03"]
    assert kinds(sink) == ["index_points_to_unhashed_block"]

def test_pc3_unhashed_block_outside_the_index_is_silent():
    detector, sink = make_detector(DummyKVM([DummyBlock(0, block_hash=None)]))
    detector.on_step_boundary()
    assert ids(sink) == []

def test_pc3_secondary_hash_is_not_a_mismatch():
    """
    v0.34 can cache one block under extra keys, recorded in
    pool.cached_block_hashes_by_block. Those entries are legal.
    """
    block = DummyBlock(0, block_hash="AAA")
    index = DummyIndex({"AAA": 0, "BBB": 0})
    detector, sink = make_detector(DummyKVM([block], index, secondary={0: {"BBB"}}))
    detector.on_step_boundary()
    assert ids(sink) == []

def test_pc3_duplicate_key_entries_are_all_checked():
    blocks = [DummyBlock(0, block_hash="AAA"), DummyBlock(1, block_hash="ZZZ")]
    detector, sink = make_detector(DummyKVM(blocks, DummyIndex({"AAA": [0, 1]})))
    detector.on_step_boundary()
    # block 1 sits under "AAA" but its hash is "ZZZ" (and "ZZZ" is not indexed)
    assert sorted(kinds(sink)) == ["block_not_indexed", "index_key_mismatch"]
    assert {e.block_id for e in violations(sink)} == {1}

# PC04

def test_pc4_cached_block_in_free_queue_is_clean():
    """
    Changed: ref_cnt == 0 on a cached block is legal in vLLM v1 (lazy eviction keeps it
    in the index AND the free queue). The old PC04 flagged this on every clean run.
    """
    block = DummyBlock(0, ref_cnt=0, block_hash="AAA", in_free=True)
    detector, sink = make_detector(DummyKVM([block], DummyIndex({"AAA": 0})))
    detector.on_step_boundary()
    assert ids(sink) == []

def test_pc4_clean_when_pinned():
    block = DummyBlock(0, ref_cnt=1, block_hash="AAA")
    detector, sink = make_detector(DummyKVM([block], DummyIndex({"AAA": 0}),
                                            req_to_blocks={"r1": [block]}))
    detector.on_step_boundary()
    assert ids(sink) == []

def test_pc4_fires_on_unreferenced_block_outside_free_queue():
    block = DummyBlock(0, ref_cnt=0, block_hash="AAA", in_free=False)
    detector, sink = make_detector(DummyKVM([block], DummyIndex({"AAA": 0})))
    detector.on_step_boundary()
    assert ids(sink) == ["PC04"]
    assert kinds(sink) == ["unreferenced_not_free"]
    assert violations(sink)[0].evidence["ref_cnt"] == 0

def test_pc4_fires_on_referenced_block_in_free_queue():
    block = DummyBlock(0, ref_cnt=1, in_free=True)
    detector, sink = make_detector(DummyKVM([block], req_to_blocks={"r1": [block]}))
    detector.on_step_boundary()
    assert kinds(sink) == ["referenced_but_free"]
    assert violations(sink)[0].evidence["holders"] == ["r1"]

def test_pc4_fires_when_ref_cnt_below_holders():
    # Premature free: ref dropped to 0 and the block went to the free queue while
    # r1's block table still points at it.
    block = DummyBlock(0, ref_cnt=0, in_free=True)
    detector, sink = make_detector(DummyKVM([block], req_to_blocks={"r1": [block]}))
    detector.on_step_boundary()
    assert kinds(sink) == ["ref_cnt_below_holders"]
    ev = violations(sink)[0]
    assert ev.evidence["num_holders"] == 1
    assert ev.evidence["holders"] == ["r1"]

def test_pc4_fires_on_negative_ref_cnt():
    detector, sink = make_detector(DummyKVM([DummyBlock(0, ref_cnt=-1)]))
    detector.on_step_boundary()
    assert kinds(sink) == ["negative_ref_cnt"]

# persistent state violations

def test_state_violation_is_not_reemitted_every_step():
    block = DummyBlock(0, ref_cnt=0, in_free=False)
    detector, sink = make_detector(DummyKVM([block]), repeat_every=3)
    for _ in range(6):  # sightings 1..6: emitted at 1, 3, 6
        detector.on_step_boundary()
    repeats = [e.evidence["repeat_count"] for e in violations(sink)]
    assert repeats == [1, 3, 6]

def test_cleared_record_when_state_violation_goes_away():
    block = DummyBlock(0, ref_cnt=0, in_free=False)
    detector, sink = make_detector(DummyKVM([block]))
    detector.on_step_boundary()
    detector.on_step_boundary()
    block.prev_free_block = FREE_QUEUE_SENTINEL  # repaired: now in the free queue
    detector.on_step_boundary()
    cleared = records(sink, "cleared")
    assert len(cleared) == 1
    assert cleared[0]["key"] == "PC04:unreferenced_not_free:0"
    assert (cleared[0]["first_step"], cleared[0]["last_step"], cleared[0]["count"]) == (0, 1, 2)

# behavior

def test_cache_miss_is_not_buffered():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [], 0)
    assert detector._pending == []

def test_note_lookup_accepts_v034_kvcacheblocks():
    """The shape mismatch the old plugin swallowed: KVCacheBlocks is not iterable."""
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), DummyKVCacheBlocks([DummyBlock(0)]), 128)
    detector.on_step_boundary()
    assert ids(sink) == ["PC02"]
    assert violations(sink)[0].evidence["n_groups"] == 1

def test_note_lookup_never_raises():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(0)], "not-a-number")
    assert detector._pending == []
    assert detector._lookups_dropped == 1
    assert records(sink, "detector_error")[0]["where"] == "note_lookup"

def test_pending_is_drained_each_step():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(0)], 96) # 1.5 blocks
    detector.on_step_boundary()
    assert detector._pending == []
    detector.on_step_boundary()
    assert ids(sink) == ["PC01"] # not re-emitted

def test_state_checks_gated_by_interval():
    detector, sink = make_detector(interval=3)
    pc3, pc4 = CallRecorder(), CallRecorder()
    detector._check_hash_map = pc3
    detector._check_cache_pinning = pc4
    for _ in range(7): # steps 0..6
        detector.on_step_boundary()
    assert pc3.calls == 3 # steps 0,3,6
    assert pc4.calls == 3

def test_safe_swallows_check_exceptions():
    detector, sink = make_detector(DummyKVM([DummyBlock(0, block_hash="AAA")],
                                            DummyIndex({"AAA": 0})))
    detector._check_hash_map = raise_zero_division # simulated vLLM rename
    detector._check_cache_pinning = CallRecorder()
    detector.on_step_boundary() # must not raise
    assert ids(sink) == []
    errors = records(sink, "detector_error")
    assert [e["where"] for e in errors] == ["PC03"]  # coverage loss is visible
    assert detector._cov["PC03"]["errors"] == 1

def test_aborted_step_checks_lookups_but_skips_live_state():
    block = DummyBlock(0, ref_cnt=0, in_free=False)  # would trip PC04 on a normal step
    detector, sink = make_detector(DummyKVM([block]))
    detector.note_lookup(DummyRequest(), [DummyBlock(1)], 128)
    detector.on_step_boundary(aborted="AssertionError: boom")
    assert ids(sink) == ["PC02"]
    assert violations(sink)[0].evidence["schedule_raised"] is True
    assert records(sink, "engine_exception")[0]["error"] == "AssertionError: boom"

def test_run_header_reports_capabilities():
    detector, sink = make_detector()
    header = records(sink, "run_header")
    assert len(header) == 1
    assert header[0]["block_size"] == TEST_BLOCK_SIZE
    assert all(header[0]["capabilities"].values())

class EmptyKVM:
    """No block_pool / coordinator: what a vLLM internal rename would look like."""

def test_run_header_flags_missing_pool():
    sink = ListSink()
    PrefixCacheDetector(EmptyKVM(), TEST_BLOCK_SIZE, sink=sink)
    caps = records(sink, "run_header")[0]["capabilities"]
    assert caps["PC03"] is False and caps["PC04"] is False

def test_finalize_emits_final_coverage_once():
    detector, sink = make_detector()
    detector.note_lookup(DummyRequest(), [DummyBlock(0)], 64)
    detector.on_step_boundary()
    detector.finalize()
    detector.finalize()
    final = [c for c in records(sink, "coverage") if c["final"]]
    assert len(final) == 1
    assert final[0]["lookups_seen"] == 1
    assert final[0]["checks"]["PC01"]["items"] == 1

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
    sink = ViolationSink(str(path), run_id="run-A")
    sink.emit(ViolationEvent(check_pc_id="PC01", step=0, timestamp=0.0))
    sink.emit({"record_type": "coverage", "step": 1})
    sink.close()
    lines = [json.loads(l) for l in path.read_text().strip().split("\n")]
    assert len(lines) == 2
    assert [l["record_type"] for l in lines] == ["violation", "coverage"]
    assert [l["seq"] for l in lines] == [0, 1]
    assert {l["run_id"] for l in lines} == {"run-A"}

# helpers

class Spec:
    def __init__(self, block_size):
        self.block_size = block_size

class Group:
    def __init__(self, block_size):
        self.kv_cache_spec = Spec(block_size)

class Cfg:
    def __init__(self, *block_sizes):
        self.kv_cache_groups = [Group(b) for b in block_sizes]

class BlockSizeKVM:
    def __init__(self, cfg=None, block_size=None):
        self.kv_cache_config = cfg
        self.block_size = block_size

def test_block_size_of_reads_v034_default_64():
    """vLLM v0.34.0 changed the default block size from 16 to 64.
    _block_size_of must read it from config, not assume a number."""
    assert _block_size_of(BlockSizeKVM(Cfg(64), 64)) == 64

def test_block_size_of_prefers_kv_cache_config():
    assert _block_size_of(BlockSizeKVM(Cfg(128), 64)) == 128 # config wins over attr

def test_block_size_of_falls_back_to_attr():
    assert _block_size_of(BlockSizeKVM(None, 64)) == 64

def test_ids_caps_and_flags_truncation():
    assert _ids([DummyBlock(i) for i in range(3)]) == ([0, 1, 2], False)
    capped, truncated = _ids(list(range(300)))
    assert capped == list(range(256)) and truncated is True

def test_flatten_blocks_handles_both_shapes():
    b0, b1 = DummyBlock(0), DummyBlock(1)
    assert _flatten_blocks([b0, b1]) == ([b0, b1], 1)
    assert _flatten_blocks(DummyKVCacheBlocks([b0, b1])) == ([b0, b1], 1)
    assert _flatten_blocks(DummyKVCacheBlocks([b0], [b1])) == ([b0], 2)
    assert _flatten_blocks(None) == ([], 0)