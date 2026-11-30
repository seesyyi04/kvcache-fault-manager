# invariants_prefix_cache.py
"""
Prefix-cache invariants: detection logic only.

Subsystem: 	prefix_cache
Process:    EngineCore (scheduler / KVCacheManager live here)
When:       consistency points - the boundary immediately after Scheduler.schedule()
            returns (i.e. after the scheduler has finished its state update and
            before the model runs).
Runs with:  always on, same configuration in clean and injected runs.

This module contains only the detection logic for prefix cache fault detection. It
does not register a vLLM plugin, patch, nor import any vLLM symbols at module scope.
Please see /detection/invariants_plugin.py for that implementation.

This detector is blind to injections. It never reads the env var FAULT_MODE, never
imports the injection module, and organizes checks by subsystem, not FIDs. Several
faults may trip the same invariant detector; that is expected.

prefix_cache invariant catalogue:
	PC01 - resume point is block-aligned.
    PC02 - resume point agrees with the cached-block-count.
    PC03 - prefix-cache index and block hashes agree (both directions).
    PC04 - block lifetime is consistent:
            ref_cnt == 0 <==> block is in the free queue, and
            ref_cnt >= number of requests whose block table holds the block.

Output records:
    run_header - once per detector: config + which checks can actually run.
    violation - on invariant violation (ViolationEvent).
    cleared - a persistent state violation (PC03/PC04) is no longer present.
    coverage - periodic counters: what ran, how much it checked, what failed.
    detector_error - first failure of each check/hook (coverage loss is visible).
    engine_exception - Scheduler.schedule() raised; checks ran in "aborted" mode.

TODO: move shared detection primitives (ViolationEvent, ViolationSink) into invariants_common.py
rather than importing across detectors once a second subsystem detector is developed.
"""
from __future__ import annotations
import json
import os
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Optional

SCHEMA_VERSION = 2
CHECKS = ("PC01", "PC02", "PC03", "PC04")

# One id per process unless the harness sets KVFM_RUN_ID. The harness should set it so the injector's
# ground-truth log and this detector's log share the same joining key.
_FALLBACK_RUN_ID = uuid.uuid4().hex[:12]

def current_run_id():
    return os.environ.get("KVFM_RUN_ID") or _FALLBACK_RUN_ID

# Evidence record and sink (subsystem-agnostic primitives)
@dataclass
class ViolationEvent:
    """
    One detection-layer violation.

    Fields follow the detection contract: which check failed, where, when, and an
    evidence snapshot. Detection records what it saw; it does not name a fault class.
    Extra fields in 'evidence' are there for classification use later.
    """
    check_pc_id: str = "" # e.g. PC01 .. PC04
    subsystem: str = "prefix_cache"
    step: int = -1 # scheduler step boundary
    timestamp: float = 0.0
    request_id: Optional[str] = None
    block_id: Optional[int] = None # only for per-block checks
    rank: Optional[int] = None # metadata checks run in EngineCore
    evidence: dict = field(default_factory=dict)
    detail: str = ""
    key: str = ""
    record_type: str = "violation"

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(asdict(self), separators=(",",":"), default=str)

class ViolationSink:
    """
    Append-only JSONL sink.
    Detection write; classification reads.
    """
    def __init__(self, path=None, run_id=None):
        self._path = path or os.environ.get(
            "DETECTION_LOG_PATH",
            os.path.join(os.getcwd(), "detection_events.jsonl"),
        )
        self.run_id = run_id or current_run_id()
        self._lock = threading.Lock()
        self._fh = None
        self._seq = 0

    def emit(self, record):
        rec = record.to_dict() if hasattr(record, "to_dict") else dict(record)
        with self._lock:
            rec["run_id"] = self.run_id
            rec["seq"] = self._seq
            self._seq += 1
            rec["mono_ns"] = time.monotonic_ns()
            rec.setdefault("schema_version", SCHEMA_VERSION)
            line = json.dumps(rec, separators=(",", ":"), default=str)
            if self._fh is None:
                self._fh = open(self._path, "a", buffering=1)
            self._fh.write(line + "\n")

    def close(self):
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

class _Unavailable(Exception):
    """
    A check's inputs do not exist in this vLLM build: coverage loss, not a crash.
    """

# Small helpers
def _block_id(block):
    """
    Accept either a KVCacheBlock or a raw block id.
    args:
        block: Block given to be accepted.
    """
    return getattr(block, "block_id", block)

def _hash_value(hash_val):
    """
    Accept either a BlockHash object or a raw hash value.
    args:
        hash_val: Hash given to be accepted.
    """
    return getattr(hash_val, "hash_value", hash_val)

def _ids(blocks, cap=256):
    """
    Block ids for scoping. Full list up to 'cap';
    beyond that, the list is truncated.
    """
    ids = [_block_id(b) for b in blocks]
    return ids[:cap], len(ids) > cap

def _flatten_blocks(blocks):
    """
    Normalize what get_computed_blocks returned into (group-0 block list, n_groups).

    vLLM v0.34.0 returns a KVCacheBlocks whose '.blocks' is a tuple with one sequence per KV-cache group.
    KVCacheBlocks is not iterable, so list(blocks) raises. Tests and older code pass a flat list.
    """
    if blocks is None:
        return [], 0
    groups = getattr(blocks, "blocks", None)
    if groups is not None:
        groups = tuple(groups)
        return (list(groups[0]) if groups else []), len(groups)
    return list(blocks), 1

def _get(request, name):
    try:
        return getattr(request, name, None)
    except Exception:
        return None

def _request_snapshot(request):
    """
    Request fields captured at lookup time. By the step boundary the scheduler has already
    advanced num_computed_tokens, so this must be taken in the hot path.
    """
    hashes = _get(request, "block_hashes")
    status = _get(request, "status")
    prompt_ids = _get(request, "prompt_token_ids")
    num_prompt = _get(request, "num_prompt_tokens")
    if num_prompt is None and prompt_ids is not None:
        num_prompt = len(prompt_ids)
    return {
        "num_tokens": _get(request, "num_tokens"),
        "num_prompt_tokens": num_prompt,
        "num_computed_tokens_at_lookup": _get(request, "num_computed_tokens"),
        "num_block_hashes": len(hashes) if hashes is not None else None,
        "num_preemptions": _get(request, "num_preemptions"),
        "status": getattr(status, "name", status),
    }

def _block_size_of(kv_manager):
    """
    Block size the KV Cache manager is actually using.

    Exposed for the plugin to pass into PrefixCacheDetector at lazy init.
    """
    config = getattr(kv_manager, "kv_cache_config", None)
    groups = getattr(config, "kv_cache_groups", None) if config is not None else None
    if groups:
        sizes = {grp.kv_cache_spec.block_size for grp in groups}
        if len(sizes) == 1:
            return int(sizes.pop())
    block_size = getattr(kv_manager, "block_size", None)
    if block_size:
        return int(block_size)
    raise RuntimeError("invariant_prefix_cache: cannot determine block size.")

# Detector
class PrefixCacheDetector:
    """
    Runs prefix-cache invariants at EngineCore step boundaries.

    Hot path (the plugin's wrapper around get_computed_blocks) calls
    note_lookup() - one list append, no I/O. All checking happens in
    on_step_boundary(), after the scheduler has finished its update.
    """
    SUBSYSTEM = "prefix_cache"

    def __init__(self, kv_manager, block_size,
                 sink=None, rank=None, state_check_interval=1,
                 coverage_interval=100, repeat_every=100):
        self.kv_manager = kv_manager
        self.block_size = int(block_size)
        self.sink = sink or ViolationSink()
        self.rank = rank
        self.state_check_interval = max(1, int(state_check_interval))
        self.coverage_interval = max(1, int(coverage_interval))
        self.repeat_every = max(1, int(repeat_every))
        self._step = 0
        # (request, group-0 blocks, n_computed, lookup snapshot)
        self._pending = []
        self._holders_cache = None
        self._open = {}
        self._cov = {c: {"runs": 0, "items": 0, "violations": 0, "skipped": 0,
                         "errors": 0, "last_error": None, "unavailable": None}
                     for c in CHECKS}
        self._lookups_seen = 0
        self._lookups_dropped = 0
        self._errors_reported = set()
        self._finalized = False
        self._emit(self._run_header())

    # vLLM state accessors (v0.34.0)
    def _pool(self):
        pool = getattr(self.kv_manager, "block_pool", None)
        if pool is None:
            pool = getattr(getattr(self.kv_manager, "coordinator", None), "block_pool", None)
        return pool

    def _single_type_managers(self):
        coord = getattr(self.kv_manager, "coordinator", None)
        return tuple(getattr(coord, "single_type_managers", ()) or ())

    def _holders(self):
        """
        block_id -> sorted request ids whose block table holds it. Built once per step.
        """
        if self._holders_cache is None:
            holders = {}
            for manager in self._single_type_managers():
                req_to_blocks = getattr(manager, "req_to_blocks", None) or {}
                for rid, blocks in list(req_to_blocks.items()):
                    for b in blocks:
                        if getattr(b, "is_null", False):
                            continue
                        holders.setdefault(_block_id(b), set()).add(rid)
            self._holders_cache = {k: sorted(v) for k, v in holders.items()}
        return self._holders_cache

    def _capabilities(self):
        pool = self._pool()
        blocks = getattr(pool, "blocks", None)
        index = getattr(pool, "cached_block_hash_to_block", None)
        return {
            "PC01": True,
            "PC02": True,
            "PC03": blocks is not None and hasattr(index, "contain"),
            "PC04": blocks is not None,
            "holders": bool(self._single_type_managers()),
        }

    def _run_header(self):
        try:
            pool = self._pool()
            blocks = getattr(pool, "blocks", None)
            config = getattr(self.kv_manager, "kv_cache_config", None)
            vllm_mod = sys.modules.get("vllm")
            caps = self._capabilities()
            missing = [k for k, ok in caps.items() if not ok]
            if missing:
                print(f"[invariants_prefix_cache.py] WARNING: checks without inputs in this "
                      f"vLLM build: {missing} (coverage loss, see run_header)",
                      file=sys.stderr, flush=True)
            return {
                "record_type": "run_header",
                "subsystem": self.SUBSYSTEM,
                "pid": os.getpid(),
                "rank": self.rank,
                "timestamp": time.time(),
                "vllm_version": getattr(vllm_mod, "__version__", None),
                "block_size": self.block_size,
                "num_gpu_blocks": len(blocks) if blocks is not None else None,
                "num_kv_cache_groups": len(getattr(config, "kv_cache_groups", None) or []) or None,
                "enable_caching": getattr(self.kv_manager, "enable_caching", None),
                "state_check_interval": self.state_check_interval,
                "coverage_interval": self.coverage_interval,
                "checks": list(CHECKS),
                "capabilities": caps,
            }
        except Exception as e:
            return {"record_type": "run_header", "subsystem": self.SUBSYSTEM,
                    "header_error": f"{type(e).__name__}: {e}"}

    # hot path: buffer only
    # if there is a prefix-cache hit, record the blocks
    def note_lookup(self, request, blocks, n_computed, shared_prefix_boundary=None):
        """
        Record the (blocks, n_computed) pair the scheduler will act on.

        Does no checking and no I/O. A cache miss (([], 0)) is not interesting
        for these invariants, so it is dropped here.
        """
        try:
            if request is None:
                return
            flat, n_groups = _flatten_blocks(blocks)
            n_computed = int(n_computed)
            if not flat and n_computed <= 0:
                return
            snap = _request_snapshot(request)
            snap["n_groups"] = n_groups
            snap["shared_prefix_boundary"] = shared_prefix_boundary
            self._pending.append((request, flat, n_computed, snap))
            self._lookups_seen += 1
        except Exception as e:
            self._lookups_dropped += 1
            self._record_error("note_lookup", e)

    # consistency point
    def on_step_boundary(self, aborted=None):
        """
        Run all prefix-cache checks for this step.

        PC01/PC02 drain the buffered lookups (always run - cheap and the signal
        for the resume-point faults). PC03/PC04 inspect live hash-map state; they
        are gated by state_check_interval so the latency/overhead trade-off stays
        tunable.
        """
        self._holders_cache = None
        if aborted is not None:
            self._emit({"record_type": "engine_exception", "subsystem": self.SUBSYSTEM,
                        "step": self._step, "rank": self.rank, "timestamp": time.time(),
                        "error": aborted, "pending_lookups":len(self._pending)})
        try:
            self._cov["PC01"]["runs"] += 1 # items are counted per lookup
            self._cov["PC02"]["runs"] += 1
            self._check_resume_points(aborted)
        finally:
            self._pending.clear()

        if aborted is None and self._step % self.state_check_interval == 0:
            seen = set()
            self._safe("PC03", self._check_hash_map, seen)
            self._safe("PC04", self._check_cache_pinning, seen)
            self._close_cleared(seen)

        if self._step % self.coverage_interval == 0 or aborted is not None:
            self._emit_coverage()
        self._step += 1

    def finalize(self):
        """
        Emit final coverage + still-open violations. Called by the plugin at exit.
        """
        if self._finalized:
            return
        self._finalized = True
        self._emit_coverage(final=True)

    def _safe(self, check_id, fn, *args):
        """
        Detection must never break serving. A vLLM internal rename should cost
        coverage, not an outage.
        """
        cov = self._cov[check_id]
        try:
            fn(*args)
            cov["runs"] += 1
        except _Unavailable as e:
            cov["unavailable"] = str(e)
            self._record_error(check_id, e)
        except Exception as e:
            cov["errors"] += 1
            cov["last_error"] = f"{type(e).__name__}: {e}"
            self._record_error(check_id, e)

    def _record_error(self, where, exception):
        sig = (where, type(exception).__name__)
        if sig in self._errors_reported:
            return
        self._errors_reported.add(sig)
        message = f"{type(exception).__name__}: {exception}"
        print(f"[invariants_prefix_cache.py] {where} failed (reported once): {message}",
              file=sys.stderr, flush=True)
        self._emit({"record_type": "detector_error", "subsystem": self.SUBSYSTEM,
                    "where": where, "error": message, "step": self._step, "rank": self.rank,
                    "unavailable": isinstance(exception, _Unavailable), "timestamp": time.time()})

    # PC01 / PC02: resume point
    def _check_resume_points(self, aborted=None):
        for request, blocks, n_computed, snap in self._pending:
            try:
                self._check_pc1(request, n_computed, blocks, snap, aborted)
                self._check_pc2(request, n_computed, blocks, snap, aborted)
            except Exception as e:
                self._cov["PC02"]["errors"] += 1
                self._record_error("PC01/PC02", e)

    def _resume_evidence(self, blocks, n_computed, snap, aborted):
        ids, truncated = _ids(blocks)
        evidence = {
            "n_computed": n_computed,
            "n_blocks": len(blocks),
            "block_size": self.block_size,
            "expected_from_blocks": len(blocks) * self.block_size,
            "block_ids": ids,
            "block_ids_truncated": truncated,
            "schedule_raised": aborted is not None,
        }
        evidence.update(snap or {})
        nbh = evidence.get("num_block_hashes")
        ntok = evidence.get("num_tokens")
        evidence["exceeds_hashed_prefix"] = nbh is not None and n_computed > nbh * self.block_size
        evidence["exceeds_max_hit"] = ntok is not None and n_computed > ntok - 1
        return evidence

    def _check_pc1(self, request, n_computed, blocks=(), snap=None, aborted=None):
        self._cov["PC01"]["items"] += 1
        block_size = self.block_size
        remainder = n_computed % block_size
        if remainder == 0:
            return
        rid = getattr(request, "request_id", None)
        evidence = self._resume_evidence(list(blocks), n_computed, snap, aborted)
        evidence.update({"kind": "misaligned", "remainder": remainder})
        self._cov["PC01"]["violations"] += 1
        self._emit(ViolationEvent(
            check_pc_id="PC01",
            step=self._step,
            timestamp=time.time(),
            request_id=rid,
            rank=self.rank,
            evidence=evidence,
            key=f"PC01:{rid}:{n_computed}",
            detail=(
                f"prefix-cache resume point {n_computed} is not block-aligned "
                f"(block_size={block_size}, remainder={remainder})"
            ),
        ))

    def _check_pc2(self, request, n_computed, blocks, snap=None, aborted=None):
        block_size = self.block_size
        if n_computed % block_size != 0:
            return # PC01 owns misalignment; do not emit a misleading hint
        if snap and (snap.get("n_groups") or 1) > 1:
            self._cov["PC02"]["skipped"] += 1 # multi-group geometry, not modelled yet
            return
        self._cov["PC02"]["items"] += 1
        n_blocks = len(blocks)
        expected = n_blocks * block_size
        if expected == n_computed:
            return
        delta = n_computed - expected
        direction_hint = "over_aligned" if delta > 0 else "under_aligned"
        rid = getattr(request, "request_id", None)
        evidence = self._resume_evidence(list(blocks), n_computed, snap, aborted)
        evidence.update({
            "kind": "over_claim" if delta > 0 else "under_claim",
            "delta_tokens": delta,
            "direction_hint": direction_hint,
        })
        self._cov["PC02"]["violations"] += 1
        self._emit(ViolationEvent(
            check_pc_id="PC02",
            step=self._step,
            timestamp=time.time(),
            request_id=rid,
            rank=self.rank,
            evidence=evidence,
            key=f"PC02:{rid}:{n_computed}:{n_blocks}",
            detail=(
                f"resume point {n_computed} != len(blocks)*block_size "
                f"({n_blocks}*{block_size}={expected}); {direction_hint} by "
                f"{abs(delta)} tokens"
            ),
        ))

    # PC03 / PC04: live pool state
    def _index_entries(self, index, blocks):
        """
        Yield (key, block) for every entry of the prefix-cache index.
        """
        cache = getattr(index, "_cache", None)
        if isinstance(cache, dict):
            dups = getattr(index, "_dup_ids", None) or {}
            for key, bid in list(cache.items()):
                ids = list(dups[key]) if key in dups else [bid]
                for i in ids:
                    yield key, blocks[i]
            return
        if isinstance(index, dict): # older layout
            for key, val in list(index.items()):
                if isinstance(val, dict):
                    for block in val.values():
                        yield key, block
                else:
                    yield key, val
            return
        raise _Unavailable("cannot enumerate block_pool.cached_block_hash_to_block")

    def _check_hash_map(self, seen):
        """
        PC03, two directions:
        block -> index: every hashed block is findable under its own hash.
        index -> block: every index entry points at a block whose primary hash, or one of its
                        secondary hashed (pool.cached_block_hashes_by_block), equals the key.
        """
        pool = self._pool()
        blocks = getattr(pool, "blocks", None)
        index = getattr(pool, "cached_block_hash_to_block", None)
        if blocks is None or index is None:
            raise _Unavailable("block_pool.blocks / cached_block_hash_by_block not found")
        secondary = getattr(pool, "cached_block_hashes_by_block", None) or {}
        cov = self._cov["PC03"]

        if hasattr(index, "contain"):
            for block in blocks:
                if getattr(block, "is_null", False):
                    continue
                block_hash = getattr(block, "block_hash", None)
                if block_hash is None:
                    continue
                cov["items"] += 1
                if not index.contain(block_hash, block.block_id):
                    self._state_violation(seen, "PC03", "block_not_indexed", block, {
                        "block_hash": repr(block_hash)},
                        "hashed block is not reachable through the prefix-cache index")

        for key, block in self._index_entries(index, blocks):
            cov["items"] += 1
            block_hash = getattr(block, "block_hash", None)
            if block_hash is None:
                self._state_violation(seen, "PC03", "index_points_to_unhashed_block", block, {
                    "map_key_hash": repr(_hash_value(key))},
                    "index entry points at a block with no hash")
            elif block_hash != key and _hash_value(block_hash) != _hash_value(key) \
                    and key not in secondary.get(block.block_id, ()):
                self._state_violation(seen, "PC03", "index_key_mismatch", block, {
                    "map_key_hash": repr(_hash_value(key)),
                    "block_hash": repr(_hash_value(block_hash))},
                    "prefix-cache entry key does not match the block's recorded hash")

    def _check_cache_pinning(self, seen):
        """
        PC04 (block lifetime). Free-queue membership is 'prev_free_block is not None'.
        """
        pool = self._pool()
        blocks = getattr(pool, "blocks", None)
        if blocks is None:
            raise _Unavailable("block_pool.blocks not found")
        holders = self._holders()
        cov = self._cov["PC04"]
        for block in blocks:
            if getattr(block, "is_null", False):
                continue
            ref = getattr(block, "ref_cnt", None)
            if ref is None:
                continue
            cov["items"] += 1
            in_free = getattr(block, "prev_free_block", None) is not None
            held_by = holders.get(block.block_id, [])
            if ref < 0:
                kind = "negative_ref_cnt"
            elif ref > 0 and in_free:
                kind = "referenced_but_free"
            elif ref == 0 and not in_free:
                kind = "unreferenced_not_free"
            elif ref < len(held_by):
                kind = "ref_cnt_below_holders"
            else:
                continue
            self._state_violation(seen, "PC04", kind, block, {
                "ref_cnt": ref, "in_free_queue": in_free,
                "num_holders": len(held_by),
                "block_hash": repr(getattr(block, "block_hash", None))},
                f"block {block.block_id}: ref_cnt={ref}, in_free_queue={in_free}, "
                f"holders={len(held_by)} ({kind})")

    def _state_violation(self, seen, check_id, kind, block, evidence, detail):
        b_id = _block_id(block)
        key = f"{check_id}:{kind}:{b_id}"
        seen.add(key)
        rec = self._open.get(key)
        if rec is None:
            rec = self._open[key] = [self._step, self._step, 0]
        rec[1] = self._step
        rec[2] += 1
        if rec[2] != 1 and rec[2] % self.repeat_every != 0:
            return
        self._cov[check_id]["violations"] += 1
        evidence = dict(evidence)
        evidence.update({"kind": kind, "holders": self._holders().get(b_id, []),
                         "first_step": rec[0], "repeat_count": rec[2]})
        self._emit(ViolationEvent(
            check_pc_id=check_id, step=self._step, timestamp=time.time(),
            block_id=b_id, rank=self.rank, evidence=evidence, key=key, detail=detail))

    def _close_cleared(self, seen):
        for key in [k for k in self._open if k not in seen]:
            first, last, count = self._open.pop(key)
            self._emit({"record_type": "cleared", "subsystem": self.SUBSYSTEM, "key": key,
                        "first_step": first, "last_step": last, "count": count,
                        "step": self._step, "rank": self.rank, "timestamp": time.time()})

    def _emit_coverage(self, final=False):
        self._emit({
            "record_type": "coverage", "subsystem": self.SUBSYSTEM, "final": final,
            "step": self._step, "rank": self.rank, "timestamp": time.time(),
            "lookups_seen": self._lookups_seen, "lookups_dropped": self._lookups_dropped,
            "checks": {c: dict(v) for c, v in self._cov.items()},
            "open_state_violations": {k: {"first_step": v[0], "last_step": v[1], "count": v[2]}
                                      for k, v in self._open.items()},
        })

    def _emit(self, evidence):
        try:
            self.sink.emit(evidence)
        except Exception as e:
            sig = ("sink", type(e).__name__)
            if sig not in self._errors_reported:
                self._errors_reported.add(sig)
                print(f"[invariants_prefix_cache.py] sink failed: {type(e).__name__}: {e}",
                      file=sys.stderr, flush=True)