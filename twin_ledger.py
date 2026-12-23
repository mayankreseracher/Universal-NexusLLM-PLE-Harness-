"""Deterministic Engineering Twin Ledger & Episode Checkpointing.

Inspired by:
  - UniversalDigitalTwinHarness (`TwinStore`): desired vs. reported state
    separation, SHA-256 state hashing, and drift detection.
  - NexusLLM (`RequestBudget` & Radix Prefix Caching): partitioning session
    memory into an immutable mandatory prefix + pinned recent window while
    summarizing buffering turns into a compact verified ledger.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def sha256_short(data: str | bytes) -> str:
    raw = data.encode("utf-8", errors="replace") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class DeliverableState:
    path: str
    content_hash: str
    size_bytes: int
    revision: int = 1
    verified_status: str = "UNCHECKED"  # UNCHECKED | PASS | WARN | FAIL
    last_issues: List[str] = field(default_factory=list)
    updated_at: float = field(default_factory=time.monotonic)


@dataclass
class TraceCheckpoint:
    round_idx: int
    tool: str
    summary: str
    state_hash: str


class EngineeringTwinLedger:
    """Tracks desired vs. reported deliverables, hashes, and verification drift."""

    def __init__(self, session_id: str, workdir: str) -> None:
        self.session_id = session_id
        self.workdir = workdir
        self.files_read: Dict[str, str] = {}  # path -> sha256_short
        self.deliverables: Dict[str, DeliverableState] = {}
        self.checkpoints: List[TraceCheckpoint] = []

    def record_read(self, path: str, content: Optional[str] = None, size: Optional[int] = None) -> None:
        digest = sha256_short(content) if isinstance(content, str) else f"size:{size or 0}"
        self.files_read[path] = digest

    def record_write(self, path: str, content: Optional[str | bytes], size_bytes: int) -> DeliverableState:
        digest = sha256_short(content) if content is not None else f"size:{size_bytes}"
        prev = self.deliverables.get(path)
        rev = (prev.revision + 1) if prev else 1
        state = DeliverableState(
            path=path,
            content_hash=digest,
            size_bytes=size_bytes,
            revision=rev,
            verified_status="UNCHECKED",
        )
        self.deliverables[path] = state
        return state

    def record_verification(self, path: str, status: str, issues: Optional[List[str]] = None) -> None:
        state = self.deliverables.get(path)
        if state is None:
            return
        state.verified_status = status
        state.last_issues = list(issues or [])

    def state_hash(self) -> str:
        payload = json.dumps(
            {
                "reads": sorted(self.files_read.items()),
                "writes": {
                    p: [d.content_hash, d.revision, d.verified_status]
                    for p, d in sorted(self.deliverables.items())
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def record_checkpoint(self, round_idx: int, tool: str, summary: str) -> TraceCheckpoint:
        cp = TraceCheckpoint(
            round_idx=round_idx,
            tool=tool,
            summary=summary[:180],
            state_hash=self.state_hash(),
        )
        self.checkpoints.append(cp)
        if len(self.checkpoints) > 64:
            self.checkpoints = self.checkpoints[-48:]
        return cp

    def render_compact_summary(self) -> str:
        read_list = ", ".join(f"{p} ({h})" for p, h in list(self.files_read.items())[-15:]) or "none"
        write_lines = [
            f"  - {p} [rev={d.revision}, hash={d.content_hash}, bytes={d.size_bytes}, status={d.verified_status}]"
            for p, d in self.deliverables.items()
        ]
        writes_block = "\n".join(write_lines) if write_lines else "  - none"
        recent_cps = "\n".join(
            f"  - r{cp.round_idx} {cp.tool} [{cp.state_hash}]: {cp.summary}"
            for cp in self.checkpoints[-8:]
        ) or "  - none"
        return (
            f"Twin Ledger Hash: {self.state_hash()}\n"
            f"Files read: {read_list}\n"
            f"Deliverables written:\n{writes_block}\n"
            f"Recent checkpoints:\n{recent_cps}"
        )
