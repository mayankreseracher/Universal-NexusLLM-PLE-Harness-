"""PLE Agent Harness — Physical-Engineering's Last Exam agent harness."""

from __future__ import annotations

try:
    from ple_harness.agent import AgentOrchestra, PLEAgent
    from ple_harness.mcp_tools import MCPToolRegistry
    from ple_harness.serve import PLEHarnessServer
    from ple_harness.twin_ledger import EngineeringTwinLedger
    from ple_harness.validators import validate_artifacts
except ImportError:
    from agent import AgentOrchestra, PLEAgent  # type: ignore[no-redef]
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]
    from serve import PLEHarnessServer  # type: ignore[no-redef]
    from twin_ledger import EngineeringTwinLedger  # type: ignore[no-redef]
    from validators import validate_artifacts  # type: ignore[no-redef]

__all__ = [
    "PLEAgent",
    "AgentOrchestra",
    "PLEHarnessServer",
    "MCPToolRegistry",
    "EngineeringTwinLedger",
    "validate_artifacts",
]
