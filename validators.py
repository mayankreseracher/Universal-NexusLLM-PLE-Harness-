"""Multi-discipline engineering validation for PLE task artifacts.

Combines:
  - Domain checks (shear-wall memos, footing settlement memos, IFC4 STEP models, LCC studies)
  - Cross-discipline format/integrity checks inspired by UniversalDigitalTwinHarness
    (JSON validity, Python AST syntax, CSV column consistency, XML/URDF/SDF well-formedness,
    and NaN/Inf/placeholder detection).
"""

from __future__ import annotations

import ast
import csv
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from ple_harness.mcp_tools.engineering_tools import inspect_ifc4_text
except ImportError:
    from mcp_tools.engineering_tools import inspect_ifc4_text  # type: ignore[no-redef]


_PLACEHOLDER_RE = re.compile(r"\b(TODO|FIXME|TBD|PLACEHOLDER|XXX)\b")
_BAD_FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_])(NaN|nan|Infinity|-Infinity|inf|-inf)(?![A-Za-z0-9_])")


_INVERTED_AR_RE = re.compile(
    r"(?:\bl_?w\s*/\s*h_?w\b|\bwall[_\s-]*length\s*/\s*wall[_\s-]*height\b|\blength\s*/\s*height\b|\bL\s*/\s*H\b)",
    re.I,
)
_NON_SI_UNIT_RE = re.compile(r"\b(ksi|psi|psf|pcf|kip|kips|lbf)\b", re.I)
_BAD_VU_FORMULA_RE = re.compile(
    r"V_?u\s*=\s*wall[_\s-]*height\s*[x×*]\s*wall[_\s-]*length\s*[x×*]\s*seismic[_\s-]*coefficient(?!\s*[x×*]\s*(?:wall[_\s-]*thickness|t\b))",
    re.I,
)


def _memo_has_number(text: str, target: float, rel_tol: float = 0.02, abs_tol: float = 0.02) -> bool:
    """Return True if any numeric token in `text` matches `target` within tolerance."""
    for m in re.finditer(r"(?<![A-Za-z0-9_])-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?", text):
        try:
            val = float(m.group(0).replace(",", ""))
        except ValueError:
            continue
        if abs(val - target) <= max(abs_tol, abs(target) * rel_tol):
            return True
    return False


def validate_shear_wall_memo(text: str, specs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Check a seismic shear-wall memo for ACI 318-19 conventions, formulas, units, and spec match."""
    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, bool] = {
        "has_aspect_ratio": bool(re.search(r"aspect[\s_-]*ratio|h_?w\s*/\s*l_?w", text, re.I)),
        "has_shear_demand": bool(re.search(r"shear[\s_-]*demand|\bV_?u\b", text, re.I)),
        "has_shear_capacity": bool(re.search(r"shear[\s_-]*capacity|\bphi\s*V_?n\b|\bV_?n\b", text, re.I)),
        "has_ratio": bool(re.search(r"demand[\s_/-]*capacity[\s_-]*ratio|\bD/C\b|utilization", text, re.I)),
        "has_pass_fail": bool(re.search(r"\b(PASS|FAIL|ADEQUATE|INADEQUATE|OK|NOT OK)\b", text, re.I)),
        "has_code_note": bool(re.search(r"\b(ACI\s*318|ACI|IS\s*456|IS\s*13920|Eurocode|ASCE\s*7|governing code)\b", text, re.I)),
        "correct_ar_convention": not bool(_INVERTED_AR_RE.search(text)),
        "valid_vu_formula": not bool(_BAD_VU_FORMULA_RE.search(text)),
        "si_units_consistent": not bool(_NON_SI_UNIT_RE.search(text)),
    }

    if not checks["correct_ar_convention"]:
        errors.append("inverted aspect ratio convention: ACI 318-19 defines aspect ratio as h_w/l_w (height/length), not l_w/h_w or L/H")
    if not checks["valid_vu_formula"]:
        errors.append("incorrect Vu formula: omits wall thickness and unit weight (W = h_w * l_w * t * gamma)")
    if not checks["si_units_consistent"]:
        bad_u = sorted(set(m.group(0) for m in _NON_SI_UNIT_RE.finditer(text)))
        errors.append(f"non-SI unit(s) detected in SI memo: {bad_u}")

    # Cross-check against specs.json when available
    if isinstance(specs, dict):
        h = specs.get("wall_height_m") or specs.get("h")
        l = specs.get("wall_length_m") or specs.get("l")
        t = specs.get("wall_thickness_m") or specs.get("t")
        c = specs.get("seismic_coefficient") or specs.get("c")
        fc = specs.get("concrete_grade_mpa") or specs.get("fc")

        spec_ok = True
        for label, val in (("wall_height_m", h), ("wall_length_m", l), ("wall_thickness_m", t), ("seismic_coefficient", c), ("concrete_grade_mpa", fc)):
            if isinstance(val, (int, float)) and not _memo_has_number(text, float(val), rel_tol=0.01, abs_tol=0.005):
                errors.append(f"spec mismatch: '{label}'={val} missing from memo")
                spec_ok = False
        if isinstance(h, (int, float)) and isinstance(l, (int, float)) and float(l) > 0 and float(h) > 0:
            expected_ar = float(h) / float(l)
            inverted_ar = float(l) / float(h)
            if not _memo_has_number(text, expected_ar, rel_tol=0.02, abs_tol=0.02):
                errors.append(f"aspect ratio mismatch: expected h_w/l_w = {expected_ar:.3f} (not {inverted_ar:.3f})")
                spec_ok = False
            elif abs(expected_ar - inverted_ar) > 0.05 and re.search(rf"aspect[\s_-]*ratio[^\n]{{0,50}}\b{inverted_ar:.2f}\b", text, re.I):
                errors.append(f"aspect ratio appears inverted ({inverted_ar:.2f} instead of h_w/l_w = {expected_ar:.2f})")
                spec_ok = False
        checks["matches_specs"] = spec_ok

        # Check completeness cues (SI labels)
        for unit_lbl in ("m", "kN", "MPa"):
            if not re.search(rf"\b{unit_lbl}\b", text):
                warnings.append(f"missing explicit SI unit label: {unit_lbl}")

    failed = [k for k, v in checks.items() if not v]
    for k in failed:
        if k in ("has_aspect_ratio", "has_shear_demand", "has_shear_capacity", "has_ratio", "has_pass_fail", "has_code_note"):
            errors.append(f"missing: {k}")

    status = "FAIL" if failed else ("WARN" if warnings else "PASS")
    return {
        "check": "shear_wall_memo",
        "status": status,
        "checks": checks,
        "missing": failed,
        "warnings": warnings,
        "errors": errors,
    }


def validate_footing_settlement_memo(text: str) -> Dict[str, Any]:
    """Check a clay footing settlement memo contains required values."""
    checks: Dict[str, bool] = {
        "has_pressure": bool(re.search(r"average[\s_-]*pressure|bearing[\s_-]*pressure|\bkPa\b", text, re.I)),
        "has_settlement_mm": bool(re.search(r"settlement[^\n]{0,40}\bmm\b|\b\d+(?:\.\d+)?\s*mm\b", text, re.I)),
        "has_shape_factor": bool(re.search(r"shape[\s_-]*factor", text, re.I)),
        "has_pass_fail": bool(re.search(r"\b(PASS|FAIL|ACCEPTABLE|EXCEEDS|OK)\b", text, re.I)),
        "has_consolidation_note": bool(re.search(r"consolidation", text, re.I)),
    }

    failed = [k for k, v in checks.items() if not v]
    status = "FAIL" if failed else "PASS"
    return {
        "check": "footing_settlement_memo",
        "status": status,
        "checks": checks,
        "missing": failed,
        "errors": [f"missing: {k}" for k in failed],
    }


def validate_ifc4_model(ifc_text: str) -> Dict[str, Any]:
    """Validate an IFC4 3D building model for STEP syntax and core structural entities."""
    report = inspect_ifc4_text(ifc_text)
    core_keys = [
        "header_ifc4",
        "has_ifcproject",
        "has_ifcbuilding",
        "has_ifcbuildingstorey",
        "no_duplicate_entity_ids",
        "no_dangling_refs",
        "no_duplicate_global_ids",
    ]
    if report["is_step_format"]:
        core_keys.append("footer_end_iso")

    failed = [k for k in core_keys if not report["checks"].get(k)]
    warnings: List[str] = []
    if not report["has_structural_elements"]:
        warnings.append("no structural elements (IfcWall/IfcSlab/IfcColumn/IfcBeam) found")
    if not report["checks"].get("has_cartesian_point"):
        warnings.append("no IfcCartesianPoint geometry found")

    if failed:
        status = "FAIL"
    elif warnings:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "check": "ifc4_model",
        "status": status,
        "checks": report["checks"],
        "entity_count": report["entity_count"],
        "element_counts": report["element_counts"],
        "missing": failed,
        "warnings": warnings,
        "errors": list(report["issues"]),
        "clash_free_note": "Run ifcopenshell clash detection via exec for full 3D clash-free verification.",
    }


def validate_cost_study(text: str) -> Dict[str, Any]:
    """Validate a 25-year cooling-tower / infrastructure life-cycle cost study."""
    checks: Dict[str, bool] = {
        "has_initial_cost": bool(re.search(r"initial[\s_-]*cost|capex|capital[\s_-]*cost", text, re.I)),
        "has_life_cycle_cost": bool(re.search(r"life[\s_-]*cycle|\blcc\b|\blcca\b", text, re.I)),
        "has_study_period": bool(re.search(r"25[\s_-]*year|twenty[\s_-]*five|\b\d+[\s_-]*year\b", text, re.I)),
        "has_discount_rate": bool(re.search(r"discount[\s_-]*rate", text, re.I)),
        "has_present_worth": bool(re.search(r"present[\s_-]*worth|present[\s_-]*value|\bpv\b|\bnpv\b", text, re.I)),
    }

    failed = [k for k, v in checks.items() if not v]
    status = "FAIL" if failed else "PASS"
    return {
        "check": "cost_study",
        "status": status,
        "checks": checks,
        "missing": failed,
        "errors": [f"missing: {k}" for k in failed],
    }


def validate_generic_engineering_file(filename: str, text: str) -> Optional[Dict[str, Any]]:
    """Run format-aware integrity checks (empty, placeholders, NaN/Inf, JSON/XML/CSV/Python AST)."""
    p = Path(filename)
    suffix = p.suffix.lower()
    errors: List[str] = []
    warnings: List[str] = []

    if not text.strip():
        return {"check": "non_empty", "status": "FAIL", "errors": [f"{filename} is empty"], "warnings": []}

    # Reject NaN/Inf and unfinished placeholders in deliverables (except python comments/tests)
    if suffix not in (".py",):
        ph = _PLACEHOLDER_RE.findall(text)
        if ph:
            errors.append(f"contains unfinished placeholder(s): {sorted(set(ph))}")
        bad_nums = _BAD_FLOAT_RE.findall(text)
        if bad_nums and suffix in (".json", ".csv", ".txt", ".md", ".yaml", ".yml"):
            errors.append(f"contains non-finite numeric token(s): {sorted(set(bad_nums))}")

    if suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON: {exc}")
    elif suffix in (".xml", ".urdf", ".sdf"):
        try:
            ET.fromstring(text)
        except ET.ParseError as exc:
            errors.append(f"invalid XML/{suffix[1:].upper()}: {exc}")
    elif suffix == ".py":
        try:
            ast.parse(text, filename=filename)
        except SyntaxError as exc:
            errors.append(f"Python syntax error at line {exc.lineno}: {exc.msg}")
    elif suffix == ".csv":
        rows = list(csv.reader(io.StringIO(text)))
        if len(rows) < 1:
            errors.append("CSV has no rows")
        else:
            width = len(rows[0])
            bad_rows = [i + 1 for i, r in enumerate(rows[1:], start=1) if r and len(r) != width]
            if bad_rows:
                errors.append(f"CSV column count mismatch on row(s): {bad_rows[:5]}")

    if not errors and not warnings:
        return None

    return {
        "check": "format_and_integrity",
        "status": "FAIL" if errors else "WARN",
        "errors": errors,
        "warnings": warnings,
    }


def validate_artifact_content(filename: str, text: str, specs: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Return applicable validator result for a single artifact, or None if clean/binary."""
    p = Path(filename)
    name = p.name.lower()
    suffix = p.suffix.lower()

    if suffix in (".pdf", ".png", ".jpg", ".jpeg", ".xlsx", ".docx", ".zip", ".bin", ".dwg", ".rvt"):
        return None

    generic = validate_generic_engineering_file(filename, text)
    if generic is not None and generic.get("status") == "FAIL":
        generic["file"] = filename
        return generic

    result: Optional[Dict[str, Any]] = None
    if suffix in (".ifc", ".ifc4") or "ifc" in name:
        result = validate_ifc4_model(text)
    elif suffix in (".txt", ".md", ".rst", ".tex"):
        if "shear" in name or "wall" in name:
            result = validate_shear_wall_memo(text, specs=specs)
        elif "foot" in name or "settlement" in name:
            result = validate_footing_settlement_memo(text)
        elif "cost" in name or "cooling" in name or "tower" in name:
            result = validate_cost_study(text)

    if result is not None:
        result["file"] = filename
        return result
    return None


def validate_artifacts(artifacts_dir: str, require_files: bool = True) -> Dict[str, Any]:
    """Run all applicable validators over files in the artifacts directory."""
    base = Path(artifacts_dir)
    results: List[Dict[str, Any]] = []
    files_seen = 0

    if not base.exists():
        return {"overall": "FAIL", "error": f"artifacts dir not found: {artifacts_dir}", "results": results}

    for f in sorted(base.rglob("*")):
        if not f.is_file():
            continue
        files_seen += 1
        text = f.read_text(encoding="utf-8", errors="replace")
        res = validate_artifact_content(str(f.relative_to(base)), text)
        if res is not None:
            results.append(res)

    if files_seen == 0:
        return {
            "overall": "FAIL" if require_files else "WARN",
            "error": "no artifact files found",
            "files_seen": 0,
            "results": results,
        }

    if any(r["status"] == "FAIL" for r in results):
        overall = "FAIL"
    elif any(r["status"] == "WARN" for r in results):
        overall = "WARN"
    else:
        overall = "PASS"

    return {
        "overall": overall,
        "files_seen": files_seen,
        "validated_count": len(results),
        "results": results,
    }
