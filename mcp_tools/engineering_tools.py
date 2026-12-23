"""Civil/structural engineering calculation MCP tools for PLE tasks."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set

try:
    from ple_harness.mcp_tools import MCPToolRegistry
except ImportError:
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]


_STEP_DEF_RE = re.compile(r"^\s*#(\d+)\s*=\s*([A-Z][A-Z0-9_]*)\s*\(", re.MULTILINE | re.IGNORECASE)
_STEP_REF_RE = re.compile(r"#(\d+)\b")
_GUID_RE = re.compile(r"\(\s*'([0-9A-Za-z_$]{22})'\s*,")
_FILE_SCHEMA_RE = re.compile(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", re.IGNORECASE)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def inspect_ifc4_text(ifc_content: str) -> Dict[str, Any]:
    """Perform structural STEP/IFC4 content validation (pure Python, no external deps)."""
    text = ifc_content or ""
    upper = text.upper()

    schema_match = _FILE_SCHEMA_RE.search(text)
    declared_schema = schema_match.group(1).upper() if schema_match else ""
    is_step = "ISO-10303-21;" in upper

    # Parse STEP entity definitions and cross-references when STEP format is present
    def_ids: List[int] = []
    entity_counts: Counter[str] = Counter()
    for m in _STEP_DEF_RE.finditer(text):
        eid = int(m.group(1))
        etype = m.group(2).upper()
        def_ids.append(eid)
        entity_counts[etype] += 1

    id_counter = Counter(def_ids)
    duplicate_ids = sorted(eid for eid, cnt in id_counter.items() if cnt > 1)
    defined_set: Set[int] = set(def_ids)

    dangling_refs: Set[int] = set()
    if defined_set:
        # Check references on the RHS of '=' only
        for line in text.splitlines():
            if "=" not in line:
                continue
            _, rhs = line.split("=", 1)
            for ref_m in _STEP_REF_RE.finditer(rhs):
                ref_id = int(ref_m.group(1))
                if ref_id not in defined_set:
                    dangling_refs.add(ref_id)

    guid_counts = Counter(m.group(1) for m in _GUID_RE.finditer(text))
    duplicate_guids = sorted(g for g, cnt in guid_counts.items() if cnt > 1)

    def _has_entity(name: str) -> bool:
        if defined_set:
            return entity_counts.get(name, 0) > 0
        return bool(re.search(rf"\b{name}\b", upper))

    checks = {
        "header_ifc4": (declared_schema.startswith("IFC4")) if schema_match else ("IFC4" in upper),
        "header_iso_10303_21": is_step,
        "footer_end_iso": "END-ISO-10303-21;" in upper,
        "has_ifcproject": _has_entity("IFCPROJECT"),
        "has_ifcbuilding": _has_entity("IFCBUILDING"),
        "has_ifcbuildingstorey": _has_entity("IFCBUILDINGSTOREY"),
        "has_ifcwall": _has_entity("IFCWALL") or _has_entity("IFCWALLSTANDARDCASE"),
        "has_ifcslab": _has_entity("IFCSLAB"),
        "has_ifccolumn": _has_entity("IFCCOLUMN"),
        "has_ifcbeam": _has_entity("IFCBEAM"),
        "has_cartesian_point": _has_entity("IFCCARTESIANPOINT"),
        "has_product_shape": _has_entity("IFCPRODUCTDEFINITIONSHAPE"),
        "no_duplicate_entity_ids": len(duplicate_ids) == 0,
        "no_dangling_refs": len(dangling_refs) == 0,
        "no_duplicate_global_ids": len(duplicate_guids) == 0,
    }

    issues: List[str] = []
    if not checks["header_ifc4"]:
        issues.append(
            f"FILE_SCHEMA is {declared_schema or 'missing'}, expected IFC4"
        )
    if is_step and not checks["footer_end_iso"]:
        issues.append("Missing END-ISO-10303-21; footer")
    if not checks["has_ifcproject"]:
        issues.append("Missing IfcProject entity")
    if not checks["has_ifcbuilding"]:
        issues.append("Missing IfcBuilding entity")
    if not checks["has_ifcbuildingstorey"]:
        issues.append("Missing IfcBuildingStorey entity")
    if duplicate_ids:
        issues.append(f"Duplicate STEP entity IDs: {duplicate_ids[:10]}")
    if dangling_refs:
        issues.append(f"Dangling STEP references: {sorted(dangling_refs)[:15]}")
    if duplicate_guids:
        issues.append(f"Duplicate GlobalIds: {duplicate_guids[:10]}")

    has_structural = any(
        checks[k] for k in ("has_ifcwall", "has_ifcslab", "has_ifccolumn", "has_ifcbeam")
    )
    core_ok = all(
        [
            checks["header_ifc4"],
            checks["has_ifcproject"],
            checks["has_ifcbuilding"],
            checks["no_duplicate_entity_ids"],
            checks["no_dangling_refs"],
            checks["no_duplicate_global_ids"],
        ]
    )
    if is_step:
        core_ok = core_ok and checks["footer_end_iso"]

    tracked_types = (
        "IFCWALL",
        "IFCWALLSTANDARDCASE",
        "IFCSLAB",
        "IFCCOLUMN",
        "IFCBEAM",
        "IFCDOOR",
        "IFCWINDOW",
        "IFCSTAIR",
        "IFCROOF",
        "IFCFURNISHINGELEMENT",
        "IFCPIPESEGMENT",
        "IFCDUCTSEGMENT",
        "IFCSPACE",
    )
    element_counts = {t: entity_counts[t] for t in tracked_types if entity_counts.get(t, 0) > 0}

    return {
        "declared_schema": declared_schema or None,
        "is_step_format": is_step,
        "entity_count": len(def_ids),
        "element_counts": element_counts,
        "has_structural_elements": has_structural,
        "duplicate_entity_ids": duplicate_ids[:10],
        "dangling_refs": sorted(dangling_refs)[:15],
        "duplicate_global_ids": duplicate_guids[:10],
        "checks": checks,
        "all_core_present": core_ok,
        "issues": issues,
    }


def register_engineering_tools(registry: MCPToolRegistry, work_dir: str) -> None:
    _ = work_dir  # Engineering tools operate on passed values/strings, never task container fs.

    async def shear_wall_calc(
        wall_height_m: float,
        wall_length_m: float,
        wall_thickness_m: float,
        seismic_coefficient: float,
        concrete_grade_mpa: float = 25.0,
        steel_grade_mpa: float = 500.0,
        total_seismic_weight_kN: Optional[float] = None,
        lightweight_factor: float = 1.0,
        transverse_steel_ratio: float = 0.0,
        phi: float = 0.75,
    ) -> Dict[str, Any]:
        """Preliminary seismic shear-wall check using ACI 318-19 §18.10.4.1 alpha_c."""
        h = _safe_float(wall_height_m)
        l = _safe_float(wall_length_m)
        t = _safe_float(wall_thickness_m)
        c = _safe_float(seismic_coefficient, default=-1.0)
        fc = _safe_float(concrete_grade_mpa)
        fy = _safe_float(steel_grade_mpa)
        lam = _safe_float(lightweight_factor, default=1.0)
        rho_t = _safe_float(transverse_steel_ratio, default=0.0)
        phi_val = _safe_float(phi, default=0.75)

        if h <= 0 or l <= 0 or t <= 0:
            return {"error": "wall dimensions must be positive"}
        if c < 0:
            return {"error": "seismic_coefficient must be non-negative"}
        if fc <= 0 or fy <= 0:
            return {"error": "concrete_grade_mpa and steel_grade_mpa must be positive"}
        if not (0.0 < lam <= 1.0):
            return {"error": "lightweight_factor must be in (0, 1.0]"}
        if rho_t < 0:
            return {"error": "transverse_steel_ratio must be non-negative"}
        if not (0.0 < phi_val <= 1.0):
            return {"error": "phi must be in (0, 1.0]"}

        # Gross web area Acv (mm^2) and aspect ratio hw/lw
        Ag = l * t * 1e6  # mm^2
        aspect_ratio = h / l

        # Seismic weight: prefer explicit superimposed+self weight when supplied
        unit_weight = 24.0  # kN/m^3
        self_weight = h * l * t * unit_weight
        if total_seismic_weight_kN is not None:
            W = _safe_float(total_seismic_weight_kN, default=-1.0)
            if W < 0:
                return {"error": "total_seismic_weight_kN must be non-negative"}
            weight_source = "user_supplied_total_seismic_weight"
        else:
            W = self_weight
            weight_source = "wall_self_weight_only_preliminary"
        V_demand = c * W  # kN

        # ACI 318-19 §18.10.4.1 coefficient alpha_c (SI, MPa)
        if aspect_ratio <= 1.5:
            alpha_c = 0.25
        elif aspect_ratio >= 2.0:
            alpha_c = 0.17
        else:
            alpha_c = 0.25 - (aspect_ratio - 1.5) * (0.08 / 0.5)

        concrete_vn = alpha_c * lam * math.sqrt(fc) * Ag / 1000.0  # kN
        steel_vn = rho_t * fy * Ag / 1000.0  # kN
        vn_cap = 0.83 * math.sqrt(fc) * Ag / 1000.0  # ACI §18.10.4.4 upper limit
        Vn = min(concrete_vn + steel_vn, vn_cap)
        V_capacity = phi_val * Vn  # kN

        ratio = V_demand / V_capacity if V_capacity > 0 else float("inf")
        pass_check = ratio <= 1.0 and aspect_ratio <= 3.0
        warnings: List[str] = []
        if total_seismic_weight_kN is None:
            warnings.append("Only wall self-weight included; pass total_seismic_weight_kN for tributary gravity loads.")
        if rho_t == 0.0:
            warnings.append("transverse_steel_ratio=0 (concrete-only Vn); ACI 318-19 §18.10.2.1 requires min rho_t >= 0.0025.")
        if concrete_vn + steel_vn > vn_cap:
            warnings.append("Nominal shear capped at ACI 318-19 §18.10.4.4 maximum (0.83 * sqrt(f'c) * Acv).")

        return {
            "aspect_ratio": round(aspect_ratio, 3),
            "alpha_c": round(alpha_c, 4),
            "phi": round(phi_val, 3),
            "gross_area_mm2": round(Ag, 1),
            "wall_self_weight_kN": round(self_weight, 2),
            "seismic_weight_kN": round(W, 2),
            "weight_source": weight_source,
            "shear_demand_kN": round(V_demand, 2),
            "concrete_vn_kN": round(concrete_vn, 2),
            "steel_vn_kN": round(steel_vn, 2),
            "vn_cap_kN": round(vn_cap, 2),
            "nominal_shear_capacity_kN": round(Vn, 2),
            "shear_capacity_kN": round(V_capacity, 2),
            "demand_capacity_ratio": round(ratio, 4),
            "pass": bool(pass_check),
            "warnings": warnings,
            "note": "ACI 318-19 §18.10.4.1 preliminary shear check — verify boundary elements, flexure, and phi=0.60 if shear-controlled per governing code.",
        }

    async def footing_settlement_calc(
        footing_width_m: float,
        footing_length_m: float,
        load_kN: float,
        soil_elastic_modulus_mpa: float,
        poisson_ratio: float = 0.3,
        foundation_depth_m: float = 1.0,
        apply_depth_factor: bool = False,
        clay_thickness_m: Optional[float] = None,
        compression_index_Cc: Optional[float] = None,
        initial_void_ratio_e0: Optional[float] = None,
        initial_effective_stress_kPa: Optional[float] = None,
        stress_increment_kPa: Optional[float] = None,
        allowable_settlement_mm: float = 25.0,
    ) -> Dict[str, Any]:
        """Elastic settlement estimate + optional 1D Terzaghi primary consolidation for clay."""
        b = _safe_float(footing_width_m)
        l = _safe_float(footing_length_m)
        q = _safe_float(load_kN, default=-1.0)
        Es = _safe_float(soil_elastic_modulus_mpa)
        nu = _safe_float(poisson_ratio, default=-1.0)
        Df = _safe_float(foundation_depth_m, default=-1.0)
        allow_mm = _safe_float(allowable_settlement_mm, default=25.0)

        if b <= 0 or l <= 0 or Es <= 0:
            return {"error": "footing dimensions and soil modulus must be positive"}
        if q < 0:
            return {"error": "load_kN must be non-negative"}
        if not (0.0 <= nu < 0.5):
            return {"error": "poisson_ratio must satisfy 0 <= nu < 0.5"}
        if Df < 0:
            return {"error": "foundation_depth_m must be non-negative"}

        # Ensure B <= L for shape factor convention
        B_eff, L_eff = min(b, l), max(b, l)
        q_avg = q / (b * l)  # kPa
        shape_factor = 1.0 + 0.4 * (B_eff / L_eff)

        # Optional simplified Fox depth factor reduction (bounded [0.5, 1.0])
        depth_factor = 1.0
        if apply_depth_factor and Df > 0:
            depth_ratio = Df / math.sqrt(B_eff * L_eff)
            depth_factor = max(0.5, 1.0 / (1.0 + 0.25 * depth_ratio))

        Is = 1.0
        elastic_m = q_avg * B_eff * (1.0 - nu**2) * Is * shape_factor * depth_factor / (Es * 1000.0)
        elastic_mm = elastic_m * 1000.0

        consolidation_mm: Optional[float] = None
        if (
            clay_thickness_m is not None
            and compression_index_Cc is not None
            and initial_void_ratio_e0 is not None
            and initial_effective_stress_kPa is not None
        ):
            H = _safe_float(clay_thickness_m)
            Cc = _safe_float(compression_index_Cc)
            e0 = _safe_float(initial_void_ratio_e0)
            sig0 = _safe_float(initial_effective_stress_kPa)
            if H <= 0 or Cc < 0 or e0 <= -1.0 or sig0 <= 0:
                return {"error": "invalid consolidation parameters"}
            if stress_increment_kPa is not None:
                dsig = _safe_float(stress_increment_kPa)
            else:
                # 2:1 stress distribution to mid-height of clay layer
                z_mid = H / 2.0
                dsig = q_avg * (B_eff * L_eff) / ((B_eff + z_mid) * (L_eff + z_mid))
            consolidation_m = (Cc * H / (1.0 + e0)) * math.log10((sig0 + max(0.0, dsig)) / sig0)
            consolidation_mm = consolidation_m * 1000.0

        total_mm = elastic_mm + (consolidation_mm or 0.0)
        out: Dict[str, Any] = {
            "average_pressure_kPa": round(q_avg, 2),
            "shape_factor": round(shape_factor, 3),
            "depth_factor": round(depth_factor, 3),
            "foundation_depth_m": round(Df, 3),
            "settlement_m": round(elastic_m, 5),
            "settlement_mm": round(elastic_mm, 3),
            "total_settlement_mm": round(total_mm, 3),
            "allowable_settlement_mm": round(allow_mm, 2),
            "pass": total_mm <= allow_mm,
        }
        if consolidation_mm is not None:
            out["consolidation_settlement_mm"] = round(consolidation_mm, 3)
            out["note"] = "Combined elastic + normally-consolidated 1D Terzaghi primary consolidation settlement (verify OCR/preconsolidation pressure)."
        else:
            out["note"] = "Elastic simplified estimate — supply clay_thickness_m, compression_index_Cc, initial_void_ratio_e0, initial_effective_stress_kPa for consolidation analysis."
        return out

    async def ifc4_validate(ifc_content: str, ifc_path: str = "model.ifc") -> Dict[str, Any]:
        """Validate IFC4 3D building model content for STEP syntax and core structural entities."""
        result = inspect_ifc4_text(ifc_content or "")
        result["file"] = ifc_path
        result["size_bytes"] = len((ifc_content or "").encode("utf-8"))
        result["clash_free_hint"] = (
            "Run dedicated IFC geometry clash detection (e.g. via exec with ifcopenshell) "
            "for full 3D clash-free verification."
        )
        return result

    async def cost_estimate_civil(
        component_type: str,
        quantity: float,
        unit_cost_usd: float,
        years: int = 25,
        discount_rate: float = 0.05,
        annual_recurring_fraction: float = 0.02,
        annual_om_usd: Optional[float] = None,
        annual_energy_usd: float = 0.0,
        escalation_rate: float = 0.0,
        replacement_cost_usd: float = 0.0,
        replacement_year: Optional[int] = None,
        salvage_value_usd: float = 0.0,
    ) -> Dict[str, Any]:
        """Life-cycle cost (LCC) study for civil/mechanical infrastructure (e.g. cooling tower)."""
        qty = _safe_float(quantity)
        unit = _safe_float(unit_cost_usd)
        n = _safe_float(years)
        r = _safe_float(discount_rate, default=-2.0)
        frac = _safe_float(annual_recurring_fraction, default=-1.0)
        energy = _safe_float(annual_energy_usd, default=-1.0)
        g = _safe_float(escalation_rate, default=-2.0)
        repl_cost = _safe_float(replacement_cost_usd, default=-1.0)
        salvage = _safe_float(salvage_value_usd, default=-1.0)

        if qty <= 0 or unit <= 0:
            return {"error": "quantity and unit cost must be positive"}
        if n <= 0:
            return {"error": "years must be positive"}
        if r <= -1.0 or g <= -1.0:
            return {"error": "discount_rate and escalation_rate must be > -1.0"}
        if frac < 0 or energy < 0 or repl_cost < 0 or salvage < 0:
            return {"error": "cost parameters must be non-negative"}

        initial_cost = qty * unit
        if annual_om_usd is not None:
            annual_om = _safe_float(annual_om_usd, default=-1.0)
            if annual_om < 0:
                return {"error": "annual_om_usd must be non-negative"}
        else:
            annual_om = initial_cost * frac

        annual_recurring = annual_om + energy

        # Present worth of uniform or geometrically escalating annual series
        if abs(r - g) < 1e-12:
            pw_factor = n / (1.0 + r)
        elif g == 0.0:
            pw_factor = (1.0 - (1.0 + r) ** (-n)) / r if r != 0.0 else n
        else:
            pw_factor = (1.0 - ((1.0 + g) / (1.0 + r)) ** n) / (r - g)
        pw_recurring = annual_recurring * pw_factor

        pw_replacement = 0.0
        if repl_cost > 0 and replacement_year is not None and 0 < replacement_year <= n:
            pw_replacement = repl_cost / ((1.0 + r) ** replacement_year)

        pw_salvage = salvage / ((1.0 + r) ** n) if salvage > 0 else 0.0
        total_lcc = initial_cost + pw_recurring + pw_replacement - pw_salvage

        return {
            "component": component_type,
            "quantity": qty,
            "unit_cost_usd": unit,
            "initial_cost_usd": round(initial_cost, 2),
            "annual_om_usd": round(annual_om, 2),
            "annual_energy_usd": round(energy, 2),
            "annual_recurring_usd": round(annual_recurring, 2),
            "study_years": n,
            "discount_rate": r,
            "escalation_rate": g,
            "present_worth_factor": round(pw_factor, 4),
            "present_worth_recurring_usd": round(pw_recurring, 2),
            "present_worth_replacement_usd": round(pw_replacement, 2),
            "present_worth_salvage_usd": round(pw_salvage, 2),
            "total_life_cycle_cost_usd": round(total_lcc, 2),
            "note": "Verify water/chemical treatment, downtime, tariff escalation, and residual value assumptions against task specifications.",
        }

    # Physical unit conversion factors to canonical SI (length:m, force:N, stress:Pa, mass:kg, power:W, energy:J, torque:N*m)
    _UNIT_TO_SI: Dict[str, tuple[str, float]] = {
        "m": ("length", 1.0),
        "mm": ("length", 1e-3),
        "cm": ("length", 1e-2),
        "km": ("length", 1e3),
        "in": ("length", 0.0254),
        "ft": ("length", 0.3048),
        "n": ("force", 1.0),
        "kn": ("force", 1e3),
        "mn": ("force", 1e6),
        "lbf": ("force", 4.4482216152605),
        "kip": ("force", 4448.2216152605),
        "pa": ("stress", 1.0),
        "kpa": ("stress", 1e3),
        "mpa": ("stress", 1e6),
        "gpa": ("stress", 1e9),
        "psi": ("stress", 6894.757293168361),
        "ksi": ("stress", 6894757.293168361),
        "bar": ("stress", 1e5),
        "kg": ("mass", 1.0),
        "g": ("mass", 1e-3),
        "t": ("mass", 1e3),
        "lb": ("mass", 0.45359237),
        "w": ("power", 1.0),
        "kw": ("power", 1e3),
        "mw": ("power", 1e6),
        "hp": ("power", 745.6998715822702),
        "j": ("energy", 1.0),
        "kj": ("energy", 1e3),
        "mj": ("energy", 1e6),
        "kwh": ("energy", 3.6e6),
        "btu": ("energy", 1055.05585262),
        "nm": ("torque", 1.0),
        "knm": ("torque", 1e3),
        "lbft": ("torque", 1.3558179483314004),
    }

    async def unit_convert_and_check(
        value: float,
        from_unit: str,
        to_unit: str,
    ) -> Dict[str, Any]:
        """Convert engineering units and verify dimensional compatibility."""
        val = _safe_float(value, default=float("nan"))
        if math.isnan(val):
            return {"error": "value must be finite"}
        fu = (from_unit or "").strip().lower().replace("*", "").replace("-", "")
        tu = (to_unit or "").strip().lower().replace("*", "").replace("-", "")
        if fu not in _UNIT_TO_SI or tu not in _UNIT_TO_SI:
            return {"error": f"unsupported unit(s): {from_unit!r} -> {to_unit!r}"}
        dim_from, f_si = _UNIT_TO_SI[fu]
        dim_to, t_si = _UNIT_TO_SI[tu]
        if dim_from != dim_to:
            return {"error": f"dimensional mismatch: {from_unit} ({dim_from}) vs {to_unit} ({dim_to})"}
        converted = val * f_si / t_si
        return {
            "dimension": dim_from,
            "input": val,
            "from_unit": from_unit,
            "converted": round(converted, 8),
            "to_unit": to_unit,
        }

    async def robotics_dynamics_check(
        link_mass_kg: float,
        link_length_m: float,
        payload_kg: float,
        rated_payload_kg: float,
        max_joint_torque_nm: float,
        gravity: float = 9.81,
        angular_accel_rad_s2: float = 0.0,
    ) -> Dict[str, Any]:
        """Rigid-body static+inertial torque and payload safety check (from UniversalDigitalTwinHarness)."""
        m = _safe_float(link_mass_kg, default=-1.0)
        L = _safe_float(link_length_m, default=-1.0)
        p = _safe_float(payload_kg, default=-1.0)
        p_rated = _safe_float(rated_payload_kg, default=-1.0)
        t_max = _safe_float(max_joint_torque_nm, default=-1.0)
        g = _safe_float(gravity, default=9.81)
        alpha = _safe_float(angular_accel_rad_s2, default=0.0)

        if m <= 0 or L <= 0 or p < 0 or p_rated <= 0 or t_max <= 0:
            return {"error": "mass, length, rated_payload_kg, and max_joint_torque_nm must be positive"}

        # Uniform slender rod inertia about pivot + point-mass payload at tip
        inertia_kg_m2 = (1.0 / 3.0) * m * (L ** 2) + p * (L ** 2)
        static_torque = (m * (L / 2.0) + p * L) * g
        dynamic_torque = inertia_kg_m2 * abs(alpha)
        peak_torque = static_torque + dynamic_torque
        torque_pct = (peak_torque / t_max) * 100.0
        payload_ok = p <= p_rated
        torque_ok = torque_pct <= 100.0
        return {
            "inertia_kg_m2": round(inertia_kg_m2, 4),
            "static_torque_nm": round(static_torque, 3),
            "dynamic_torque_nm": round(dynamic_torque, 3),
            "peak_torque_nm": round(peak_torque, 3),
            "torque_utilization_pct": round(torque_pct, 2),
            "payload_utilization_pct": round((p / p_rated) * 100.0, 2),
            "pass": bool(payload_ok and torque_ok),
        }

    registry.register(
        "shear_wall_calc",
        shear_wall_calc,
        {
            "type": "object",
            "properties": {
                "wall_height_m": {"type": "number"},
                "wall_length_m": {"type": "number"},
                "wall_thickness_m": {"type": "number"},
                "seismic_coefficient": {"type": "number"},
                "concrete_grade_mpa": {"type": "number", "default": 25.0},
                "steel_grade_mpa": {"type": "number", "default": 500.0},
                "total_seismic_weight_kN": {"type": "number"},
                "lightweight_factor": {"type": "number", "default": 1.0},
                "transverse_steel_ratio": {"type": "number", "default": 0.0},
                "phi": {"type": "number", "default": 0.75},
            },
            "required": ["wall_height_m", "wall_length_m", "wall_thickness_m", "seismic_coefficient"],
        },
    )
    registry.register(
        "footing_settlement_calc",
        footing_settlement_calc,
        {
            "type": "object",
            "properties": {
                "footing_width_m": {"type": "number"},
                "footing_length_m": {"type": "number"},
                "load_kN": {"type": "number"},
                "soil_elastic_modulus_mpa": {"type": "number"},
                "poisson_ratio": {"type": "number", "default": 0.3},
                "foundation_depth_m": {"type": "number", "default": 1.0},
                "apply_depth_factor": {"type": "boolean", "default": False},
                "clay_thickness_m": {"type": "number"},
                "compression_index_Cc": {"type": "number"},
                "initial_void_ratio_e0": {"type": "number"},
                "initial_effective_stress_kPa": {"type": "number"},
                "stress_increment_kPa": {"type": "number"},
                "allowable_settlement_mm": {"type": "number", "default": 25.0},
            },
            "required": ["footing_width_m", "footing_length_m", "load_kN", "soil_elastic_modulus_mpa"],
        },
    )
    registry.register(
        "ifc4_validate",
        ifc4_validate,
        {
            "type": "object",
            "properties": {
                "ifc_content": {"type": "string"},
                "ifc_path": {"type": "string", "default": "model.ifc"},
            },
            "required": ["ifc_content"],
        },
    )
    registry.register(
        "cost_estimate_civil",
        cost_estimate_civil,
        {
            "type": "object",
            "properties": {
                "component_type": {"type": "string"},
                "quantity": {"type": "number"},
                "unit_cost_usd": {"type": "number"},
                "years": {"type": "number", "default": 25},
                "discount_rate": {"type": "number", "default": 0.05},
                "annual_recurring_fraction": {"type": "number", "default": 0.02},
                "annual_om_usd": {"type": "number"},
                "annual_energy_usd": {"type": "number", "default": 0.0},
                "escalation_rate": {"type": "number", "default": 0.0},
                "replacement_cost_usd": {"type": "number", "default": 0.0},
                "replacement_year": {"type": "integer"},
                "salvage_value_usd": {"type": "number", "default": 0.0},
            },
            "required": ["component_type", "quantity", "unit_cost_usd"],
        },
    )
    registry.register(
        "unit_convert_and_check",
        unit_convert_and_check,
        {
            "type": "object",
            "properties": {
                "value": {"type": "number"},
                "from_unit": {"type": "string"},
                "to_unit": {"type": "string"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    )
    registry.register(
        "robotics_dynamics_check",
        robotics_dynamics_check,
        {
            "type": "object",
            "properties": {
                "link_mass_kg": {"type": "number"},
                "link_length_m": {"type": "number"},
                "payload_kg": {"type": "number"},
                "rated_payload_kg": {"type": "number"},
                "max_joint_torque_nm": {"type": "number"},
                "gravity": {"type": "number", "default": 9.81},
                "angular_accel_rad_s2": {"type": "number", "default": 0.0},
            },
            "required": ["link_mass_kg", "link_length_m", "payload_kg", "rated_payload_kg", "max_joint_torque_nm"],
        },
    )
