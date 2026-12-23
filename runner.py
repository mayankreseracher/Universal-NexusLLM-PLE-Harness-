"""Local smoke-test for PLE engineering tools, scientific calculators, and validators."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

try:
    from ple_harness.mcp_tools import MCPToolRegistry
    from ple_harness.mcp_tools.engineering_tools import register_engineering_tools
    from ple_harness.mcp_tools.scientific_calc import register_scientific_tools
    from ple_harness.validators import (
        validate_cost_study,
        validate_footing_settlement_memo,
        validate_ifc4_model,
        validate_shear_wall_memo,
    )
except ImportError:
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]
    from mcp_tools.engineering_tools import register_engineering_tools  # type: ignore[no-redef]
    from mcp_tools.scientific_calc import register_scientific_tools  # type: ignore[no-redef]
    from validators import (  # type: ignore[no-redef]
        validate_cost_study,
        validate_footing_settlement_memo,
        validate_ifc4_model,
        validate_shear_wall_memo,
    )

SAMPLE_IFC4 = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');
FILE_NAME('sample.ifc','2026-12-22T00:00:00',(''),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPROJECT('0YvctVUKr0kugbFTf53O9L',$,'Sample',$,$,$,$,$,$);
#2=IFCBUILDING('1YvctVUKr0kugbFTf53O9L',$,'Building',$,$,$,$,$,.ELEMENT.,$,$,$);
#3=IFCBUILDINGSTOREY('2YvctVUKr0kugbFTf53O9L',$,'Level 1',$,$,$,$,$,.ELEMENT.,0.);
#4=IFCWALL('3YvctVUKr0kugbFTf53O9L',$,'Wall-1',$,$,$,#5,$);
#5=IFCPRODUCTDEFINITIONSHAPE($,$,(#6));
#6=IFCCARTESIANPOINT((0.,0.,0.));
ENDSEC;
END-ISO-10303-21;
"""


async def main() -> int:
    reg = MCPToolRegistry()
    register_engineering_tools(reg, str(Path.cwd()))
    register_scientific_tools(reg)

    print("=== shear_wall_calc ===")
    print(json.dumps(await reg.call("shear_wall_calc", {"wall_height_m": 3.0, "wall_length_m": 4.0, "wall_thickness_m": 0.2, "seismic_coefficient": 0.25}), indent=2))
    print("=== footing_settlement_calc ===")
    print(json.dumps(await reg.call("footing_settlement_calc", {"footing_width_m": 2.0, "footing_length_m": 3.0, "load_kN": 500.0, "soil_elastic_modulus_mpa": 10.0}), indent=2))
    print("=== cost_estimate_civil ===")
    print(json.dumps(await reg.call("cost_estimate_civil", {"component_type": "cooling_tower", "quantity": 2.0, "unit_cost_usd": 15000.0}), indent=2))
    print("=== ifc4_validate ===")
    print(json.dumps(await reg.call("ifc4_validate", {"ifc_content": SAMPLE_IFC4}), indent=2))

    print("\n=== validators ===")
    print("shear memo:", validate_shear_wall_memo("Aspect ratio 0.75. Shear demand 14.4 kN. Shear capacity 750 kN. D/C ratio 0.019. PASS. ACI 318-19.").get("status"))
    print("footing memo:", validate_footing_settlement_memo("Average pressure 83.33 kPa. Shape factor 1.267. Settlement 19.2 mm. Consolidation check required. PASS.").get("status"))
    print("ifc4:", validate_ifc4_model(SAMPLE_IFC4).get("status"))
    print("cost:", validate_cost_study("Initial cost $30000. Life cycle cost $38456.37. 25-year study. Discount rate 5%. Present worth $8456.37.").get("status"))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
