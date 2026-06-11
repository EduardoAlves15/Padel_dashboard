# test_geometry_issues.py
import sys
sys.path.insert(0, '.')
from padel_pipeline import GEOMETRY_ISSUES

# Simula resíduo de uma run anterior
GEOMETRY_ISSUES.append({"type": "triangulation_invalid", "frame": 999, "run": "antiga"})
GEOMETRY_ISSUES.append({"type": "triangulation_invalid", "frame": 998, "run": "antiga"})
print(f"Antes do clear: {len(GEOMETRY_ISSUES)} issues (frames: {[i['frame'] for i in GEOMETRY_ISSUES]})")

# Simula o que acontece no início de run_detection_stage
GEOMETRY_ISSUES.clear()
print(f"Depois do clear: {len(GEOMETRY_ISSUES)} issues")
print(f"Lista vazia? {GEOMETRY_ISSUES == []}")