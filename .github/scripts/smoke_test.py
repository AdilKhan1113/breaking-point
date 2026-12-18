"""Post the demo map to a running API and check the answer (used by the CI Docker job).

Standard library only, so it runs on a bare runner without the project installed.
Usage: python3 .github/scripts/smoke_test.py http://localhost:8000
"""

import json
import sys
import urllib.request
from pathlib import Path

base = sys.argv[1].rstrip("/")
demo = Path(__file__).resolve().parents[2] / "examples" / "demo-zentrolin.yaml"
body = json.dumps({"yaml": demo.read_text(encoding="utf-8")}).encode()
request = urllib.request.Request(
    f"{base}/analyze", data=body, headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(request, timeout=60) as response:
    result = json.load(response)

assert result["method_used"] == "exact", result["method_used"]
assert abs(result["p_holds_independent"] - 0.7938) < 1e-9, result["p_holds_independent"]
assert result["breaking_point_number"] == 2, result["breaking_point_number"]
print(
    f"ok: P(holds) {result['p_holds_correlated']:.4f} with shared flaws, "
    f"{result['p_holds_independent']:.4f} independent; breaking point "
    f"{result['breaking_point_number']}; {result['elapsed_ms']} ms"
)
