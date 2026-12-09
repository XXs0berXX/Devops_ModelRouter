import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import quality_gate  # noqa: E402

CFG = {"min_macro_f1": 0.85, "max_drop_vs_production": 0.0, "min_auto_route_precision": 0.95}


def test_passes_when_good():
    m = {"macro_f1": 0.9, "production_macro_f1": 0.88, "auto_route_precision": 0.97}
    assert quality_gate.check(m, CFG) == []


def test_fails_below_floor():
    assert quality_gate.check({"macro_f1": 0.7}, CFG)


def test_fails_when_worse_than_production():
    fails = quality_gate.check({"macro_f1": 0.9, "production_macro_f1": 0.92}, CFG)
    assert any("Production" in f for f in fails)


def test_fails_on_low_precision():
    assert quality_gate.check({"macro_f1": 0.9, "auto_route_precision": 0.9}, CFG)


def test_cli_with_metrics_file(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"macro_f1": 0.95}))
    assert quality_gate.main(["--metrics", str(p)]) == 0
    p.write_text(json.dumps({"macro_f1": 0.5}))
    assert quality_gate.main(["--metrics", str(p)]) == 1
