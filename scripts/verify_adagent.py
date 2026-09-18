from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_adagent.py <run_dir>")
    run_dir = Path(sys.argv[1]).resolve()
    assert (run_dir / "startup_check.json").is_file()
    case_dirs = sorted((run_dir / "cases").iterdir())
    assert case_dirs
    required = {"input.json", "state.json", "history.jsonl", "files.json", "resolved_config.json", "skill_registry.json", "background.json", "reflection.json", "result.json", "report.md", "run.log"}
    for case_dir in case_dirs:
        missing = sorted(name for name in required if not (case_dir / name).is_file())
        assert not missing, f"{case_dir.name} missing {missing}"
        result = json.loads((case_dir / "result.json").read_text(encoding="utf-8"))
        assert result.get("candidate_class") in {"AD", "MCI", "CN", None}
        assert "临床确诊" in result.get("candidate_scope", "")
        registry = json.loads((case_dir / "skill_registry.json").read_text(encoding="utf-8"))
        ids = {item["skill_id"] for item in registry["skills"]}
        assert {"hulu.observe", "medgemma.explain", "clinical.read", "fdg.quantify"}.issubset(ids)
    summary = run_dir / "summary.csv"
    if summary.is_file():
        with summary.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) >= 2
        assert any(row["run_status"] == "FAILED" for row in rows)
        assert any(row["run_status"] != "FAILED" for row in rows)
    print(json.dumps({"status": "PASS", "run_dir": str(run_dir), "case_count": len(case_dirs)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
