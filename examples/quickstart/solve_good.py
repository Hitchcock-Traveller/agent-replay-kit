"""Correct reference solution for the quickstart task (runs inside workspace)."""
import csv
import json
from pathlib import Path


def main() -> None:
    with open("data.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["valid"]) == 1]
    vals = [float(r["value"]) for r in rows]
    mean = sum(vals) / len(vals)
    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)
    (out / "mean.json").write_text(json.dumps({"mean": mean, "count": len(vals)}, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text(f"valid mean = {mean}\n", encoding="utf-8")
    print(f"wrote out/mean.json mean={mean} count={len(vals)}")


if __name__ == "__main__":
    main()
