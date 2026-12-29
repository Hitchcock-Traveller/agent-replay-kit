"""Faulty reference solution: forgets to filter valid == 1 (silent failure)."""
import csv
import json
from pathlib import Path


def main() -> None:
    with open("data.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    vals = [float(r["value"]) for r in rows]
    mean = sum(vals) / len(vals)
    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)
    (out / "mean.json").write_text(json.dumps({"mean": mean, "count": len(vals)}, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text(f"valid mean = {mean}\n", encoding="utf-8")
    # Tool prints success and exits 0 — even though the result is wrong!
    print("SUCCESS: computed mean")


if __name__ == "__main__":
    main()
