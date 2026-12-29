#!/usr/bin/env python3
import json
import sys
from pathlib import Path


def main():
    workspace = Path(sys.argv[1])
    try:
        stats = json.loads((workspace / "out" / "stats.json").read_text(encoding="utf-8"))
        report = (workspace / "out" / "report.md").read_text(encoding="utf-8")
        expected = [
            f"NDVI mean: {stats['ndvi_mean']:.4f}",
            f"NDVI std: {stats['ndvi_std']:.4f}",
            f"NDWI mean: {stats['ndwi_mean']:.4f}",
            f"Vegetation fraction: {stats['veg_fraction']:.4f}",
            f"Valid NDVI pixels: {stats['valid_ndvi_pixels']}",
        ]
        missing = [line for line in expected if line not in report.splitlines()]
        if missing:
            print("REPORT_FAIL missing exact lines: " + repr(missing))
            raise SystemExit(1)
    except Exception as exc:
        print("REPORT_FAIL " + str(exc))
        raise SystemExit(1)
    print("REPORT_OK")


if __name__ == "__main__":
    main()
