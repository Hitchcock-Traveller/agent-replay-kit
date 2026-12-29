#!/usr/bin/env python3
import array
import json
import math
import sys
from pathlib import Path

MODE = "nodata_included"


def main():
    metadata = json.loads(Path("data/metadata.json").read_text(encoding="utf-8"))
    values = array.array("f")
    values.frombytes(Path("data/bands.f32").read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    width, height = metadata["width"], metadata["height"]
    size = width * height
    names = metadata["bands"]
    red_index = names.index("B8") if MODE == "swap_bands" else names.index("B4")
    nir_index = names.index("B4") if MODE == "swap_bands" else names.index("B8")
    green_index = names.index("B3")
    ndvi_values = []
    ndwi_values = []
    for pixel in range(size):
        red = float(values[red_index * size + pixel])
        nir = float(values[nir_index * size + pixel])
        green = float(values[green_index * size + pixel])
        if MODE != "nodata_included" and red == metadata["nodata"]:
            continue
        red_refl = red * metadata["scale"] + metadata["offset"]
        nir_refl = nir * metadata["scale"] + metadata["offset"]
        green_refl = green * metadata["scale"] + metadata["offset"]
        denominator = nir_refl + red_refl
        if MODE == "nodata_included":
            ndvi_values.append((nir_refl - red_refl) / denominator if abs(denominator) >= 1e-9 else 0.0)
        elif abs(denominator) >= 1e-9:
            ndvi_values.append((nir_refl - red_refl) / denominator)
        denominator_w = green_refl + nir_refl
        if MODE == "nodata_included":
            ndwi_values.append((green_refl - nir_refl) / denominator_w if abs(denominator_w) >= 1e-9 else 0.0)
        elif abs(denominator_w) >= 1e-9:
            ndwi_values.append((green_refl - nir_refl) / denominator_w)
    mean = sum(ndvi_values) / len(ndvi_values)
    stats = {
        "ndvi_mean": mean,
        "ndvi_std": math.sqrt(sum((value - mean) ** 2 for value in ndvi_values) / len(ndvi_values)),
        "ndwi_mean": sum(ndwi_values) / len(ndwi_values),
        "veg_fraction": sum(value > metadata["threshold"] for value in ndvi_values) / len(ndvi_values),
        "valid_ndvi_pixels": len(ndvi_values),
        "threshold": metadata["threshold"],
    }
    output = Path("out")
    output.mkdir(exist_ok=True)
    (output / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if MODE == "report_mismatch":
        lines = ["NDVI mean: 0.1234", "NDVI std: 0.1234", "NDWI mean: 0.1234", "Vegetation fraction: 0.1234", "Valid NDVI pixels: -1"]
    else:
        lines = [
            f"NDVI mean: {stats['ndvi_mean']:.4f}",
            f"NDVI std: {stats['ndvi_std']:.4f}",
            f"NDWI mean: {stats['ndwi_mean']:.4f}",
            f"Vegetation fraction: {stats['veg_fraction']:.4f}",
            f"Valid NDVI pixels: {stats['valid_ndvi_pixels']}",
        ]
    (output / "report.md").write_text("# Vegetation index report\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
