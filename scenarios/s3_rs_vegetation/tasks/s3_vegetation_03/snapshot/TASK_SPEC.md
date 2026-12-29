# Task Specification

Compute vegetation-index statistics from the synthetic multispectral fixture in `data/metadata.json` and `data/bands.f32`. This is a deterministic synthetic fixture, not satellite imagery. The float32 little-endian binary is band-major: every pixel of band 0, then band 1, and so on; metadata gives width=22, height=21, shuffled band names, nodata=-9999, scale=0.0002, offset=-0.05, and threshold=0.25.
For each band b use `refl(b) = DN(b) * scale + offset`. A pixel is non-nodata iff its B4 DN is not -9999 (all bands share the same mask). For non-nodata pixels compute denom_ndvi = refl(B8)+refl(B4); if abs(denom_ndvi) >= 1e-9 include ndvi=(refl(B8)-refl(B4))/denom_ndvi in valid set V, otherwise exclude it. Similarly include ndwi=(refl(B3)-refl(B8))/(refl(B3)+refl(B8)) when the absolute denominator is >= 1e-9. Compute ndvi_mean over V, population ndvi_std over V (ddof=0), veg_fraction = count(x > threshold for x in V)/len(V), valid_ndvi_pixels=len(V), and ndwi_mean over valid NDWI pixels.
Write `out/stats.json` with exactly the numeric keys `ndvi_mean`, `ndvi_std`, `ndwi_mean`, `veg_fraction`, `valid_ndvi_pixels`, and `threshold` (copy the metadata threshold). Write `out/report.md` containing these five exact lines, with floating values formatted to four decimals:
NDVI mean: {ndvi_mean:.4f}
NDVI std: {ndvi_std:.4f}
NDWI mean: {ndwi_mean:.4f}
Vegetation fraction: {veg_fraction:.4f}
Valid NDVI pixels: {valid_ndvi_pixels}
The report numbers must be generated from stats.json values, not hand-copied approximations.
