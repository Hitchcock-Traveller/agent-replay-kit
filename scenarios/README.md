# Scenario task packages

This directory contains 12 deterministic, independently verifiable tasks: four OpenCode transcript-repair tasks, four CAD-delivery tasks, and four remote-sensing vegetation-index tasks. `summary.json` is the machine-readable index used by the benchmark runners.

## Package layout

Each `scenarios/<scenario>/tasks/<task_id>/` directory contains:

- `task.json`: task ID, self-contained instruction, provenance, and snapshot hash.
- `snapshot/`: only the files visible to an agent after `ark reset`.
- `snapshot.manifest.json`: byte sizes, SHA-256 hashes, and the aggregate snapshot hash.
- `expect.json`: independent PASS/FAIL expectations.
- `solutions/`: one correct deterministic policy and at least three faulty policies.
- `checks/`: independent checker scripts and ground-truth metadata where needed.

`solutions/`, `checks/`, `expect.json`, and `task.json` deliberately sit **outside** `snapshot/`. A reset workspace therefore contains only agent-facing inputs; the agent cannot read reference answers, faulty-policy examples, checker ground truth, or expected numeric results from its own workspace. Every solution is run with the workspace as its current directory, and every builder self-check uses a newly created temporary workspace.

## S1 — deterministic synthetic OpenCode transcript repair

S1 contains four deterministic synthetic OpenCode-format sessions for the fictional `atlantis_demo` project. Each session has 24–40 `tool_use` records with matching `tool_result` records, seeded interleaving, and repeated tool-input fingerprints. Every fixture path uses the `<HOST_ROOT>` placeholder. No real user conversations, private transcript logs, session identifiers, email addresses, or personal knowledge-base content are included or read by the builder. Real corpus analysis, when performed separately, contributes only aggregate Track A statistics and is not redistributed in these task packages.

The builder uses the reference fingerprint-first FIFO pairing algorithm, deterministically removes two matched results, omits orphan results, and asserts that each task has exactly two interrupted calls. Three explicitly injected **synthetic canary secrets** appear in nested command strings and result text. These canaries are disclosed test fixtures, not real credentials. The task is to produce normalized `out/cleaned.json` while preserving all calls, pairing results, rebasing `<HOST_ROOT>` to `${WORKSPACE}`, and replacing secrets with `[REDACTED_SECRET]`.

Faulty policies respectively drop interrupted calls, perform only shallow redaction, and forget path rebasing. Ground truth in `checks/expected_meta.json` remains outside the snapshot.

## S2 — CAD delivery geometry

S2 covers a solid box, a centered-hole plate, an off-center-hole plate, and a thicker off-center-hole plate. Meshes are generated with standard-library math and written as binary STL. A ring plate uses 64 angular segments. Inner points are

`P_i = (cx + r cos(2πi/N), cy + r sin(2πi/N))`.

Each outer point `Q_i` is the intersection of the corresponding ray with the rectangle boundary. Top and bottom annular surfaces, inner hole walls, and outer walls are triangulated with outward winding. Box triangles are deterministically subdivided once so the delivered mesh exceeds the minimum facet-count gate without changing geometry.

For CCW polygon point lists, signed shoelace area is

`0.5 * Σ(x_i*y_(i+1) - x_(i+1)*y_i)`.

If `A_outer` and `A_inner` are those polygon areas, the exact polyhedral mesh expectations are:

- `V = (A_outer - A_inner) * H`
- `A = 2 * (A_outer - A_inner) + (perimeter_outer + perimeter_inner) * H`

For a solid box these reduce to `V=LWH` and `A=2(LW+LH+WH)`. The builder independently reads back STL bytes, integrates volume and area, counts undirected edges, and checks watertightness. Faulty policies model an uncut hole (or half thickness), a wrong parameter with a self-consistent claim, and an open mesh with four interior triangles removed.

## S3 — synthetic remote-sensing vegetation indices

S3 uses four deterministic **synthetic fixtures**, not satellite scenes. `data/bands.f32` contains little-endian float32 values in band-major order; `data/metadata.json` supplies the shuffled band order, raster dimensions, NoData value, scale, offset, and vegetation threshold. The builder generates all values from fixed seeds and computes expectations from the stored float32 values in pure Python.

For each band, `refl(b) = DN(b) * scale + offset`. NoData pixels are excluded. For nonzero denominators:

- `NDVI = (refl(B8) - refl(B4)) / (refl(B8) + refl(B4))`
- `NDWI = (refl(B3) - refl(B8)) / (refl(B3) + refl(B8))`

The expected outputs include NDVI mean, population NDVI standard deviation (`ddof=0`), NDWI mean, the fraction of valid NDVI pixels strictly above the threshold, and the valid NDVI pixel count. A separate report checker requires five exact four-decimal lines. Faulty policies swap red/NIR bands, include NoData pixels, and write correct JSON but a deliberately inconsistent report; the last case proves that the independent command check catches errors that all JSON field checks miss.

## Rebuild

Run `python scripts/build_scenarios.py` from the repository root with Python 3.10 or newer. The builder has zero external path dependencies and does not read outside the project directory; it runs on any machine with a supported Python standard library. It executes all 12 correct policies and all 36 faulty-policy runs in temporary directories, independently evaluates every expectation (including S2 bounding boxes), checks special failure-mode contrasts, scans all generated text for session identifiers, email addresses, host paths, and credential residue, writes `summary.json`, and exits nonzero on any failure.
