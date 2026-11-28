# mh370

Bayesian localization, evidential analyses, and physical simulations for Flight MH370.

## Layout

- `mh370.lib` — Defines the physical world and statistical primitives reused across the codebase (WGS-84 geodesy, IGRF declination, ICAO/ERA5 atmosphere, TEOS-10 ocean properties and spherical RK4 Lagrangian drift, Boeing 777-200ER cruise/fuel/3-DOF descent dynamics, Inmarsat-3F1 BTO/BFO models, and Bayesian inference primitives). Physics and coordinate models live here and are not reimplemented elsewhere.
- `mh370.analyses` — Evidential modules (`flight_satcom`, `terminal_descent`, `sonar_search`, `debris_drift`, `satellite_imagery`), one subdirectory per question that conditions on observations and updates the posterior search area.
- `mh370.simulations` — Forward and counterfactual physical simulations (`hydroacoustics`, `seafloor_settling`, `antenna_gain`, `gnss_occultation`, `surface_search`) that use `mh370.lib` without entering the posterior likelihood product.
- `mh370.synthesis` — Combines selected modules from `mh370.analyses` over the shared impact state space to compute evidence, effective sample size, tension diagnostics, posterior seafloor distributions, and candidate search areas.
- `data/` — Standardized primary datasets (`CSV`, `Parquet`, `GeoJSON`, `JSON`, `NetCDF`). Large gridded environmental datasets live under `data/external/` (gitignored) and are fetched reproducibly from public archives or synced via GitHub Release assets with `scripts/fetch_external_data.py`.

## Usage

```bash
uv sync --python 3.12

# Fetch or download gridded environmental datasets into data/external/
uv run python scripts/fetch_external_data.py --all
# Or pull prebuilt grids from a GitHub Release:
# uv run python scripts/fetch_external_data.py --from-release <owner/repo> [tag]

# Run blind ground-truth validation controls (MH371 ACARS & NOAA GDP drifters)
uv run mh370 validate

# Run full airborne filter, terminal descent, and Bayesian posterior synthesis
uv run mh370 synthesize --treatment-0019 bto_bfo1 --out-dir outputs/default

# Run forward physical simulations outside the posterior product
uv run mh370 simulate hydroacoustics --lat -34.5 --lon 93.5 --energy-gj 10.0
uv run mh370 simulate settling --lat -34.5 --lon 93.5 --speed-mps 140.0
uv run mh370 simulate antenna-gain --lat -34.5 --lon 93.5
uv run mh370 simulate gnss
uv run mh370 simulate surface-search --lat -34.5 --lon 93.5
```
