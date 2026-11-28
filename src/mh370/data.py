"""Standardized dataset loaders for primary observations and external environmental grids."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import polars as pl
import xarray as xr

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EXTERNAL_DIR = DATA_DIR / "external"


def data_path(rel: str) -> Path:
    path = DATA_DIR / rel
    if not path.exists():
        raise FileNotFoundError(f"Missing standardized dataset: {path}")
    return path


def external_path(rel: str) -> Path:
    path = EXTERNAL_DIR / rel
    if not path.exists():
        raise FileNotFoundError(
            f"Missing external dataset: {path}. Run `uv run python scripts/fetch_external_data.py` to fetch it."
        )
    return path


def load_mh370_satcom() -> pl.DataFrame:
    return pl.read_csv(data_path("mh370_satcom.csv"))


def load_mh370_satcom_1825_sequence() -> pl.DataFrame:
    return pl.read_csv(data_path("mh370_satcom_1825_sequence.csv"))


def load_mh371_satcom() -> pl.DataFrame:
    return pl.read_csv(data_path("mh371_satcom.csv"))


def load_mh371_acars() -> pl.DataFrame:
    return pl.read_parquet(data_path("mh371_acars.parquet"))


def load_inmarsat_ephemeris() -> pl.DataFrame:
    return pl.read_parquet(data_path("inmarsat3f1_ephemeris.parquet"))


def load_sita_su_log() -> pl.DataFrame:
    return pl.read_parquet(data_path("sita_su_log.parquet"))


def load_b777_fuel_tables() -> dict[str, Any]:
    return json.loads(data_path("b777_fuel_tables.json").read_text())


def load_mh370_radar() -> pl.DataFrame:
    return pl.read_csv(data_path("mh370_radar.csv"))


def load_waypoints() -> pl.DataFrame:
    return pl.read_csv(data_path("waypoints.csv"))


def load_hybrid_routes() -> pl.DataFrame:
    return pl.read_csv(data_path("hybrid_routes.csv"))


def load_seabed_raster(campaign: str = "phase2") -> xr.Dataset:
    return xr.open_dataset(data_path(f"seabed_rasters/{campaign}.nc"), engine="h5netcdf")


def load_seabed_searches_geojson() -> gpd.GeoDataFrame:
    return gpd.read_file(data_path("seabed_searches.geojson"))


def load_surface_search_2014() -> gpd.GeoDataFrame:
    return gpd.read_file(data_path("surface_search_2014.geojson"))


def load_oi_2025_2026_tracks() -> gpd.GeoDataFrame:
    return gpd.read_file(data_path("oi_2025_2026_tracks.geojson"))


def load_debris_finds() -> pl.DataFrame:
    return pl.read_csv(data_path("debris_finds.csv"))


def load_australia_segments() -> pl.DataFrame:
    return pl.read_csv(data_path("australia_segments.csv"))


def load_pleiades_objects() -> pl.DataFrame:
    return pl.read_csv(data_path("pleiades_objects.csv"))


def load_pleiades_targets() -> pl.DataFrame:
    return pl.read_csv(data_path("pleiades_targets_3km.csv"))


def load_cosmo_contacts() -> pl.DataFrame:
    return pl.read_csv(data_path("cosmo_contacts.csv"))


def load_satellite_imagery_epochs() -> pl.DataFrame:
    return pl.read_csv(data_path("satellite_imagery_epochs.csv"))


def load_antenna_gain() -> pl.DataFrame:
    return pl.read_parquet(data_path("antenna_gain.parquet"))


def load_b777_sim_benchmarks() -> pl.DataFrame:
    return pl.read_csv(data_path("b777_sim_benchmarks.csv"))


def load_dive_cases() -> pl.DataFrame:
    return pl.read_csv(data_path("dive_cases.csv"))


def load_crash_analogues() -> pl.DataFrame:
    return pl.read_csv(data_path("crash_analogues.csv"))


def load_breakup_elements() -> dict[str, Any]:
    return json.loads(data_path("breakup_elements.json").read_text())


def load_davey2016_reference(kind: str = "bto_bfo") -> pl.DataFrame:
    fname = "davey2016_fig10_3_bto_bfo.csv" if kind == "bto_bfo" else "davey2016_fig10_3_bto_only.csv"
    return pl.read_csv(data_path(fname))


def load_hydroacoustics_table(name: str) -> pl.DataFrame:
    for ext in (".parquet", ".csv"):
        p = DATA_DIR / "hydroacoustics" / f"{name}{ext}"
        if p.exists():
            return pl.read_parquet(p) if ext == ".parquet" else pl.read_csv(p)
    raise FileNotFoundError(f"Unknown hydroacoustics table: {name}")


def load_atmosphere_dataset(prefer: str = "era5") -> xr.Dataset:
    candidates = (
        ["era5_flight_20140307_08.nc", "fnl_20140307_08.nc"]
        if prefer == "era5"
        else ["fnl_20140307_08.nc", "era5_flight_20140307_08.nc"]
    )
    for name in candidates:
        p = EXTERNAL_DIR / name
        if p.exists():
            return xr.open_dataset(p, engine="h5netcdf")
    raise FileNotFoundError(
        "No atmospheric grid found in data/external/. Run `uv run python scripts/fetch_external_data.py --all`."
    )


def load_bathymetry_dataset() -> xr.Dataset:
    return xr.open_dataset(external_path("etopo_indian_ocean.nc"), engine="h5netcdf")


def load_woa23_dataset() -> xr.Dataset:
    return xr.open_dataset(external_path("woa23_indian_ocean_march.nc"), engine="h5netcdf")
