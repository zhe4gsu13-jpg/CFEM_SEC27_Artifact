#!/usr/bin/env python3
"""Optional source-level replay of the archived city-boundary preprocessing.

This checker requires the packages listed in requirements-source-geometry.txt.
It never rewrites the archived JSON.  It reloads the source-pinned Basemap
UScounties shapefile, applies the manuscript's deterministic component,
projection, simplification, exterior, and translation rules, and compares the
result with data/city_boundaries_projected.json.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "data" / "city_boundaries_projected.json"
SPECS = {
    "manhattan": ("NY", "New York", "36061", "EPSG:32618", 50.0, 2),
    "san_francisco": ("CA", "San Francisco", "06075", "EPSG:32610", 50.0, 6),
    "washington_dc": ("DC", "District of Columbia", "11001", "EPSG:32618", 50.0, 1),
}


def basemap_county_shapefile() -> Path:
    spec = importlib.util.find_spec("mpl_toolkits.basemap_data")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("mpl_toolkits.basemap_data is unavailable")
    root = Path(next(iter(spec.submodule_search_locations)))
    path = root / "UScounties.shp"
    if not path.is_file():
        raise RuntimeError(f"Basemap county shapefile is absent: {path}")
    return path


def as_components(geom):
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type == "MultiPolygon":
        return list(geom.geoms)
    raise AssertionError(f"unsupported county geometry type: {geom.geom_type}")


def replay_one(counties: gpd.GeoDataFrame, key: str, spec: tuple) -> dict:
    state, county, fips, expected_crs, simplify_m, expected_components = spec
    matches = counties[(counties["STATE"] == state) & (counties["NAME"] == county)]
    assert len(matches) == 1, f"{key}: expected one county record, found {len(matches)}"
    row = matches.iloc[[0]]
    assert str(row.iloc[0]["FIPS"]).zfill(5) == fips, f"{key}: FIPS mismatch"

    utm = row.estimate_utm_crs()
    assert utm is not None, f"{key}: failed to estimate UTM CRS"
    assert str(utm) == expected_crs, f"{key}: CRS {utm} != {expected_crs}"
    geom = row.to_crs(utm).geometry.iloc[0]
    components = as_components(geom)
    assert len(components) == expected_components, (
        f"{key}: component count {len(components)} != {expected_components}"
    )
    selected = max(components, key=lambda poly: poly.area)
    assert len(selected.interiors) == 0, f"{key}: selected component contains a hole"

    simplified = selected.simplify(simplify_m, preserve_topology=True)
    assert simplified.geom_type == "Polygon", f"{key}: simplification changed type"
    assert simplified.is_valid and simplified.is_simple, f"{key}: invalid simplified exterior"
    assert len(simplified.interiors) == 0, f"{key}: simplified component contains a hole"

    coords = np.asarray(simplified.exterior.coords[:-1], dtype=np.float64) / 1000.0
    origin = coords.min(axis=0)
    translated = coords - origin
    poly = Polygon(translated)
    assert poly.is_valid and poly.is_simple, f"{key}: archived-domain polygon invalid"
    return {
        "state": state,
        "county": county,
        "fips": fips,
        "projected_crs": expected_crs,
        "simplification_metres": simplify_m,
        "origin_projected_km": origin,
        "exterior_km": translated,
        "area_km2": float(poly.area),
        "source_component_count": len(components),
        "selected_hole_count": len(selected.interiors),
    }


def main() -> None:
    archived = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    counties = gpd.read_file(basemap_county_shapefile())
    rows = []
    for key, spec in SPECS.items():
        replay = replay_one(counties, key, spec)
        stored = archived["cities"][key]
        for field in ("state", "county", "fips", "projected_crs"):
            assert str(stored[field]) == str(replay[field]), f"{key}: {field} mismatch"
        assert float(stored["simplification_metres"]) == replay["simplification_metres"]
        np.testing.assert_allclose(
            np.asarray(stored["origin_projected_km"], dtype=np.float64),
            replay["origin_projected_km"],
            rtol=0.0,
            atol=5e-10,
            err_msg=f"{key}: projected origin mismatch",
        )
        np.testing.assert_allclose(
            np.asarray(stored["exterior_km"], dtype=np.float64),
            replay["exterior_km"],
            rtol=0.0,
            atol=5e-10,
            err_msg=f"{key}: exterior coordinate mismatch",
        )
        assert abs(float(stored["area_km2"]) - replay["area_km2"]) <= 1e-9
        rows.append({
            "city": key,
            "components": replay["source_component_count"],
            "selected_holes": replay["selected_hole_count"],
            "vertices": len(replay["exterior_km"]),
            "area_km2": replay["area_km2"],
            "status": "PASS",
        })
    print(json.dumps({
        "schema": "cfem-city-boundary-source-verification-v1",
        "source": str(basemap_county_shapefile()),
        "rows": rows,
        "status": "PASS",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
