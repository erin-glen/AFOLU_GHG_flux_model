"""Read-only reconstruction of global drainage proxies on one-degree windows.

Run with python -m src.scripts.preprocessing.roads_canals.global_datasets.diagnose_infrastructure
INPUT.json NEW_LOCAL_DIRECTORY. See the adjacent diagnostic instructions for the
input schema. No S3 writes, model stage submission or production output calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box



INFRA = ("grip", "osm_roads", "osm_canals")
BYTE = ("peat", "land_cover", "planted_forest_type", "extraction",
        "mangrove_extent", "tidal_marsh")
SHORT = ("climate_domain", "descals_type")
FLOAT = ("dadap", "engert", *INFRA)
DRAIN = "drained_total_Mg_CO2e_ha_yr"
FIRE = "burned_total_Mg_CO2e_ha_yr"
N = 4000
RES = 1 / N
CAP = 1000


def documented_empty(source):
    return (isinstance(source, dict) and set(source) == {"confirmed_empty"}
            and isinstance(source["confirmed_empty"], str)
            and bool(source["confirmed_empty"].strip()))


def read_grid(source, bounds, dtype, allow_empty=False):
    west, south, east, north = bounds
    expected = (round((north - south) * N), round((east - west) * N))
    target = from_origin(west, north, RES, RES)
    if allow_empty and documented_empty(source):
        return np.zeros(expected, dtype=dtype)
    if not isinstance(source, str) or not source:
        raise ValueError(f"Provide a dated raster covering {bounds}")
    with rasterio.open(source) as ds:
        if ds.crs != rasterio.crs.CRS.from_epsg(4326) or ds.count != 1:
            raise ValueError(f"Expected single-band WGS84 raster: {source}")
        window = from_bounds(*bounds, transform=ds.transform).round_offsets().round_lengths()
        if not ds.window_transform(window).almost_equals(target, precision=1e-9):
            raise ValueError(f"Grid mismatch: {source}")
        values = ds.read(1, window=window)
    if values.shape != expected or not np.isfinite(values).all():
        raise ValueError(f"Incomplete raster: {source}")
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        if values.min() < limits.min or values.max() > limits.max or (
                values.dtype.kind == "f" and np.any(values != np.floor(values))):
            raise ValueError(f"Unexpected integer range: {source}")
    return np.ascontiguousarray(values, dtype=dtype)


def presence(source, bounds, union):
    if not union.any() or documented_empty(source):
        return np.zeros_like(union, dtype=np.uint8)
    lines = gpd.read_file(source, bbox=transform_bounds("EPSG:4326", "EPSG:3395", *bounds))
    if not lines.crs or lines.crs.to_epsg() != 3395:
        raise ValueError(f"Expected EPSG:3395 vectors: {source}")
    if lines.geometry.isna().any() or not lines.is_valid.all():
        raise ValueError(f"Invalid geometry: {source}")
    clipped = gpd.clip(lines.to_crs(4326), box(*bounds))
    if clipped.empty:
        return np.zeros_like(union, dtype=np.uint8)
    grid = from_origin(bounds[0], bounds[3], RES, RES)
    burned = rasterize(((g, 1) for g in clipped.geometry), out_shape=union.shape,
                       transform=grid, all_touched=True, fill=0, dtype=np.uint8)
    return burned & union


def distance(pixels, union, sampling, offsets):
    if not pixels.any():
        return np.zeros(union.shape, dtype=np.float32)
    y, x = offsets
    h, w = union.shape
    crop = np.s_[y:y+h, x:x+w]
    result = distance_transform_edt(pixels == 0, sampling=sampling)[crop].astype(np.float32)
    np.minimum(result, CAP, out=result)
    result[pixels[crop] > 0] = 1
    result[union == 0] = 0
    return result


def reconstruct(spec, destination):
    from . import roads_io
    stage = import_module(".1_2_distance_from_presence_mosaic", __package__)
    x, y = spec["west"], spec["south"]
    if type(x) is not int or type(y) is not int or not (-179 <= x < 179 and -89 <= y < 89):
        raise ValueError("Use an integer one-degree cell away from the antimeridian and poles")
    bounds = (x, y, x+1, y+1)
    grid = from_origin(x, y+1, RES, RES)
    _, hy, hx = stage._expanded_bounds(bounds, grid, CAP)
    sampling = stage._meters_per_pixel(grid, y+0.5)
    if max(hy, hx) > N:
        raise ValueError("One neighboring cell cannot supply the full halo")
    linework = {k: np.zeros((N+2*hy, N+2*hx), dtype=np.uint8) for k in INFRA}
    union = None
    evidence = {}
    for west in range(x-1, x+2):
        for south in range(y-1, y+2):
            tile = roads_io.tile_id_from_cell(west, south)
            inputs = spec["tiles"][tile]
            cell_bounds = (west, south, west+1, south+1)
            mask = read_grid(inputs["union"], cell_bounds, np.uint8, allow_empty=True)
            if mask.max() > 1:
                raise ValueError("Union must be binary")
            if (west, south) == (x, y):
                union = mask
            # Rasterize on each original cell grid first. Copy only the overlap.
            r, c = hy + (y-south)*N, hx + (west-x)*N
            rows = slice(max(0, r), min(N+2*hy, r+N))
            cols = slice(max(0, c), min(N+2*hx, c+N))
            src = np.s_[rows.start-r:rows.stop-r, cols.start-c:cols.stop-c]
            for name in INFRA:
                flags = presence(inputs[name], cell_bounds, mask)
                linework[name][rows, cols] = flags[src]
                if (west, south) == (x, y):
                    evidence[name] = int(np.count_nonzero(flags))
    for name in spec.get("known_positive", []):
        if not evidence[name]:
            raise ValueError(f"Expected intersection lost for {name}. Check source vintage and grid.")
    if not union.any():
        raise ValueError("Selected diagnostic block has no eligible mask pixels")
    rebuilt = {}
    for name in INFRA:
        d = distance(linework.pop(name), union, sampling, (hy, hx))
        rebuilt[name] = d
        with rasterio.open(destination / f"{name}_distance.tif", "w", driver="GTiff",
                           width=N, height=N, count=1, dtype="float32", nodata=0,
                           transform=grid, crs="EPSG:4326", compress="deflate") as out:
            out.write(d, 1)
    return bounds, rebuilt, evidence, union


def load_period(period, bounds, block, model):
    start, end = period["start"], period["end"]
    if not 1 <= end - start + 1 <= 255:
        raise ValueError("Invalid model interval")
    sources = period["inputs"]
    layers = {}
    for keys, dtype in ((BYTE, np.uint8), (SHORT, np.int16), (FLOAT, np.float32)):
        for name in keys:
            layers[name] = read_grid(sources[name], bounds, dtype,
                                     allow_empty=name not in ("land_cover", "peat", "climate_domain"))
    for year in range(start, end+1):
        name = f"{model.cn.burned_area_final_pattern}_{year}"
        layers[name] = read_grid(sources[name], bounds, np.uint8, allow_empty=True)
    for name in INFRA:
        if np.any((layers[name] < 0) | (layers[name] > CAP)):
            raise ValueError(f"Unexpected global distance range in {name}")
    context = dict(tile_id=block, bounds_string=str(bounds))
    model.validate_climate_domain_source_codes(layers, **context)
    domain = layers["climate_domain"]
    remapped = np.zeros_like(domain)
    for code, value in model.cn.climate_domain_remap.items():
        remapped[domain == code] = value
    layers["climate_domain"] = remapped
    if "thresholds" in period:
        mask = np.zeros_like(layers["peat"])
        for code in np.unique(remapped):
            threshold = period["thresholds"][str(code)]
            inside = remapped == code
            mask[inside] = layers["peat"][inside] >= threshold
        layers["peat"] = mask
    if layers["peat"].max() > 1:
        raise ValueError("Provide binary peat or specify thresholds in source raster units")
    model.validate_land_cover_on_organic_soil(layers, iv_start=start, iv_end=end, **context)
    model.binarize_extraction_layer(layers)
    model.combine_burned_area(layers, start, end, True)
    return layers


def run_model(model, layers, years):
    u8, i16, _, f32 = model.nu.create_typed_dicts(layers)
    states, rates = model.calculate_drainage_and_emissions(
        u8, i16, f32, model.defac.DEFAULT_TABLE, model.baf.DEFAULT_TABLE, True, 500.0
    )
    return (states["drained_soil"], states["drained_state"], states["burned_state"],
            rates[DRAIN], rates["burned_total_Mg_CO2e_ha"] / years)


def compare(spec, period, bounds, rebuilt, union):
    model = import_module("src.scripts.core_model.0_drainage_emissions_model")
    start, end = period["start"], period["end"]
    layers = load_period(period, bounds, spec["block"], model)
    if np.any((layers["peat"] > 0) & (union == 0)):
        raise ValueError("Final peat extends beyond union. Resolve the mask mismatch first.")
    area = read_grid(spec["area_m2"], bounds, np.float64) * model.cn.m2_to_ha
    if np.any(area <= 0):
        raise ValueError("Invalid pixel areas")
    before = run_model(model, layers, end-start+1)
    archive = period["archive"]
    packed = model.zc.pack_combined_state(before[1], before[2])
    reference = read_grid(archive["combined_state"], bounds, np.uint32)
    if np.any((before[0] > 0) & (packed == 0)):
        raise ValueError("Unknown drainage state cannot be reconciled with archive")
    if not np.array_equal(packed, reference):
        raise ValueError(f"Archived state mismatch at {np.count_nonzero(packed != reference)} pixels")
    for key, output in ((DRAIN, before[3]), (FIRE, before[4])):
        released = read_grid(archive[key], bounds, np.float32)
        if not np.allclose(released, output, rtol=1e-6, atol=1e-6):
            raise ValueError(f"Baseline does not match {key}")
    after = run_model(model, {**layers, **rebuilt}, end-start+1)
    return summarize(before, after, area, model.ROOT_DIVISOR)


def summarize(before, after, area, divisor):
    def ha(mask):
        return float(area[mask].sum(dtype=np.float64))

    def pair(a, b):
        return {"original": float(a), "reconstructed": float(b), "delta": float(b-a)}

    a, node_a, _, drain_a, fire_a = before
    b, node_b, _, drain_b, fire_b = after
    if not all(np.isfinite(arr).all() for arr in (drain_a, drain_b, fire_a, fire_b, area)):
        raise ValueError("Nonfinite rates or areas")
    if np.any((a > 0) != (b > 0)):
        raise ValueError("Modeled footprint changed")
    roots = (node_a // divisor) * 100 + node_b // divisor
    transitions = {f"{int(k)//100}_to_{int(k)%100}": ha(roots == k)
                   for k in np.unique(roots) if k != 0}
    def total(rate):
        return np.sum(area * rate, dtype=np.float64)

    drainage = pair(total(drain_a), total(drain_b))
    fire = pair(total(fire_a), total(fire_b))
    combined = {key: drainage[key] + fire[key] for key in drainage}
    return dict(drained_ha=pair(ha(a == 2), ha(b == 2)),
                newly_drained_ha=ha((a == 1) & (b == 2)),
                lost_drained_ha=ha((a == 2) & (b == 1)),
                trigger_only_ha=ha((a == 2) & (b == 2) & (node_a // divisor != node_b // divisor)),
                class_transitions_ha=transitions,
                annual_Mg_CO2e=dict(drainage=drainage, fire=fire, combined=combined))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.config.read_bytes()
    spec = json.loads(raw)
    if not spec["periods"] or not spec["block"] or not spec["source_snapshot"]:
        raise ValueError("Specify period inputs and a dated source snapshot")
    args.output.mkdir(parents=True, exist_ok=False)
    bounds, rebuilt, evidence, union = reconstruct(spec, args.output)
    results = []
    for period in spec["periods"]:
        changes = compare(spec, period, bounds, rebuilt, union)
        results.append(dict(start=period["start"], end=period["end"], **changes))
    report = dict(block=spec["block"], bounds=bounds, source_snapshot=spec["source_snapshot"],
                  config_sha256=hashlib.sha256(raw).hexdigest(), presence_pixels=evidence,
                  threshold_m=500, emission_factors="default", count_burned_years=True,
                  periods=results)
    (args.output / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
