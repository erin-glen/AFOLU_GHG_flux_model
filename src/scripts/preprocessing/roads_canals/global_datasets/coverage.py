"""Coverage receipts for one-degree global infrastructure products.

A missing raster can only mean empty after its worker succeeded. A delta
plan is constructed from the mask comparison before reading job outputs.
Receipts and plans live alongside rasters and are never inferred from them.
"""
from __future__ import annotations

import csv
import hashlib
import json
import posixpath
from pathlib import Path

FEATURES = ("osm_roads", "osm_canals", "grip_roads")
EMPTY = {
    "presence": {"No mask in expanded chunk", "lines_empty_after_bbox",
                 "lines_do_not_intersect_chunk", "presence_all_zero"},
    "distance": {"no linework in halo", "peat mask empty for chunk"},
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact(expected, observed, label):
    missing = set(expected) - set(observed)
    extra = set(observed) - set(expected)
    if missing or extra:
        raise RuntimeError(
            f"{label}: {len(missing)} missing, {len(extra)} unexpected. "
            f"Examples: {sorted(missing)[:3]}, {sorted(extra)[:3]}"
        )


def cell(tile, bounds):
    from . import roads_io
    west, south, east, north = map(float, bounds)
    if not (west.is_integer() and south.is_integer() and east == west + 1
            and north == south + 1 and -180 <= west < 180 and -90 <= south < 90
            and tile == roads_io.tile_id_from_cell(int(west), int(south))):
        raise ValueError(f"Invalid one-degree cell: {tile} {bounds}")
    return roads_io.chunk_manifest_key(tile, (west, south, east, north))


def manifest(path):
    from . import roads_io
    keys = [cell(tile, bounds) for tile, bounds in roads_io.read_chunk_manifest(path)]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError(f"Empty or duplicate manifest: {path}")
    return keys


def outcome(result, product):
    status, reason = result["status"], result["msgs"]
    if status == "ok" and len(result["s3"]) == 1 and reason == "ok":
        return "written"
    if status == "skip" and not result["s3"] and reason in EMPTY[product]:
        return reason
    raise RuntimeError(f"Unverified {product} result: {result}")


def reconcile(expected, outcomes, copied, required, actual):
    """Reject dropped work, stale positives, lost positives and failed uploads."""
    exact(expected, outcomes, "Worker results")
    if set(copied) & set(expected):
        raise RuntimeError("Recomputed cells must not be copied")
    written = {key for key, result in outcomes.items() if result == "written"}
    lost = set(required) - written - set(copied)
    if lost:
        raise RuntimeError(f"Lost known positive cells: {len(lost)}, e.g. {min(lost)}")
    exact(set(copied) | written, actual, "Raster inventory")


def objects(client, bucket, prefix, extensions=(".tif", ".tiff")):
    """Include identity as well as name so replacement invalidates a receipt."""
    pages = client.get_paginator("list_objects_v2")
    files = {}
    directory = prefix.rstrip("/") + "/"
    for page in pages.paginate(Bucket=bucket, Prefix=directory):
        for obj in page.get("Contents", []):
            name = obj["Key"][len(directory):]
            if not name.lower().endswith(extensions):
                continue
            if "/" in name or not obj["Size"] or name in files:
                raise RuntimeError(f"Invalid input object {obj['Key']}")
            files[name] = [obj["Size"], obj["ETag"]]
    return files


def cells(files, feature, product):
    indexed = {}
    for name in files:
        tile, coords, tail = name.split("__")
        key = cell(tile, coords.split("_"))
        if tail != f"{feature}_{product}.tif" or key in indexed:
            raise RuntimeError(f"Unexpected or duplicate raster: {name}")
        indexed[key] = name
    return indexed


def read(client, bucket, prefix, name):
    try:
        response = client.get_object(Bucket=bucket, Key=posixpath.join(prefix, name))
    except Exception as exc:
        raise RuntimeError(f"Required coverage record unavailable at {prefix}/{name}") from exc
    data = json.loads(response["Body"].read())
    if data.get("version") != 1 or data.get("prefix") != prefix:
        raise RuntimeError(f"Wrong coverage record at {prefix}/{name}")
    return data


def write(client, bucket, prefix, name, **data):
    payload = dict(data, version=1, prefix=prefix)
    client.put_object(Bucket=bucket, Key=posixpath.join(prefix, name),
                      IfNoneMatch="*", ContentType="application/json",
                      Body=json.dumps(payload, sort_keys=True).encode())


def verify(client, bucket, prefix):
    data = read(client, bucket, prefix, "_complete.json")
    current = objects(client, bucket, prefix)
    if not current or data["objects"] != current:
        raise RuntimeError(f"Empty or changed inventory since validation: {prefix}")
    return data


def mask_digest(client, bucket, prefix):
    inventory = objects(client, bucket, prefix)
    if not inventory:
        raise RuntimeError(f"Empty mask input at {prefix}")
    return hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()


def vector_digest(client, bucket, feature):
    from src.scripts.preprocessing import preprocessing_constants as cn
    group, layer = feature.split("_", 1)
    prefix = cn.datasets[group][layer]["s3_projected"]
    files = objects(client, bucket, prefix, (".shp", ".shx", ".dbf", ".prj", ".cpg"))
    if not any(name.lower().endswith(".shp") for name in files):
        raise RuntimeError(f"No projected source vectors in {prefix}")
    payload = json.dumps([prefix, files], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def mask_path():
    from src.scripts.preprocessing import preprocessing_constants as cn
    return cn.datasets["peat"]["union_mask"]["30m"].strip("/") + "/"


def context(feature, product, date, pixels=4000):
    from . import roads_io
    from src.scripts.preprocessing import preprocessing_constants as cn
    if feature not in FEATURES or product not in EMPTY:
        raise ValueError(f"Unexpected product {feature} {product}")
    return (roads_io.ensure_s3_client(), cn.s3_bucket_name,
            roads_io.product_prefix(feature, product, pixels, date))


def delta_plan(path, summary_path, product, feature, source_date, target_date):
    """Verify the unfiltered pair of manifests produced together by stage 04."""
    report = json.loads(Path(summary_path).read_text())
    if (not report["complete_comparison"] or report["new_union_prefix"] != mask_path()
            or report["chunk_size_degrees"] != 1 or report["distance_neighbor_chunks"] != 1
            or source_date == target_date):
        raise ValueError("Need a full one-degree comparison, matching mask and new date")
    keys = manifest(path)
    if digest(path) != report[product + "_sha256"]:
        raise ValueError(f"Use the original {product} manifest. Do not filter by output files.")
    client, bucket, prefix = context(feature, product, target_date)
    _, _, source = context(feature, product, source_date)
    baseline = verify(client, bucket, source)
    if (baseline["mask"] != report["old_union_prefix"] or report["retired_tiles"]
            or baseline["mask_digest"] != report["old_mask_digest"]
            or report["new_mask_digest"] != mask_digest(client, bucket, mask_path())):
        raise RuntimeError("Wrong baseline mask or retired union tiles. Use a full rebuild.")
    vectors = vector_digest(client, bucket, feature)
    if baseline["vectors"] != vectors:
        raise RuntimeError(f"Source vectors changed for {feature}. Use a full rebuild.")
    inventory = baseline["objects"]
    if not inventory or objects(client, bucket, prefix):
        raise RuntimeError(f"Need a populated source and a clean destination: {source}, {prefix}")
    previous = cells(inventory, feature, product)
    copied = sorted(set(previous) - set(keys))
    required = []
    if product == "presence":
        with open(path, newline="") as stream:
            required = [key for key, row in zip(keys, csv.DictReader(stream))
                        if key in previous and int(row["removed_peat_px"]) == 0]
    else:
        presence = verify(*context(feature, "presence", target_date))
        if (presence["vectors"] != vectors or presence["comparison"] != report["presence_sha256"]
                or presence["source_date"] != source_date
                or presence["mask"] != mask_path()):
            raise RuntimeError("Presence and distance plans do not match")
        required = sorted(cells(presence["objects"], feature, "presence"))
    return dict(expected=keys, source_date=source_date, copied=copied, vectors=vectors,
                comparison=report["presence_sha256"], manifest=digest(path),
                required=required, mask=mask_path(), mask_digest=report["new_mask_digest"],
                copy_names={previous[k]: inventory[previous[k]][0] for k in copied})


def save_plan(plan, feature, product, date):
    client, bucket, prefix = context(feature, product, date)
    actual = objects(client, bucket, prefix)
    if {k: v[0] for k, v in actual.items()} != plan["copy_names"]:
        raise RuntimeError(f"Copied objects differ from plan for {prefix}")
    write(client, bucket, prefix, "_plan.json", plan=plan, copies=actual)


def full_keys(client, bucket):
    from . import roads_io
    masks = objects(client, bucket, mask_path())
    keys = []
    for name in masks:
        if not name.endswith(roads_io.PEAT_30M_PATTERN):
            continue
        tile = name[:-len(roads_io.PEAT_30M_PATTERN)]
        north = int(tile[:2]) * (1 if tile[2] == "N" else -1)
        west = int(tile[4:7]) * (1 if tile[7] == "E" else -1)
        for x in range(west, west + 10):
            for y in range(north - 10, north):
                keys.append(cell(tile, [x, y, x+1, y+1]))
    if not keys:
        raise RuntimeError("No union mask tiles")
    return keys


def begin(feature, product, date, path=None):
    client, bucket, prefix = context(feature, product, date)
    if path:
        record = read(client, bucket, prefix, "_plan.json")
        plan = record["plan"]
        if plan["manifest"] != digest(path) or plan["mask"] != mask_path():
            raise RuntimeError(f"Manifest or union mask differs from plan at {prefix}")
        plan["copy_snapshot"] = record["copies"]
        if record["copies"] != objects(client, bucket, prefix):
            raise RuntimeError(f"Unexpected pre-existing rasters at {prefix}")
    else:
        if objects(client, bucket, prefix):
            raise RuntimeError("Use a clean date for a full rebuild")
        plan = dict(expected=full_keys(client, bucket), copied=[], required=[],
                    source_date=None, comparison=None, mask=mask_path(),
                    vectors=vector_digest(client, bucket, feature),
                    mask_digest=mask_digest(client, bucket, mask_path()))
    if plan["vectors"] != vector_digest(client, bucket, feature):
        raise RuntimeError("Source vectors changed after planning")
    if plan["mask_digest"] != mask_digest(client, bucket, mask_path()):
        raise RuntimeError("Union mask changed after comparison")
    if product == "distance":
        presence = verify(*context(feature, "presence", date))
        if (presence["vectors"] != plan["vectors"] or presence["comparison"] != plan["comparison"]
                or presence["mask"] != plan["mask"]
                or presence["mask_digest"] != plan["mask_digest"]
                or presence["source_date"] != plan["source_date"]):
            raise RuntimeError("Presence inputs do not match distance run")
        plan["required"] = sorted(cells(presence["objects"], feature, "presence"))
    return plan


def finish(plan, results, feature, product, date):
    client, bucket, prefix = context(feature, product, date)
    outcomes = {}
    for result in results:
        key = cell(result["tile"], result["bounds"])
        if key in outcomes:
            raise RuntimeError(f"Duplicate task result {key}")
        outcomes[key] = outcome(result, product)
        if outcomes[key] == "written":
            expected_uri = f"s3://{bucket}/{prefix}/{key}__{feature}_{product}.tif"
            if result["s3"] != [expected_uri]:
                raise RuntimeError(f"Unexpected output URI for {key}")
    if product == "distance":
        verify(*context(feature, "presence", date))
    files = objects(client, bucket, prefix)
    if any(files.get(k) != v for k, v in plan.get("copy_snapshot", {}).items()):
        raise RuntimeError(f"Copied rasters changed during processing: {prefix}")
    reconcile(plan["expected"], outcomes, plan["copied"], plan["required"],
              cells(files, feature, product))
    if not files:
        raise RuntimeError(f"No global {feature} {product} files")
    if vector_digest(client, bucket, feature) != plan["vectors"]:
        raise RuntimeError("Source vectors changed during run")
    if mask_digest(client, bucket, mask_path()) != plan["mask_digest"]:
        raise RuntimeError("Union mask changed during run")
    write(client, bucket, prefix, "_complete.json", objects=files,
          mask_digest=plan["mask_digest"], outcomes=outcomes, copied=plan["copied"],
          mask=plan["mask"], vectors=plan["vectors"],
          comparison=plan["comparison"], source_date=plan["source_date"])


def merge_plan(feature, product, date, no_upload):
    record = verify(*context(feature, product, date))
    if (record["mask"] != mask_path() or record["mask_digest"] !=
            mask_digest(*context(feature, product, date)[:2], mask_path())):
        raise RuntimeError("Wrong union mask for aggregation")
    if not no_upload and objects(*context(feature, product, date, 40000)):
        raise RuntimeError("Cannot certify merges over existing files")
    return {name.split("__")[0] + f"__{feature}_{product}.tif"
            for name in record["objects"]}


def finish_merge(feature, product, date, expected):
    record = verify(*context(feature, product, date))
    client, bucket, prefix = context(feature, product, date, 40000)
    files = objects(client, bucket, prefix)
    exact(expected, files, "Merged outputs")
    write(client, bucket, prefix, "_complete.json", objects=files,
          mask=record["mask"], mask_digest=record["mask_digest"],
          comparison=record["comparison"], vectors=record["vectors"],
          source_date=record["source_date"])


def validate_model_inputs(period_templates, footprints, tile_ids):
    """Keep sparse zeros only where a verified global inventory permits them."""
    import boto3
    client = boto3.client("s3")
    checked = set()
    runs = set()
    for templates in period_templates.values():
        for feature in FEATURES:
            name = "grip" if feature == "grip_roads" else feature
            uri = templates[name]
            if uri in checked:
                continue
            bucket, key = uri.removeprefix("s3://").split("/", 1)
            prefix, filename = posixpath.split(key)
            if filename != "{tile_id}__" + feature + "_distance.tif":
                raise ValueError(f"Wrong infrastructure template: {uri}")
            record = verify(client, bucket, prefix)
            runs.add((bucket, posixpath.basename(prefix), record["mask"],
                      record["mask_digest"], record["comparison"]))
            tiles = {k.split("__")[0] for k in record["objects"]}
            exact(tiles & set(tile_ids), footprints[uri], name)
            checked.add(uri)
    if len(runs) != 1:
        raise RuntimeError("Global road and canal layers need the same validated mask and run")
    bucket, _, mask, fingerprint, _ = runs.pop()
    if mask != mask_path() or mask_digest(client, bucket, mask) != fingerprint:
        raise RuntimeError("Model union mask differs from the certified infrastructure mask")
