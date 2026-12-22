import argparse
import posixpath
import re

import dask

from src.scripts.preprocessing.roads_canals.global_datasets import coverage, roads_io
from src.scripts.utilities import universal_utilities as uu
from src.scripts.utilities import log_utilities as lu
from src.scripts.utilities.constants_and_names import (
    today_date,
    full_bucket_prefix,
)

DEFAULT_FEATURE_TYPES = ["osm_roads", "osm_canals", "grip_roads"]
DEFAULT_PRODUCTS = ("presence", "distance")


def _parse_pixel_resolution(pixel_resolution: str) -> int:
    """Return integer pixel dimension from values like ``"4000_pixels"``."""

    match = re.fullmatch(r"(\d+)_pixels", pixel_resolution)
    if not match:
        raise ValueError(
            "pixel_resolution must look like '<int>_pixels' (got %r)" % pixel_resolution
        )
    return int(match.group(1))


def get_input_datasets(
    feature_types=DEFAULT_FEATURE_TYPES,
    products: tuple = DEFAULT_PRODUCTS,
    pixel_resolution: str = "4000_pixels",
    date: str = today_date,
) -> list:
    """Return list of S3 folders for road and canal outputs."""
    chunk_px = _parse_pixel_resolution(pixel_resolution)
    paths = []
    for ft in feature_types:
        for product in products:
            prefix = roads_io.product_prefix(ft, product, chunk_px, date)
            paths.append(posixpath.join(full_bucket_prefix, prefix))
    return paths


def robust_merge_small_tiles(s3_name_dict, is_final, no_upload, no_log, logger):
    """Wrapper for :func:`merge_small_tiles_gdal` with error handling."""
    folder, output_names = next(iter(s3_name_dict.items()))
    out_file = output_names[0]
    result = uu.merge_small_tiles_gdal(
        s3_name_dict, is_final, no_upload, no_log, strict_counts=True
    )
    if (not isinstance(result, tuple) or len(result) != 2 or not result[1]
            or not result[0].startswith("Success merging ")):
        raise RuntimeError(f"Failed to merge {out_file}: {result}")
    logger.info("Merged %s", out_file)
    return folder, out_file


def main(
    cluster_name,
    feature_types=DEFAULT_FEATURE_TYPES,
    products: tuple = DEFAULT_PRODUCTS,
    run_local: bool = False,
    no_upload: bool = False,
    no_log: bool = False,
    pixel_resolution: str = "4000_pixels",
    date: str = today_date,
):
    logger = lu.setup_logging_main()

    is_final = False

    plans = {}
    if pixel_resolution != "4000_pixels" and not no_upload:
        raise ValueError("Only one-degree input rasters can be certified for upload")
    if pixel_resolution == "4000_pixels":
        for feature in feature_types:
            for product in products:
                folder, = get_input_datasets([feature], (product,), pixel_resolution, date)
                expected = coverage.merge_plan(feature, product, date, no_upload)
                plans[folder] = (feature, product, expected)

    cluster, client, run_local = uu.connect_to_cluster(
        cluster_name, run_local=run_local
    )

    stage = (
        f"roads_canals_preprocessing__outputs_aggregated_to_10x10deg_{pixel_resolution}_{date}"
    )

    start_time = uu.timestr()
    lu.print_and_log(f"Stage {stage} started at: {start_time}", is_final, logger)

    input_datasets = get_input_datasets(feature_types, products, pixel_resolution, date)

    if plans:
        list_of_s3_name_dicts_total = [
            {folder: [name]} for folder, (_, _, names) in plans.items()
            for name in sorted(names)
        ]
    else:
        list_of_s3_name_dicts_total = uu.create_list_for_aggregation(input_datasets, logger)

    delayed_results = [
        dask.delayed(robust_merge_small_tiles)(
            s3_name_dict, is_final, no_upload, no_log, logger
        )
        for s3_name_dict in list_of_s3_name_dicts_total
    ]

    results = dask.compute(*delayed_results)
    lu.print_and_log(results, is_final, logger)
    for folder, (feature, product, expected) in plans.items():
        actual = [name for path, name in results if path == folder]
        coverage.exact(expected, actual, "Merge tasks")
        if len(actual) != len(expected):
            raise RuntimeError(f"Duplicate merge tasks for {folder}")
        if not no_upload:
            coverage.finish_merge(feature, product, date, expected)

    output_folders = [path.replace(pixel_resolution, "40000_pixels") for path in input_datasets]

    for folder in output_folders:
        geotiff_files, file_count = uu.list_raster_full_paths_in_s3_folder_and_count(folder)
        lu.print_and_log(
            f"Aggregated 10x10 deg outputs in {folder}: {file_count}", is_final, logger
        )

    end_time = uu.timestr()
    lu.print_and_log(f"Stage {stage} ended at: {end_time}", is_final, logger)
    uu.stage_duration(start_time, end_time, stage)

    if not run_local:
        lu.compile_worker_logs(no_log, cluster, stage, start_time, logger)

    if not run_local:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate road and canal outputs to 10x10 degree geotifs."
    )
    parser.add_argument("-cn", "--cluster_name", required=True, help="Cluster name")

    parser.add_argument(
        "-d",
        "--date",
        default=today_date,
        help="Date (YYYYMMDD) of road and canal outputs",
    )

    parser.add_argument(
        "--feature_types",
        nargs="+",
        default=DEFAULT_FEATURE_TYPES,
        help="Feature types to process (e.g., osm_roads osm_canals grip_roads)",
    )

    parser.add_argument(
        "--products",
        nargs="+",
        default=list(DEFAULT_PRODUCTS),
        help="Products to aggregate (e.g., presence distance)",
    )

    parser.add_argument("--run_local", action="store_true", help="Run locally without Dask/Coiled")
    parser.add_argument("--no_log", action="store_true", help="Do not create the combined log")
    parser.add_argument("--no_upload", action="store_true", help="Do not save and upload outputs to S3")
    parser.add_argument(
        "--pixel_resolution",
        default="4000_pixels",
        help="Input raster resolution to process",
    )

    args = parser.parse_args()

    main(
        args.cluster_name,
        args.feature_types,
        tuple(args.products),
        args.run_local,
        args.no_upload,
        args.no_log,
        args.pixel_resolution,
        args.date,
    )

"""
python -m src.scripts.preprocessing.roads_canals.global_datasets.03_aggregate_roads_canals -cn aggregate --products presence distance --pixel_resolution 4000_pixels --date 20251114
"""