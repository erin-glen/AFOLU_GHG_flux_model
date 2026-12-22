# Compare global infrastructure inputs on one model block

Run the following module in the model environment. The output directory
must be new. No upload or production run is needed.

```bash
python -m src.scripts.preprocessing.roads_canals.global_datasets.diagnose_infrastructure inputs.json results
```

Prepare a private JSON object for each one-degree block. Use immutable
snapshot paths or local copies. Keep source versions and any evidence for
missing files with the configuration. The input paths are read directly.
A snapshot label records provenance but does not verify the underlying bytes.

| Field | Required contents |
| --- | --- |
| `block`, `source_snapshot` | Block label and source version identifiers |
| `west`, `south` | Integer southwest coordinates in degrees |
| `tiles` | Object keyed by the 10° tile IDs covering this block and its eight neighbors |
| `area_m2` | Original pixel area raster in square metres |
| `known_positive` | List of any prior positive layers expected to persist on the new mask |
| `periods` | List of period records with inclusive integer `start` and `end`, `inputs`, `archive` and optional `thresholds` |

Every tile supplies a binary `union` raster plus the original EPSG:3395
line files `grip`, `osm_roads` and `osm_canals`. Use `grip` for GRIP
throughout. A projected shapefile needs all its sidecars. Raster inputs
must be single-band, aligned at 0.00025° in EPSG:4326, with zero as the
model's missing-value convention. Provide the unmodified model inputs
for each period, including its original global distances. Document verified
sparse zeros with an object such as `{"confirmed_empty":"inventory reference"}`
only where a source was legitimately absent or the original model demonstrably
read zeros. Do not substitute zeros for an access error or an unknown version.

Required keys in each period's `inputs` are `peat`, `land_cover`,
`planted_forest_type`, `extraction`, `mangrove_extent`, `tidal_marsh`,
`climate_domain` (source codes), `descals_type`, `dadap`, `engert`, `grip`,
`osm_roads`, `osm_canals` and `burned_area_final_YYYY` for every year.
Use binary peat or provide `thresholds` keyed by remapped climate code as
strings in the source probability units. The `archive` object requires
`combined_state`, `drained_total_Mg_CO2e_ha_yr` and
`burned_total_Mg_CO2e_ha_yr` rasters from the original run.

The diagnostic rasterizes with all touched pixels, masks the lines,
includes a 1,000 m halo, assigns 1 m on features, then applies the
production kernel twice at 500 m with default emission factors and burned
year counts. It reproduces the one-degree grid directly and omits the
production file warp. Compare against a known intact reference block
before using the results. The diagnostic excludes cells touching the
antimeridian or poles. It requires exact packed states and annual rates
within 1e-6 absolute and relative tolerance. A failed comparison may leave
diagnostic rasters, but produces no comparison report.

`comparison.json` reports reconstructed minus original annual Mg CO2e
and class transitions in hectares. Roots 11 and 12 indicate canal and
road triggers, 13 cropland or settlement, 14 plantation, 15 extraction and
16 undrained. Check newly drained hectares separately from trigger changes
on already drained soil. Use a duration-weighted mean across periods.

Run the offline coverage tests and numerical fixtures with the following commands.

```bash
python -m unittest src.scripts.preprocessing.roads_canals.global_datasets.test_coverage
python -m unittest src.scripts.preprocessing.roads_canals.global_datasets.test_diagnose_infrastructure
```
