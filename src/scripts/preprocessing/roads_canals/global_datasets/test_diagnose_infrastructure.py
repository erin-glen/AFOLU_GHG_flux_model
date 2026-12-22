"""Controlled reconstruction and production-kernel tests with no project data."""
from importlib import import_module
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from shapely.geometry import LineString

import numpy as np

from . import diagnose_infrastructure as d


class DiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Isolate the production kernel from cluster setup and S3 tile discovery.
        util = "src.scripts.utilities."
        cloud = {
            "dask": SimpleNamespace(bag=None), "dask.bag": SimpleNamespace(),
            "xarray": SimpleNamespace(),
            util + "tile_index": SimpleNamespace(load_tile_ids_from_s3=lambda **kw: []),
            util + "lulucf_constants_and_names": SimpleNamespace(
                climate_domain_dir="", climate_domain_pattern=""),
            util + "local_output_paths": SimpleNamespace(
                chunk_stats_root=lambda: ".", world_boundaries_dir=lambda: "."),
            util + "universal_utilities": SimpleNamespace(RequiredInputRasterError=ValueError),
            util + "log_utilities": SimpleNamespace(),
            util + "drainage_zarr_utilities": SimpleNamespace(),
        }
        mocks = patch.dict(sys.modules, cloud)
        mocks.start()
        cls.addClassCleanup(mocks.stop)
        cls.model = import_module("src.scripts.core_model.0_drainage_emissions_model")

    def test_neighbor_and_empty_mosaic(self):
        pixels = np.zeros((5, 5), np.uint8)
        mask = np.ones((3, 3), np.uint8)
        mask[1, 2] = 0
        def distances():
            return d.distance(pixels, mask, (20, 10), (1, 1))
        self.assertFalse(distances().any())
        pixels[2, 0] = 1
        np.testing.assert_array_equal(distances()[1], [10, 20, 0])
        pixels[2, 1] = 1
        np.testing.assert_array_equal(distances()[1], [1, 10, 0])

    def test_area_accounting(self):
        old = tuple(np.array([v]) for v in (
            [1, 2, 2], [16, 12, 11], [0, 0, 0], [0, 4, 4], [0, 0, 0]))
        new = tuple(np.array([v]) for v in (
            [2, 2, 1], [12, 11, 16], [0, 0, 0], [2, 4, 0], [0, 0, 0]))
        result = d.summarize(old, new, np.array([[0.1, 0.2, 0.3]]), 1)
        self.assertAlmostEqual(result["drained_ha"]["delta"], -0.2)
        self.assertAlmostEqual(result["trigger_only_ha"], 0.2)
        self.assertAlmostEqual(result["annual_Mg_CO2e"]["combined"]["delta"], -1.0)
        control = d.summarize(old, old, np.array([[0.1, 0.2, 0.3]]), 1)
        self.assertEqual(control["drained_ha"]["delta"], 0)
        self.assertEqual(control["annual_Mg_CO2e"]["combined"]["delta"], 0)

    def test_projected_lines_to_paired_model(self):
        m = self.model
        shape = (4, 4)
        bounds = (0, 0, 4*d.RES, 4*d.RES)
        transform = d.from_origin(0, bounds[3], d.RES, d.RES)
        union = np.ones(shape, np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            def save(name, value):
                grid = np.broadcast_to(np.asarray(value), shape)
                path = str(Path(folder, name + ".tif"))
                with d.rasterio.open(path, "w", driver="GTiff", width=4, height=4,
                                     dtype=grid.dtype, count=1, crs=4326,
                                     transform=transform) as ds:
                    ds.write(grid, 1)
                return path

            line = LineString([(0.000125, 0.00001), (0.000125, 0.00099)])
            path = str(Path(folder, "lines.gpkg"))
            d.gpd.GeoDataFrame(geometry=[line], crs=4326).to_crs(3395).to_file(path)
            pixels = d.presence(path, bounds, union)
            self.assertEqual(pixels.sum(), 4)
            source = {"confirmed_empty": "synthetic zero"}
            inputs = {k: source for k in (*d.BYTE, *d.SHORT, *d.FLOAT)}
            inputs["burned_area_final_2001"] = source
            inputs.update(peat=save("peat", union), land_cover=save("land", np.uint8(1)),
                          climate_domain=save("climate", np.int16(2)))
            zero = np.zeros(shape, np.float32)
            undrained = np.full(shape, 16100000, np.uint32)
            packed = m.zc.pack_combined_state(undrained, np.zeros_like(undrained))
            archive = {"combined_state": save("state", packed),
                       d.DRAIN: save("drain", zero), d.FIRE: save("fire", zero)}
            period = dict(start=2001, end=2001, inputs=inputs, archive=archive)
            spec = dict(block="fixture", area_m2=save("area", np.float32(625)))
            control = {name: zero for name in d.INFRA}
            same = d.compare(spec, period, bounds, control, union)
            self.assertEqual(same["drained_ha"]["delta"], 0)
            road = d.distance(pixels, union, (27.8, 27.8), (0, 0))
            rebuilt = {**control, "grip": road}
            result = d.compare(spec, period, bounds, rebuilt, union)
            self.assertEqual(result["class_transitions_ha"], {"16_to_12": 1.0})
            self.assertAlmostEqual(result["annual_Mg_CO2e"]["drainage"]["delta"],
                                   1.78300426, places=5)
            archive[d.DRAIN] = save("wrong", np.float32(1))
            with self.assertRaisesRegex(ValueError, "Baseline"):
                d.compare(spec, period, bounds, rebuilt, union)

    def test_default_factors_and_inclusive_threshold(self):
        m = self.model
        shape = (1, 5)
        data = {name: np.zeros(shape, dtype=dtype)
                for keys, dtype in ((d.BYTE, np.uint8), (d.SHORT, np.int16), (d.FLOAT, np.float32))
                for name in keys}
        data["peat"][:] = 1
        data["land_cover"][:] = m.forest_code
        data["climate_domain"][:] = m.boreal_code
        data["burned_area_combined_2001_2005"] = np.array([[1, 0, 0, 0, 0]], np.uint8)
        data["grip"][0, 4] = 1
        before = d.run_model(m, data, 5)
        restored = {k: v.copy() for k, v in data.items()}
        restored["grip"][0, :2] = [500, 501]
        restored["osm_roads"][0, 2] = 1
        restored["osm_canals"][0, 3:] = [500, 500]
        after = d.run_model(m, restored, 5)
        np.testing.assert_array_equal(after[1] // m.ROOT_DIVISOR, [[12, 16, 12, 11, 11]])
        result = d.summarize(before, after, np.ones(shape), m.ROOT_DIVISOR)
        self.assertEqual(result["newly_drained_ha"], 3)
        self.assertEqual(result["trigger_only_ha"], 1)
        annual = result["annual_Mg_CO2e"]
        self.assertAlmostEqual(annual["drainage"]["delta"], 3 * 1.78300426, places=5)
        self.assertAlmostEqual(annual["fire"]["delta"], 84.798, places=4)


if __name__ == "__main__":
    unittest.main()
