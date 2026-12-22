"""Controlled reconstruction and production-kernel tests with no project data."""
from importlib import import_module
import unittest

import numpy as np

from . import diagnose_infrastructure as d


class DiagnosticTest(unittest.TestCase):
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

    def test_default_factors_and_inclusive_threshold(self):
        m = import_module("src.scripts.core_model.0_drainage_emissions_model")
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
