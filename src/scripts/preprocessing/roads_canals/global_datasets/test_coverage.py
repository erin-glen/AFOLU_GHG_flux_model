"""Offline regression cases for global infrastructure coverage."""
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import coverage as c


class FakeStore:
    def __init__(self):
        self.keys = {}

    def get_paginator(self, name):
        return self

    def paginate(self, Bucket, Prefix):
        for key, body in self.keys.items():
            if key.startswith(Prefix):
                yield {"Contents": [{"Key": key, "Size": len(body), "ETag": body.hex()}]}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.keys[Key])}

    def put_object(self, Bucket, Key, Body, IfNoneMatch, **kwargs):
        if Key in self.keys:
            raise RuntimeError("Write conflict")
        self.keys[Key] = Body


class CoverageTest(unittest.TestCase):
    def test_incomplete_and_stale(self):
        # A copy-only population and a filtered result list must both fail.
        for outcomes, files in (({}, ["c"]), ({"a": "written"}, ["a", "c"]),
                                ({"a": "written", "b": "empty"}, ["a", "b", "c"]),
                                ({"a": "written", "b": "empty"}, ["a"]),
                                ({"a": "written", "b": "empty"}, ["c"])):
            with self.subTest(files=files), self.assertRaises(RuntimeError):
                c.reconcile(["a", "b"], outcomes, ["c"], [], files)

    def test_sparse_and_retained_positive(self):
        results = {"a": "written", "b": "presence_all_zero"}
        c.reconcile(["a", "b"], results, ["c"], ["a", "c"], ["a", "c"])
        with self.assertRaises(RuntimeError):
            c.reconcile(["a", "b"], results, ["c"], ["b"], ["a", "c"])
        with self.assertRaises(RuntimeError):
            c.reconcile(["a", "b"], results, ["b"], [], ["a", "b"])

    def test_skip_requires_positive_explanation(self):
        for product in c.EMPTY:
            for reason in c.EMPTY[product]:
                self.assertEqual(c.outcome(dict(status="skip", msgs=reason, s3=[]),
                                           product), reason)
            for status, msg in (("error", "read"), ("skip", "mask_open_error"),
                                ("skip", "upload_failed"), ("skip_existing", "ok"),
                                ("skip", "FeatureError"), ("ok", "ok")):
                with self.assertRaises(RuntimeError):
                    c.outcome(dict(status=status, msgs=msg, s3=[]), product)

    def test_receipt_not_just_count(self):
        store = FakeStore()
        store.keys["date/a.tif"] = b"x"
        store.keys["date2/a.tif"] = b"x"
        args = store, "bucket", "date"
        snapshot = c.objects(*args)
        self.assertEqual(set(snapshot), {"a.tif"})
        with self.assertRaises(RuntimeError):
            c.verify(*args)
        c.write(*args, "_complete.json", objects=snapshot)
        c.verify(*args)
        with self.assertRaises(RuntimeError):
            c.write(*args, "_complete.json", objects=snapshot)
        store.keys["date/a.tif"] = b"y"
        with self.assertRaises(RuntimeError):
            c.verify(*args)
        del store.keys["date/a.tif"]
        store.keys["date/b.tif"] = b"x"
        with self.assertRaises(RuntimeError):
            c.verify(*args)
        store.keys["incorrect/_complete.json"] = store.keys["date/_complete.json"]
        with self.assertRaises(RuntimeError):
            c.verify(store, "bucket", "incorrect")

    def test_failed_plan_does_not_certify(self):
        store = FakeStore()
        args = store, "bucket", "target"
        plan = dict(expected=["a", "b"], required=[], copied=[], mask="mask",
                    comparison="digest", source_date="old")
        with patch.object(c, "context", return_value=args):
            for feature in c.FEATURES:
                with self.assertRaises(RuntimeError):
                    c.finish(plan, [], feature, "presence", "target")
        self.assertFalse(store.keys)

    def test_baseline_and_changed_neighbors(self):
        store = FakeStore()
        store.keys["mask/current.tif"] = b"mask"
        store.keys["old/a.tif"] = b"positive"
        args = store, "bucket"
        fp = c.mask_digest(*args, "mask/")
        report = dict(complete_comparison=True, new_union_prefix="mask/",
                      old_union_prefix="oldmask/", chunk_size_degrees=1,
                      distance_neighbor_chunks=1, retired_tiles=[],
                      old_mask_digest="previous", new_mask_digest=fp)
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder, "input.csv")
            csv.write_text("removed_peat_px\n0\n")
            report["presence_sha256"] = c.digest(csv)
            summary = Path(folder, "plan.json")
            summary.write_text(json.dumps(report))
            def plan():
                return c.delta_plan(csv, summary, "presence", "osm_roads", "old", "next")
            with patch.object(c, "mask_path", return_value="mask/"), \
                    patch.object(c, "vector_digest", return_value="v1"), \
                    patch.object(c, "manifest", return_value=["a"]), \
                    patch.object(c, "cells", return_value={"a": "a.tif"}), \
                    patch.object(c, "context", side_effect=lambda f, p, d: (*args, d)):
                with self.assertRaises(RuntimeError):
                    plan()
                c.write(*args, "old", "_complete.json", objects=c.objects(*args, "old"),
                        mask="oldmask/", mask_digest="previous", vectors="v1")
                self.assertEqual(plan()["required"], ["a"])
                with patch.object(c, "vector_digest", return_value="v2"):
                    with self.assertRaisesRegex(RuntimeError, "Source vectors changed"):
                        plan()
                csv.write_text("removed_peat_px\n1\n")
                with self.assertRaises(ValueError):
                    plan()
                report["distance_sha256"] = "unfiltered-halo-manifest"
                summary.write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    c.delta_plan(csv, summary, "distance", "osm_roads", "old", "next")

    def test_model_accepts_verified_sparse_then_rejects_changed_mask(self):
        store = FakeStore()
        store.keys["mask/current.tif"] = b"original"
        fp = c.mask_digest(store, "bucket", "mask/")
        templates, footprints = {}, {}
        for feature in c.FEATURES:
            prefix = feature + "/distance/40000_pixels/test"
            file = "{tile_id}__" + feature + "_distance.tif"
            uri = f"s3://bucket/{prefix}/{file}"
            templates["grip" if feature == "grip_roads" else feature] = uri
            footprints[uri] = {"A"}
            store.keys[prefix + "/" + file.format(tile_id="A")] = b"data"
            c.write(store, "bucket", prefix, "_complete.json",
                    objects=c.objects(store, "bucket", prefix), mask="mask/",
                    mask_digest=fp, comparison=None)
        fake = SimpleNamespace(client=lambda service: store)
        with patch.dict(sys.modules, {"boto3": fake}), \
                patch.object(c, "mask_path", return_value="mask/"):
            args = {1: templates}, footprints, {"A", "B"}
            c.validate_model_inputs(*args)
            store.keys["mask/current.tif"] = b"updated"
            with self.assertRaises(RuntimeError):
                c.validate_model_inputs(*args)

    def test_full_run_through_merge(self):
        store = FakeStore()
        store.keys["mask/current.tif"] = b"mask"
        def location(feature, product, date, pixels=4000):
            return store, "bucket", f"{product}/{pixels}/{date}"
        def key(tile, bounds):
            return tile + "__" + "_".join(str(int(float(x))) for x in bounds)
        tile = "10N_000E"
        first, second = [0, 1, 1, 2], [1, 1, 2, 2]
        expected = [key(tile, first), key(tile, second)]
        with patch.object(c, "mask_path", return_value="mask/"), \
                patch.object(c, "vector_digest", return_value="v1"), \
                patch.object(c, "cell", side_effect=key), \
                patch.object(c, "full_keys", return_value=expected), \
                patch.object(c, "context", side_effect=location):
            for product, reason in [("presence", "presence_all_zero"),
                                    ("distance", "no linework in halo")]:
                args = ("osm_roads", product, "new")
                plan = c.begin(*args)
                name = f"{expected[0]}__osm_roads_{product}.tif"
                path = location(*args)[2] + "/" + name
                store.keys[path] = b"positive"
                written = dict(tile=tile, bounds=first, status="ok", msgs="ok",
                               s3=["s3://bucket/" + path])
                empty = dict(tile=tile, bounds=second, status="skip", msgs=reason, s3=[])
                with self.assertRaises(RuntimeError):
                    c.finish(plan, [written], *args)
                with self.assertRaises(RuntimeError):
                    c.finish(plan, [written, written], *args)
                c.finish(plan, [written, empty], *args)
                names = c.merge_plan(*args, no_upload=False)
                target = location(*args, 40000)
                with self.assertRaises(RuntimeError):
                    c.finish_merge(*args, names)
                store.keys[target[2] + "/" + next(iter(names))] = b"merged"
                c.finish_merge(*args, names)
                self.assertEqual(c.verify(*target)["vectors"], "v1")

    def test_denied_listing_not_empty(self):
        store = FakeStore()
        with patch.object(store, "paginate", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                c.objects(store, "bucket", "date")


if __name__ == "__main__":
    unittest.main()
