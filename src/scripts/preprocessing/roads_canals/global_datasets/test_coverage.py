"""Offline regression cases for global infrastructure coverage."""
import io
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
        with self.assertRaises(KeyError):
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

    def test_denied_listing_not_empty(self):
        store = FakeStore()
        with patch.object(store, "paginate", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                c.objects(store, "bucket", "date")


if __name__ == "__main__":
    unittest.main()
