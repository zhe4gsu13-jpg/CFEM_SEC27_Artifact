#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import io
import math
import tempfile
import warnings
import zipfile
import unittest
from unittest import mock
from fractions import Fraction
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import exact_release_runtime as runtime
from export_signed_release import TEST_SEED

ROOT = Path(__file__).resolve().parent
REL = ROOT / "signed_releases" / "corridor_p2_eps0.8_CFEM-ExactRelease_n6.npz"
SIG = REL.with_suffix(REL.suffix + ".sig")
PUB = ROOT / "signed_releases" / "trusted_test_public_key.raw"
FP = (ROOT / "signed_releases" / "trusted_test_public_key.sha256").read_text().strip()


class ExactReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release = runtime.load_release(REL, SIG, PUB, FP)

    def test_signature_and_exact_audits(self):
        self.assertEqual(self.release.mesh_report["status"], "exact mesh valid")
        self.assertEqual(self.release.privacy_report["status"], "all cones valid in exact rational arithmetic")

    def test_p1_release_uses_same_authenticated_exact_path(self):
        p1 = ROOT / "signed_releases" / "grid_p1_eps0.8_CFEM-ExactRelease_n6_m8.npz"
        r = runtime.load_release(p1, p1.with_suffix(p1.suffix + ".sig"), PUB, FP)
        self.assertEqual(r.metric_p, 1)
        self.assertEqual(r.epsilon, Fraction(4, 5))
        self.assertEqual(r.mesh_report["status"], "exact mesh valid")
        self.assertEqual(r.privacy_report["status"], "all cones valid in exact rational arithmetic")
        self.assertEqual(sum(r.probabilities(2.5, 4.0), Fraction(0)), 1)

    def test_nonconvex_city_k64_release_uses_same_exact_path(self):
        city = ROOT / "signed_releases" / "city_manhattan_adaptive2_K64_CFEM-ExactRelease.npz"
        r = runtime.load_release(city, city.with_suffix(city.suffix + ".sig"), PUB, FP)
        self.assertEqual(r.metric_p, 1)
        self.assertEqual(r.epsilon, Fraction(4, 5))
        self.assertEqual(len(r.output_ids), 64)
        self.assertEqual(r.mesh_report["triangles"], 159)
        self.assertEqual(r.mesh_report["status"], "exact mesh valid")
        self.assertEqual(r.privacy_report["status"], "all cones valid in exact rational arithmetic")
        # An authenticated mesh vertex is necessarily inside the exact domain.
        x, y = map(float, r.vertices[0])
        self.assertEqual(sum(r.probabilities(x, y), Fraction(0)), 1)

    def test_tampered_bytes_rejected_before_parse(self):
        b = bytearray(REL.read_bytes())
        b[len(b) // 2] ^= 1
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tampered.npz"
            p.write_bytes(b)
            with self.assertRaisesRegex(runtime.ReleaseError, "signature"):
                runtime.load_release(p, SIG, PUB, FP)


    def test_verified_byte_buffer_is_parser_input(self):
        real_load = np.load
        seen = []

        def guarded_load(file, *args, **kwargs):
            seen.append(file)
            return real_load(file, *args, **kwargs)

        with mock.patch.object(runtime.np, "load", side_effect=guarded_load):
            runtime.load_release(REL, SIG, PUB, FP)
        self.assertEqual(len(seen), 1)
        self.assertIsInstance(seen[0], io.BytesIO)

    def test_resigned_duplicate_archive_member_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "duplicate-member.npz"
            with zipfile.ZipFile(REL, "r") as source, zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as target:
                members = source.infolist()
                for info in members:
                    target.writestr(info.filename, source.read(info.filename))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    target.writestr("schema_version.npy", source.read("schema_version.npy"))
            priv = Ed25519PrivateKey.from_private_bytes(TEST_SEED)
            sig = Path(td) / "duplicate-member.sig"
            sig.write_bytes(priv.sign(p.read_bytes()))
            with self.assertRaisesRegex(runtime.ReleaseError, "duplicate archive members"):
                runtime.load_release(p, sig, PUB, FP)

    def test_wrong_trust_anchor_rejected(self):
        wrong = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "wrong.raw"
            p.write_bytes(wrong)
            with self.assertRaisesRegex(runtime.ReleaseError, "fingerprint"):
                runtime.load_release(REL, SIG, p, FP)

    def test_all_vertices_and_edge_midpoints_normalize_exactly(self):
        points = [tuple(map(float, p)) for p in self.release.vertices_float]
        edges = set()
        for tri in self.release.triangles:
            for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                edges.add(tuple(sorted((int(i), int(j)))))
        points.extend(
            (
                float((self.release.vertices[i][0] + self.release.vertices[j][0]) / 2),
                float((self.release.vertices[i][1] + self.release.vertices[j][1]) / 2),
            )
            for i, j in edges
        )
        for x, y in points:
            p = self.release.probabilities(x, y)
            self.assertEqual(sum(p, Fraction(0)), 1)
            self.assertTrue(all(v >= 0 for v in p))

    def test_lowest_simplex_tie_break(self):
        # (0.5,0.5) lies on the diagonal shared by the first two triangles.
        point = (0.5, 0.5)
        containing = []
        fp = (Fraction.from_float(point[0]), Fraction.from_float(point[1]))
        for ti, tri in enumerate(self.release.triangles):
            if all(w >= 0 for w in self.release._barycentric(fp, tri)):
                containing.append(ti)
        ti, _ = self.release.locate(*point)
        self.assertGreaterEqual(len(containing), 2)
        self.assertEqual(ti, min(containing))

    def test_outside_domain_rejected(self):
        with self.assertRaisesRegex(runtime.ReleaseError, "outside"):
            self.release.probabilities(-1.0, 3.0)

    def test_exact_sampler_intervals(self):
        x, y = 2.25, 3.75
        nums, total = self.release.exact_sampling_counts(x, y)
        start = 0
        for col, n in enumerate(nums):
            if n:
                result = self.release.sample(x, y, randbelow=lambda _total, r=start: r)
                expected = self.release.output_ids[int(self.release.column_to_sampler[col])]
                self.assertEqual(result, expected)
            start += n
        self.assertEqual(start, total)

    def test_float_reference_differential(self):
        rng = np.random.default_rng(20270805)
        for x, y in rng.uniform(0.0, 6.0, size=(1000, 2)):
            exact = np.asarray([float(p) for p in self.release.probabilities(float(x), float(y))])
            fast = self.release.probabilities_float(float(x), float(y))
            self.assertLessEqual(float(np.max(np.abs(exact - fast))), 3e-16)

    def _resign_payload(self, mutator):
        with np.load(REL, allow_pickle=False) as d:
            payload = {k: np.asarray(d[k]).copy() for k in d.files}
        mutator(payload)
        td = tempfile.TemporaryDirectory()
        p = Path(td.name) / "mutated.npz"
        tmp = p.with_name(p.name + ".tmp.npz")
        np.savez_compressed(tmp, **payload)
        tmp.replace(p)
        priv = Ed25519PrivateKey.from_private_bytes(TEST_SEED)
        s = Path(td.name) / "mutated.sig"
        s.write_bytes(priv.sign(p.read_bytes()))
        return td, p, s

    def test_header_resource_cap_rejects_before_numpy_load(self):
        # Resource policy is enforced from signed NPY headers before NumPy is
        # allowed to allocate or interpret any array payload.
        with mock.patch.object(runtime, "MAX_NPY_ELEMENTS", 1), \
             mock.patch.object(runtime.np, "load") as guarded_load:
            with self.assertRaisesRegex(runtime.ReleaseError, "array element policy"):
                runtime.load_release(REL, SIG, PUB, FP)
            guarded_load.assert_not_called()

    def test_direct_sampler_counts_equal_fraction_lcm_reference(self):
        rng = np.random.default_rng(270927)
        for x, y in rng.uniform(0.0, 6.0, size=(32, 2)):
            probs = self.release.probabilities(float(x), float(y))
            old_total = 1
            for prob in probs:
                old_total = old_total * prob.denominator // math.gcd(old_total, prob.denominator)
            old_counts = [prob.numerator * (old_total // prob.denominator) for prob in probs]
            new_counts, new_total = self.release.exact_sampling_counts(float(x), float(y))
            self.assertEqual(
                [Fraction(n, new_total) for n in new_counts],
                [Fraction(n, old_total) for n in old_counts],
            )

    def test_resigned_privacy_invalid_release_rejected(self):
        def mutate(payload):
            counts = payload["probability_counts"]
            # Preserve row normalization but force output 1 to zero at one vertex.
            amount = int(counts[0, 1])
            counts[0, 0] += amount
            counts[0, 1] = 0
        td, p, s = self._resign_payload(mutate)
        try:
            with self.assertRaises(runtime.ReleaseError):
                runtime.load_release(p, s, PUB, FP)
        finally:
            td.cleanup()

    def test_resigned_malformed_mesh_rejected(self):
        def mutate(payload):
            payload["triangles"][0] = payload["triangles"][1]
        td, p, s = self._resign_payload(mutate)
        try:
            with self.assertRaises(runtime.ReleaseError):
                runtime.load_release(p, s, PUB, FP)
        finally:
            td.cleanup()

    def test_resigned_unused_vertex_rejected(self):
        def mutate(payload):
            payload["vertices"] = np.vstack((payload["vertices"], np.array([[17.0, 19.0]])))
            payload["probability_counts"] = np.vstack(
                (payload["probability_counts"], payload["probability_counts"][0])
            )
        td, p, s = self._resign_payload(mutate)
        try:
            with self.assertRaisesRegex(runtime.ReleaseError, "unused"):
                runtime.load_release(p, s, PUB, FP)
        finally:
            td.cleanup()

    def test_resigned_duplicate_vertex_rejected(self):
        def mutate(payload):
            payload["vertices"] = np.vstack((payload["vertices"], payload["vertices"][0]))
            payload["probability_counts"] = np.vstack(
                (payload["probability_counts"], payload["probability_counts"][0])
            )
        td, p, s = self._resign_payload(mutate)
        try:
            with self.assertRaisesRegex(runtime.ReleaseError, "duplicate"):
                runtime.load_release(p, s, PUB, FP)
        finally:
            td.cleanup()


if __name__ == "__main__":
    unittest.main(verbosity=2)
