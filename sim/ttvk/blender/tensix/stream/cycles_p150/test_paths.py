"""No host path tracing. Tests use device results and scalar reference values."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pack import build, camera, probe
from specialize import DEFAULT, specialize
from verify import ART, CACHE, analytic, check, digest


class TestPaths(unittest.TestCase):
    def test_analytic_samples(self):
        base = ART if (ART / "smoke.npy").exists() else CACHE
        a = np.load(base / "smoke.npy")
        record = json.loads((base / "smoke.json").read_text())
        analytic(a)
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "probe.npz"
            probe(src)
            with np.load(src) as scene:
                check(record, a, scene["cam"], True)
                with self.assertRaisesRegex(ValueError, "device"):
                    check(record, a, scene["cam"])
                a[0, 0, 0] += 0.1
                with self.assertRaisesRegex(ValueError, "RGBA"):
                    check(record, a, scene["cam"], True)

    def test_kernel_source(self):
        if not DEFAULT.exists():
            self.skipTest("no local Blender headers")
        with tempfile.TemporaryDirectory() as d:
            code = specialize(Path(d))
            info = json.loads((Path(d) / "kernels.json").read_text())
            self.assertEqual(len(info), 28)
            for name in [
                "integrator_megakernel",
                "integrator_intersect_closest",
                "bsdf_diffuse_sample",
                "bsdf_transparent_sample",
            ]:
                self.assertIn(name, info)
            base = ART if (ART / "smoke.json").exists() else CACHE
            self.assertEqual(
                digest(code.encode()),
                json.loads((base / "smoke.json").read_text())["kernel"],
            )

    def test_tree(self):
        for n in (1, 7, 56, 57, 112, 113, 1181):
            p = np.random.default_rng(396).normal(size=(n, 3, 3)).astype("f4")
            tree, pages = build(p, p, np.ones((n, 3)), np.zeros(n))
            self.assertEqual(tree[0, 6], len(pages) * 2 - 1)
            self.assertEqual(pages[:, :, 0, 7].sum(), n)
            self.assertEqual(
                sorted(tree[:, 7][tree[:, 7] > 0]), list(range(1, len(pages) + 1))
            )
            seen = []
            for i, row in enumerate(tree[: tree[0, 6]]):
                box = row.view("f4")
                self.assertGreater(row[6], i)
                if not row[7]:
                    left = i + 1
                    right = tree[left, 6]
                    self.assertEqual(tree[right, 6], row[6])
                    for j in [left, right]:
                        child = tree[j].view("f4")
                        self.assertTrue(
                            np.all(child[:3] >= box[:3])
                            and np.all(child[3:6] <= box[3:6])
                        )
                    continue
                for block in pages[row[7] - 1]:
                    size = block[0, 7]
                    vertices = block[1 : size + 1, :9].view("f4").reshape(-1, 3, 3)
                    self.assertTrue(
                        np.all(vertices >= box[:3]) and np.all(vertices <= box[3:6])
                    )
                    seen.extend(v.tobytes() for v in vertices)
            self.assertEqual(sorted(seen), sorted(v.tobytes() for v in p))

    def test_invalid_data(self):
        for field in [0, 257]:
            with self.assertRaises(ValueError):
                camera(16, 16, field, 1, [1, 1, 8, 8], [1] * 3, [0, 0, 1], [1] * 3)
        with self.assertRaises(ValueError):
            build(
                np.zeros((1, 3, 3)),
                np.zeros((1, 3, 3)),
                np.ones((1, 3)),
                np.array([17]),
            )
        with self.assertRaises(ValueError):
            build(
                np.zeros((1, 3, 3)),
                np.zeros((1, 3, 3)),
                np.full((1, 3), np.nan),
                np.array([0]),
            )


if __name__ == "__main__":
    unittest.main()
