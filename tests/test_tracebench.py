"""小规模数值和协议回归测试。不读取本机已训练权重或课程数据包。"""

import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from tracebench.adaptive_attack import _FidelityReference
from tracebench.detector import Detector
from tracebench.evaluate import conditions, transform
from tracebench.features import extract_robust_features
from tracebench.metrics import paired_interval, summarize
from tracebench.protocol import CONTRASTS, SPLITS, field_cases
from tracebench.radial_field_ablation import RadialFieldAblation
from tracebench.replay import replay, rows
from tracebench.synthetic import make_split
from tracebench.train import view_weights


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.labels = make_split(1, 1, 42)

    def test_deterministic_split(self):
        images, labels = make_split(1, 1, 42)
        self.assertEqual(images.shape, (2, 256, 256, 3))
        self.assertEqual(images.dtype, np.uint8)
        np.testing.assert_array_equal(labels, [0, 1])
        np.testing.assert_array_equal(images, self.images)
        self.assertFalse(np.array_equal(images, make_split(1, 1, 43)[0]))

    def test_identity_and_feature_shape(self):
        image = self.images[0]
        ref = _FidelityReference(image)
        ssim, psnr = ref.measure(image)
        self.assertAlmostEqual(ssim, 1.0)
        self.assertEqual(psnr, 99.0)
        x = extract_robust_features(image)
        self.assertEqual(x.shape, (780,))
        self.assertTrue(np.all(np.isfinite(x)))

    def test_transforms_and_fidelity(self):
        with threadpool_limits(limits=1):
            for image in self.images:
                original = image.copy()
                for rho in (0.0, 1.0):
                    view = RadialFieldAblation(rho=rho)
                    output, info = view.apply_with_info(image)
                    self.assertEqual(output.shape, image.shape)
                    self.assertEqual(output.dtype, np.uint8)
                    np.testing.assert_array_equal(output, view.apply(image))
                    ssim, psnr = _FidelityReference(image).measure(output)
                    self.assertAlmostEqual(ssim, info["ssim"])
                    self.assertAlmostEqual(psnr, info["psnr"])
                    self.assertGreaterEqual(ssim, 0.93)
                    self.assertGreaterEqual(psnr, 30.0)
                np.testing.assert_array_equal(original, image)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            RadialFieldAblation(rho=1.1)
        with self.assertRaises(TypeError):
            RadialFieldAblation().apply(self.images[0].astype(float))

    def test_all_defense_conditions(self):
        with threadpool_limits(limits=1):
            image = self.images[1]
            ref = _FidelityReference(image)
            for view in conditions("audit", True, 42).values():
                features, (_, _, legal) = transform(view, image, ref)
                self.assertTrue(legal)
                self.assertEqual(features.shape, (780,))


class ProtocolTests(unittest.TestCase):
    def test_design(self):
        for name in ("confirmation", "audit"):
            self.assertEqual(len(conditions(name, True, 42)), 27)
        for study, count in (("field", 9), ("factorial", 31), ("detail", 4)):
            self.assertEqual(len(field_cases(study, True)), count)
            self.assertEqual(tuple(field_cases(study)), CONTRASTS[study])
        self.assertEqual(len({s.seed for s in SPLITS.values()}), len(SPLITS))

    def test_weights(self):
        weights = view_weights()
        for key, n in (("D5", 37), ("D6", 55)):
            self.assertEqual(weights[key].shape, (n,))
            self.assertTrue((weights[key] > 0).all())
            self.assertAlmostEqual(weights[key].sum(), n)
        w = weights["D6"] / 55
        np.testing.assert_allclose(
            [w[0], w[1:7].sum(), w[7:37].sum(), w[37:].sum()], [0.15, 0.15, 0.20, 0.50]
        )

    def test_threshold_quality_and_denominator(self):
        labels = np.array([0, 1, 1, 1, 1])
        p = np.array([[0.5, 0.49, 0.49, 0.49, 0.50]])
        legal = np.array([[True, True, True, False, True]])
        ssim = np.array([[1.0, 0.925, 0.94, 0.99, 0.98]])
        psnr = np.full(p.shape, 31.0)
        for defense, expected in ((True, 0.50), (False, 0.25)):
            stats, _ = summarize(labels, p, legal, ssim, psnr, defense)
            self.assertEqual(stats["asr"], expected)
            self.assertEqual(stats["fpr"], 1.0)
            self.assertEqual(stats["tpr"], 0.25)

    def test_paired_originals(self):
        result = paired_interval("field", [0, 1, 2], [1, 2, 3], 5)
        np.testing.assert_allclose(result["interval"], [0.2, 0.2])
        with self.assertRaises(ValueError):
            paired_interval("field", [0], [1, 2], 5)

    def test_reference_results(self):
        intervals = replay()
        np.testing.assert_allclose(
            intervals["field"]["interval"], [0.04791667, 0.07864583], atol=1e-6
        )
        self.assertLess(intervals["detail"]["interval"][0], 0)
        self.assertGreater(intervals["detail"]["interval"][1], 0)
        audit = {
            r["model"]: float(r["asr"])
            for r in rows("defense.csv")
            if r["study"] == "audit" and r["condition"] == "V6"
        }
        self.assertEqual(audit, {"D5": 108 / 128, "D6": 1 / 128})

    def test_model_roundtrip(self):
        x = np.random.default_rng(42).normal(size=(16, 780))
        y = np.tile([0, 1], 8)
        with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
            for name in ("D5", "D6"):
                model = Detector(name).fit(x, y, np.ones(len(y)))
                model.save(tmp)
                restored = Detector.load(tmp, name)
                p = restored.predict_features(x)
                self.assertTrue(((0 <= p) & (p <= 1)).all())
                np.testing.assert_allclose(p, model.predict_features(x), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
