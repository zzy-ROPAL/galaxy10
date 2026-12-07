"""Unit tests for the evaluation utilities and the H1 local-attention ablation.
Run: python -m unittest discover -s tests -v   (torch/timm tests are skipped if not installed)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galaxy_eval import balanced_class_weights, compute_metrics  # noqa: E402


class EvalTests(unittest.TestCase):
    def test_perfect_predictions(self):
        y = np.repeat(np.arange(10), 5)
        m = compute_metrics(y, np.eye(10)[y])
        self.assertAlmostEqual(m["macro_f1"], 1.0)
        self.assertAlmostEqual(m["macro_roc_auc_ovr"], 1.0)
        self.assertEqual(np.trace(np.array(m["confusion_matrix"])), len(y))

    def test_recall_of_one_class(self):
        y = np.array([0, 0, 0, 0, 1, 1] + list(range(2, 10)))
        pred = y.copy()
        pred[:2] = 1  # half of Disturbed predicted as Merging
        m = compute_metrics(y, np.eye(10)[pred])
        self.assertAlmostEqual(m["per_class"][0]["recall"], 0.5)
        self.assertAlmostEqual(m["per_class"][1]["recall"], 1.0)

    def test_balanced_weights(self):
        y = np.array([0] * 30 + [1] * 10 + list(range(2, 10)) * 10)
        w = balanced_class_weights(y)
        self.assertAlmostEqual(float((w[y]).sum()), len(y))  # weights preserve total mass
        self.assertGreater(w[1], w[0])


try:
    import torch
    import timm  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch/timm not installed")
class LocalAttentionTests(unittest.TestCase):
    def setUp(self):
        from galaxy_deep import build_model
        torch.manual_seed(0)
        self.build = build_model

    def _changed_after_first_block(self, key):
        m, _, _, _ = self.build(key, pretrained=False)
        m.eval()
        x = torch.randn(1, 3, 224, 224)
        x2 = x.clone()
        x2[:, :, 208:, 208:] += 5  # perturb only the bottom-right patch (row 13, col 13)
        def first_block(inp):
            return m.blocks[0](m._pos_embed(m.patch_embed(inp)))
        with torch.no_grad():
            d = (first_block(x) - first_block(x2)).abs().sum(-1)[0]
        return d, m.galaxy_prefix

    def test_local_mask_limits_receptive_field(self):
        d, p = self._changed_after_first_block("vit_s16_local3")
        self.assertEqual(int((d[p:] > 1e-4).sum()), 4)   # the corner patch and its 3 in-grid neighbours
        self.assertFalse(bool(d[0] > 1e-4))              # CLS token isolated

    def test_global_control_sees_everything(self):
        d, p = self._changed_after_first_block("vit_s16_avg")
        self.assertEqual(int((d[p:] > 1e-4).sum()), 196)
        self.assertFalse(bool(d[0] > 1e-4))

    def test_recorded_attention_matches_fused(self):
        m, _, _, _ = self.build("vit_s16_local3", pretrained=False)
        m.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            a = m(x)
            for b in m.blocks:
                b.attn.record_attention = True
            b_ = m(x)
        self.assertLess(float((a - b_).abs().max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
