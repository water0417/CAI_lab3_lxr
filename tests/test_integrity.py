"""Meaningful data, mathematical, model and report-integrity checks."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from lab3.common import ROOT
from lab3.data import BatchTransform, mixed_batch, subset_indices
from lab3.metrics import classification, paired_comparison
from lab3.models import build_model
from lab3.report import inject
from lab3.train import loss_function

torch.set_num_threads(4)


class IntegrityTests(unittest.TestCase):
    def test_perfect_metrics_and_axis_convention(self):
        labels = np.arange(10).repeat(2)
        logits = np.eye(10)[labels] * 50
        metrics = classification(logits, labels)
        self.assertEqual(metrics["accuracy"], 1.)
        self.assertEqual(metrics["macro_f1"], 1.)
        self.assertLess(metrics["ece"], 1e-10)
        wrong = logits.copy()
        wrong[0] = np.eye(10)[1] * 50
        cm = np.array(classification(wrong, labels)["confusion_matrix"])
        self.assertEqual(cm[0, 1], 1)
        self.assertEqual(cm[1, 0], 0)
        comparison = paired_comparison(logits, logits, labels, bootstrap=50)
        self.assertEqual(comparison["accuracy_difference_b_minus_a"], 0.)
        self.assertEqual(comparison["mcnemar_exact_p"], 1.)

    def test_soft_target_loss_and_gradients(self):
        torch.manual_seed(2)
        logits = torch.randn(8, 10, requires_grad=True)
        labels = torch.arange(8)
        targets = F.one_hot(labels, 10).float()
        self.assertTrue(torch.allclose(loss_function(logits, targets, {"loss": "ce"}), F.cross_entropy(logits, labels)))
        soft = .3 * targets + .7 * targets.flip(0)
        for loss in ["ce", "smooth", "focal"]:
            value = loss_function(logits, soft, {"loss": loss})
            self.assertTrue(torch.isfinite(value))
            self.assertGreaterEqual(float(value.detach()), 0.)
            grad = torch.autograd.grad(value, logits, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(grad).all())

    def test_cutmix_and_mixup_target_conservation(self):
        x = torch.rand(16, 3, 32, 32)
        labels = torch.arange(16) % 10
        for aug in ["basic", "basic_mixup", "basic_cutmix"]:
            augmented, targets = mixed_batch(x.clone(), labels, {"augmentation": aug})
            self.assertEqual(augmented.shape, x.shape)
            self.assertTrue(torch.allclose(targets.sum(1), torch.ones(16)))
            self.assertTrue(torch.allclose(targets.sum(0), F.one_hot(labels, 10).float().sum(0)))
            self.assertTrue((augmented >= 0).all() and (augmented <= 1).all())

    def test_cutmix_labels_match_actual_pixel_area(self):
        np.random.seed(18)
        torch.manual_seed(18)
        labels=torch.arange(10)
        images=torch.arange(10).float().view(10,1,1,1).expand(10,3,32,32).clone()
        mixed,targets=mixed_batch(images,labels,{"augmentation":"basic_cutmix","mix_alpha":1.})
        for i in range(10):
            empirical=torch.stack([(mixed[i,0]==j).float().mean() for j in range(10)])
            self.assertTrue(torch.allclose(empirical,targets[i],atol=1e-7))

    def test_erasing_and_randaugment_preserve_valid_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"data").mkdir()
            (root/"data/metadata.json").write_text(json.dumps({"normalization":{"mean":[.5]*3,"std":[.5]*3}}))
            with patch("lab3.data.ROOT",root):
                torch.manual_seed(10)
                erasing=BatchTransform({"augmentation":"basic_erasing"},torch.device("cpu"))
                values=erasing(torch.full((16,3,32,32),255,dtype=torch.uint8),True)
                self.assertTrue(((values==0)|(values==1)).all())
                self.assertTrue((values==0).any())
                self.assertTrue(torch.equal(values[:,0]==0,values[:,1]==0))
                rand=BatchTransform({"augmentation":"basic_randaugment"},torch.device("cpu"))
                source=torch.randint(0,256,(4,3,32,32),dtype=torch.uint8)
                for seed in range(10):
                    torch.manual_seed(seed)
                    augmented=rand(source,True)
                    self.assertEqual(augmented.shape,source.shape)
                    self.assertTrue(torch.isfinite(augmented).all())
                    self.assertTrue((augmented>=-1).all() and (augmented<=1).all())

    def test_batch_transform_layout_and_validation_determinism(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data").mkdir()
            (root / "data" / "metadata.json").write_text(json.dumps({"normalization": {"mean": [.5]*3, "std": [.5]*3}}))
            x = torch.randint(0, 256, (7, 3, 32, 32), dtype=torch.uint8)
            with patch("lab3.data.ROOT", root):
                transform = BatchTransform({"augmentation": "basic"}, torch.device("cpu"))
                self.assertEqual(transform(x, True).shape, (7, 3, 32, 32))
                self.assertTrue(torch.equal(transform(x), transform(x)))
                self.assertTrue(torch.allclose(transform(x), x.float() / 127.5 - 1))
                self.assertTrue(torch.isfinite(transform(x, True)).all())

    def test_nested_stratified_subsets(self):
        labels = np.arange(10).repeat(100)
        indices = np.arange(1000)
        previous = set()
        for fraction in [.1, .25, .5, 1.]:
            subset = subset_indices({"fraction": fraction}, labels, indices)
            self.assertTrue(previous.issubset(set(subset)))
            self.assertTrue(np.all(np.bincount(labels[subset], minlength=10) == int(100 * fraction)))
            previous = set(subset)

    def test_models_have_ten_outputs_and_backward(self):
        for config in [{"model": "cnn"}, {"model": "resnet18"}, {"model": "resnet18", "attention": "se"},
                       {"model": "resnet18", "attention": "cbam"}, {"model": "mobilenet"}]:
            model = build_model(config)
            output = model(torch.rand(2, 3, 32, 32))
            self.assertEqual(output.shape, (2, 10))
            output.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_report_update_preserves_manual_text(self):
        text = "## 一、实验概述\n### 1.1 实验背景\n\n手工内容\n### 1.2 实验目标\n"
        once = inject(text, "1.1 ", "test", "generated A")
        twice = inject(once, "1.1 ", "test", "generated B")
        self.assertIn("手工内容", twice)
        self.assertNotIn("generated A", twice)
        self.assertEqual(inject(twice, "1.1 ", "test", "generated B"), twice)

    def test_final_evaluation_is_locked(self):
        from lab3.evaluate import validated_protocol
        with tempfile.TemporaryDirectory() as temp, patch("lab3.evaluate.ROOT", Path(temp)):
            with self.assertRaises(ValueError):
                validated_protocol()

    def test_comparison_tables_preserve_source_and_fraction(self):
        from lab3.compare import comparison_data, plot_comparisons
        from lab3.common import write_json
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for identifier, fraction, group in [("A04_transfer_scratch_32", 1., "transfer"), ("J_data_scratch_10", .1, "data_efficiency")]:
                run = root / "runs" / identifier
                write_json(run / "config.json", {"id": identifier, "group": group, "purpose": "formal", "model": "resnet18", "seed": 42, "fraction": fraction})
                write_json(run / "summary.json", {"completed_epochs": 2, "parameters": 1000, "elapsed_seconds": 3., "validation": {"accuracy": .25}})
            with patch("lab3.compare.ROOT", root):
                rows = comparison_data()
                self.assertEqual(sorted(row["fraction"] for row in rows), [.1, 1.])
                self.assertTrue(all("source" in " ".join(row.keys()) for row in rows))
                plot_comparisons(["data_efficiency"])
                self.assertTrue((root / "results" / "comparison_figures" / "data_efficiency_curve_data.csv").exists())

    @unittest.skipUnless((ROOT / "data" / "splits.npz").exists(), "Official dataset not prepared yet")
    def test_official_split_integrity(self):
        split = np.load(ROOT / "data" / "splits.npz")
        self.assertEqual(len(split["train"]), 45000)
        self.assertEqual(len(split["validation"]), 3000)
        self.assertEqual(len(split["calibration"]), 2000)
        self.assertEqual(len(set(np.concatenate([split[k] for k in split.files]).tolist())), 50000)


if __name__ == "__main__":
    unittest.main()
