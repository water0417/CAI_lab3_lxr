"""Exercise training, gated evaluation, calibration, Grad-CAM and redraw on synthetic data."""
from __future__ import annotations

from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from lab3.common import sha256, write_json
    import lab3.analysis as analysis
    import lab3.evaluate as evaluate
    import lab3.train as training
    import lab3.plot as plotting
    config = {"id": "synthetic_pipeline", "model": "cnn", "epochs": 1, "batch_size": 10,
              "lr": .01, "seed": 42, "device": "cpu", "threads": 4, "workers": 0,
              "amp": False, "augmentation": "basic", "purpose": "verification", "loss": "ce"}
    checks = {}
    with tempfile.TemporaryDirectory(prefix="lab3_e2e_") as temporary, ExitStack() as stack:
        root = Path(temporary)
        (root / "data").mkdir()
        shutil.copy2(ROOT / "reports" / "report_template.md", root / "Lab3报告.md")
        rng = np.random.default_rng(7)
        np.savez(root / "data" / "cifar10.npz", train_images=rng.integers(0, 256, (40, 32, 32, 3), dtype=np.uint8),
                 train_labels=np.arange(40) % 10, test_images=rng.integers(0, 256, (20, 32, 32, 3), dtype=np.uint8),
                 test_labels=np.arange(20) % 10)
        np.savez(root / "data" / "splits.npz", train=np.arange(20), validation=np.arange(20, 30), calibration=np.arange(30, 40))
        write_json(root / "data" / "metadata.json", {"normalization": {"mean": [.5]*3, "std": [.5]*3}})
        for module_name in ["common", "data", "train", "report", "report_sections", "report_synthesis", "compare", "plot", "evaluate", "analysis"]:
            module = importlib.import_module("lab3." + module_name)
            stack.enter_context(patch.object(module, "ROOT", root))
        path = training.train(config)
        checks["train_artifacts"] = all((path / name).exists() for name in ["history.csv", "summary.json", "model_structure.csv", "validation_predictions.npz", "figures/training_curves.svg"])
        protocol = {"runs": [{"id": config["id"], "config_sha256": sha256(path / "config.json"),
                                "checkpoint_sha256": sha256(path / "checkpoints" / "best.pt")}],
                    "final_run": config["id"], "ensemble_members": [config["id"]],
                    "robustness_models": [config["id"]], "split_sha256": sha256(root / "data" / "splits.npz"),
                    "corruptions": {"gaussian_noise": [.03]}, "corruption_seed": 7,
                    "paired_comparisons": [[config["id"], config["id"]]], "bootstrap_repetitions": 20}
        write_json(root / "results" / "freeze.json", protocol)
        for label in ["baseline", "final"]:
            for seed in [43, 44, 45]:
                write_json(root / "runs" / f"R_{label}_seed{seed}" / "test_metrics.json", {"accuracy": .1 + .001*(seed-43)})

        def post_analysis(current):
            analysis.explanations(config["id"])
            with np.load(path/"explanations/gradcam_data.npz") as source:
                matched_indices=source["source_indices"][::-1].copy()
            analysis.explanations(config["id"],matched_indices,"matched_explanations")
            with np.load(path/"matched_explanations/gradcam_data.npz") as source:
                checks["matched_cam_preserves_requested_order"]=bool(np.array_equal(source["source_indices"],matched_indices))
            analysis.corruption_experiment(config["id"], current)

        with patch.object(analysis, "explain_and_corrupt", post_analysis):
            evaluate.evaluate_all()
        checks["test_artifacts"] = all((path / name).exists() for name in ["test_predictions.npz", "test_metrics.json", "test_tta_predictions.npz", "test_calibrated_predictions.npz", "inference_timing.json", "temperature.json"])
        checks["analysis_artifacts"] = all((path / name).exists() for name in ["explanations/gradcam_data.npz", "explanations/sample_manifest.csv", "robustness/robustness.csv"])
        with np.load(path / "explanations/gradcam_data.npz") as cam:
            activations=cam["featuremaps"]
            gradients=cam["raw_feature_gradients"]
            weights=cam["pooled_gradient_weights"]
            checks["gradcam_full_gradient_shape"]=bool(gradients.shape==activations.shape and activations.shape[1]==256)
            checks["gradcam_saved_weights_reconstruct"]=bool(np.allclose(gradients.mean(axis=(2,3)),weights,atol=1e-6))
            checks["gradcam_saved_cam_reconstruct"]=bool(np.allclose((activations*weights[:,:,None,None]).sum(axis=1),cam["pre_relu_cams"],atol=1e-5))
        checks["statistics"] = (root / "results" / "paired_statistics.json").exists()
        plotting.replot_auxiliary(path)
        checks["replot_from_saved_arrays"] = (path / "robustness" / "corruption_examples.svg").exists()
        checks["matched_cam_replot"]=(path/"matched_explanations/gradcam_examples.svg").exists()
        raw = np.load(path / "test_predictions.npz")
        calibrated = np.load(path / "test_calibrated_predictions.npz")
        checks["calibration_preserves_argmax"] = bool(np.array_equal(raw["logits"].argmax(1), calibrated["logits"].argmax(1)))
        checks["prediction_source_alignment"] = bool(np.array_equal(raw["source_indices"], np.arange(20)))
        raw.close()
        calibrated.close()
        report = (root / "Lab3报告.md").read_text(encoding="utf-8")
        checks["report_incremental_results"] = "测试总准确率" in report and "Grad-CAM" in report
        # Preserve a disposable-preview figure for visual QA, explicitly marked synthetic.
        preview = ROOT / "results" / "verification_preview"
        preview.mkdir(parents=True, exist_ok=True)
        for source in [path / "figures" / "training_curves.png", path / "figures" / "test_confusion.png", path / "explanations" / "gradcam_examples.png"]:
            shutil.copy2(source, preview / source.name)
    result = {"scope": "synthetic engineering integration only; not CIFAR-10 performance", "checks": checks,
              "all_passed": all(checks.values())}
    write_json(ROOT / "results" / "integration_verification.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not result["all_passed"]:
        raise AssertionError("Integration verification failed")


if __name__ == "__main__":
    main()
