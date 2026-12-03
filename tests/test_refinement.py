"""Validation refinement must never mutate a started run or consume test metrics."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("refinement",ROOT/"scripts/refine_selection_guard.py")
refinement=importlib.util.module_from_spec(spec)
spec.loader.exec_module(refinement)


class RefinementTests(unittest.TestCase):
    def fixture(self,root):
        from lab3.common import write_json
        ids=["F00_baseline","F01_best_single","F02_combination","G_basic_augmentation","G_ce_loss",
             "G_constant_lr","G_no_attention","G_no_ema"]
        for identifier in ids:
            config={"id":identifier,"model":"resnet18","loss":"ce" if identifier=="G_ce_loss" else "smooth",
                    "augmentation":"basic_randaugment","ema":True,"seed":42,"image_size":32,"epochs":180,
                    "purpose":"formal","lr":.03,"batch_size":128}
            directory=root/"runs"/identifier
            write_json(directory/"config.json",config)
            write_json(directory/"status.json",{"state":"completed"})
            write_json(directory/"summary.json",{"parameters":1000,"validation":{"accuracy":.96 if identifier=="G_ce_loss" else .95}})
        write_json(root/"results/final_selection.json",{"selected_run":"F02_combination","validation_accuracy":.95})
        for seed in [43,44,45]:
            write_json(root/"configs/repeat"/f"R_final_seed{seed}.json",{"id":f"R_final_seed{seed}","seed":seed,"old":True})
        for name in ["I_student_standalone","I_student_kd"]:
            write_json(root/"configs/distillation"/(name+".json"),{"id":name,"image_size":32})
        write_json(root/"configs/wall_clock/M_time_final.json",{"id":"M_time_final","max_seconds":60})

    def test_updates_only_unused_configs_and_keeps_original(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.fixture(root)
            with patch.object(refinement,"ROOT",root):
                winner=refinement.amend_selection()
            self.assertEqual(winner,"G_ce_loss")
            for seed in [43,44,45]:
                cfg=json.loads((root/"configs/repeat"/f"R_final_seed{seed}.json").read_text())
                self.assertEqual(cfg["loss"],"ce")
                self.assertEqual(cfg["seed"],seed)
            self.assertEqual(json.loads((root/"results/initial_final_selection.json").read_text())["selected_run"],"F02_combination")
            self.assertTrue((root/"results/protocol_amendment_original_configs/repeat/R_final_seed43.json").exists())

    def test_started_run_prevents_any_config_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.fixture(root)
            path=root/"configs/repeat/R_final_seed43.json"
            before=path.read_bytes()
            (root/"runs/R_final_seed45").mkdir()
            with patch.object(refinement,"ROOT",root),self.assertRaises(RuntimeError):
                refinement.amend_selection()
            self.assertEqual(before,path.read_bytes())

    def test_test_metrics_lock_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.fixture(root)
            (root/"runs/F00_baseline/test_metrics.json").write_text("{}")
            with patch.object(refinement,"ROOT",root),self.assertRaises(RuntimeError):
                refinement.amend_selection()


if __name__=="__main__":
    unittest.main()
