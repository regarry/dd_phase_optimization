"""CPU tests for reduced-radius study preparation, profiler discovery, and reporting."""
import json
from pathlib import Path
import numpy as np
import yaml

from RunProfilerInference import find_mask_path
from scripts.optical_report import augment_run
from scripts.render_fixed_dose_report import render_fixed_dose
from scripts.slurm.prepare_reduced_radius_study import prepare_arms


def test_prepare_reduced_radius_study(tmp_path):
    root = tmp_path / "study"
    code = root / "code"
    (code / "training").mkdir(parents=True)
    (code / "training/segments.py").write_text("# stub\n")
    manifest = prepare_arms(
        root,
        Path("configs/tissue_study.example.yaml"),
        account="lsmsmart_gpu",
        fixed_exposure_scale=0.194,
    )
    assert manifest["bme_gpus_used"] == 4
    assert set(manifest["runs"]) == {"between_beads_gaussian", "bce_dice_gaussian", "two_sided_gaussian"}

    between_cfg = yaml.safe_load((root / "runs/between_beads_gaussian/input.yaml").read_text())
    assert between_cfg["lowpass_pinhole_radius_mm"] == 1.62
    assert between_cfg["bessel_half_cone_angle_degrees"] == 2.4
    assert between_cfg["image_volume"] == [128, 1100, 256]
    assert between_cfg["tissue_sample_z_bounds_um"] == [-100, 100]
    assert between_cfg["camera_exposure_mode"] == "fixed"
    assert between_cfg["fixed_exposure_scale"] == 0.194
    assert between_cfg["ce_class_weights"] == [0.1, 1.0, 4.0]
    assert between_cfg["max_epochs"] == 100

    assert len(manifest["runs"]["bce_dice_gaussian"]["scripts"]) == 6
    plan = json.loads((root / "runs/bce_dice_gaussian/segment_plan.json").read_text())
    assert plan["segment_limit"] == 6
    assert plan["expected_gpu_count"] == 2


def test_find_mask_path_prefers_radians_and_tif(tmp_path):
    rad_dir = tmp_path / "learned_phase_masks/radians"
    rad_dir.mkdir(parents=True)
    rad = rad_dir / "mask_phase_epoch_99.tif"
    rad.write_bytes(b"0")
    assert find_mask_path(tmp_path, 99) == rad


def test_optical_report_generates_bead_xz_overlay_without_tissue_bounds(tmp_path):
    out = tmp_path / "run_out"
    out.mkdir()
    x = np.linspace(-500, 499, 11)
    z = np.linspace(-150, 150, 31)
    prof = np.broadcast_to(np.exp(-((z[None, :] / 10.0) ** 2)) + 0.01, (len(x), len(z))).copy()
    np.savez(out / "beam_profiles.npz", x_um=x, z_um=z, learned=prof, gaussian=prof, axicon=prof)
    cam = np.random.RandomState(0).rand(64, 128) * 100
    tgt = np.zeros((64, 128), dtype=np.int64)
    tgt[32, 64] = 1
    xyz = np.array([[64.0, 32.0, 0.0], [20.0, 32.0, 20.0]])
    np.savez(out / "fresh_00.npz", camera_adu=cam, target=tgt, xyz=xyz)
    cfg = {
        "px": 1e-6,
        "image_volume": [64, 128, 256],
        "z_range_cost_function": [0, 0],
        "robust_max_percentile": 0.999,
        "camera_max_adu": 65535,
        "camera_gain": 0.46,
        "target_saturation_ratio": 0.01,
        "epsilon": 1e-6,
        "quantum_efficiency": 0.6,
        "dark_current_mean": 120,
        "read_noise_std": 60,
        "min_clip_value": 0.0,
    }
    meta = {"configuration": cfg, "cases": [{"dataset": "fresh", "index": 0, "file": "fresh_00.npz"}]}
    augment_run({"name": "between_beads_gaussian", "output": str(out)}, meta, {})
    assert (out / "bead_xz_overlay.png").is_file()


def test_render_fixed_dose_report(tmp_path):
    out = tmp_path / "fixed"
    out.mkdir()
    plan = {"output": str(out), "doses": [0.5, 1.0], "runs": [{"name": "two_sided_gaussian"}]}
    (out / "plan.json").write_text(json.dumps(plan))
    results = [{
        "run": "two_sided_gaussian",
        "levels": [
            {"level": "dose_0.5", "dose": 0.5, "classes": [{}, {"f1": 0.4, "precision": 0.5, "recall": 0.33}], "bead_f1_ci95": [0.35, 0.45]},
            {"level": "dose_1", "dose": 1.0, "classes": [{}, {"f1": 0.6, "precision": 0.7, "recall": 0.52}], "bead_f1_ci95": [0.55, 0.65]},
        ],
    }]
    (out / "results.json").write_text(json.dumps(results))
    render_fixed_dose(out / "plan.json")
    assert (out / "dose_f1_curves.png").is_file()
    assert (out / "FIXED_DOSE_REPORT.md").is_file()
    assert (out / "fixed_dose_report.html").is_file()
