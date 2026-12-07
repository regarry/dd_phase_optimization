"""Prepare and submit the 40%-reduced galvo-radius & axicon-angle fixed-exposure study."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import yaml

PYTHON_DEFAULT = "/rsstu/users/a/agrinba/DeepDesign/deepdesign/bin/python"

COMMON_OVERRIDES = dict(
    lowpass_pinhole_radius_mm=1.62,
    bessel_half_cone_angle_degrees=2.4,
    image_volume=[128, 1100, 256],
    tissue_sample_z_bounds_um=[-100, 100],
    num_particles_range=[1200, 1201],
    ntrain=128,
    nvalid=32,
    batch_size=1,
    accumulation_steps=32,
    max_epochs=100,
    save_epoch_interval=10,
    early_stopping_patience=200,
    early_stopping_min_delta=0.001,
    minimum_training_seconds=0,
    random_seed=21,
    training_seed=211,
    validation_seed=212,
    initial_phase_mask="gaussian",
    gaussian_phase_mode="focused",
    phase_mask_file=None,
    phase_mask_input_units=None,
    freeze_unet=False,
    freeze_slm=False,
    resume_checkpoint=None,
    resume_reset_early_stopping=False,
    convolve_psf_ground_truth=False,
    bead_radius=1.5,
    z_depth_list=[0],
    z_coupled_ratio=0.5,
    z_coupled_spacing_range=[1, 10],
    z_coupled_lateral_jitter_px=3,
    emission_strength_range=[0.5, 1.5],
    ce_loss_weight=1,
    dice_loss_weight=1,
    mae_loss_weight=0,
    mse_loss_weight=0,
    tv_loss_weight=0,
    spatial_multi_well_loss_weight=0,
    camera_exposure_mode="fixed",
)

DEFAULT_SCHEDULE = {
    "two_sided_gaussian": {"qos": "p_bme_gpu", "gpu": "l40s", "count": 2, "segments": 1, "wall": "14:00:00"},
    "between_beads_gaussian": {"qos": "p_bme_gpu", "gpu": "l40s", "count": 2, "segments": 1, "wall": "14:00:00"},
    "bce_dice_gaussian": {"qos": "short_gpu", "gpu": "l40s", "count": 2, "segments": 6, "wall": "02:00:00"},
}


def sha256_file(path):
    """Return hex SHA-256 digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_source(checkout, code_dir):
    """Copy tracked/unignored source files into an immutable snapshot."""
    checkout = Path(checkout).resolve()
    code_dir = Path(code_dir)
    code_dir.mkdir(parents=True, exist_ok=True)
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=checkout,
    ).decode().split("\0")
    for rel in files:
        src = checkout / rel
        if not rel or not src.is_file():
            continue
        dst = code_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        dst.chmod(0o444)


def arm_configs(base, fixed_exposure_scale):
    """Build the three matched arm configurations sharing calibrated fixed exposure."""
    common = copy.deepcopy(base)
    common.update(COMMON_OVERRIDES)
    common["fixed_exposure_scale"] = float(fixed_exposure_scale)
    for k in list(common):
        if k.startswith("tissue_") and k not in ("tissue_sample_z_bounds_um", "tissue_spatial_loss_weight"):
            common.pop(k)

    between = copy.deepcopy(common)
    between.update(num_classes=3, ce_class_weights=[0.1, 1.0, 4.0], tissue_spatial_loss_weight=0)

    bce_dice = copy.deepcopy(common)
    bce_dice.update(num_classes=1, tissue_spatial_loss_weight=0)

    two_sided = copy.deepcopy(common)
    two_sided.update(
        num_classes=1,
        tissue_spatial_loss_weight=0.01,
        tissue_profile_x_um=[-400, -200, 0, 200, 400],
        tissue_profile_z_bounds_um=[-150, 150],
        tissue_z_bounds_um=[-100, 100],
        tissue_core_halfwidth_um=5,
        tissue_core_min_fraction=0.8,
        tissue_core_floor_weight=10,
        tissue_core_uniformity_weight=0,
    )
    return {
        "between_beads_gaussian": between,
        "bce_dice_gaussian": bce_dice,
        "two_sided_gaussian": two_sided,
    }


def _wall_seconds(clock):
    h, m, s = (int(v) for v in clock.split(":"))
    return h * 3600 + m * 60 + s


def _write_sbatch(path, job_name, account, qos, gpu, count, clock, run_dir, code_dir, python, cmd):
    q = shlex.quote
    path.write_text(
        f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account={account}
#SBATCH --partition=gpu_partners
#SBATCH --qos={qos}
#SBATCH --gres=gpu:{gpu}:{count}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time={clock}
#SBATCH --exclude=gpu19
#SBATCH --output={run_dir}/{path.stem}.%j.out
#SBATCH --error={run_dir}/{path.stem}.%j.err
set -euo pipefail
export PYTHONPATH={q(str(code_dir))}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR={q(str(run_dir / 'cache/mpl'))}
export XDG_CACHE_HOME={q(str(run_dir / 'cache/xdg'))}
export TORCH_HOME={q(str(run_dir / 'cache/torch'))}
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME/torch/kernels" "$TORCH_HOME"
cd {q(str(code_dir))}
source scripts/slurm/worker_runtime.sh
{q(python)} -m utils.worker_preflight --report {q(str(run_dir / (path.stem + '_preflight.json')))}
{cmd}
"""
    )
    subprocess.run(["bash", "-n", str(path)], check=True)
    path.chmod(0o444)


def prepare_smoke(root, base_config, account="lsmsmart_gpu", checkout=None, python=PYTHON_DEFAULT):
    """Prepare 1-epoch smoke + fixed-exposure calibration job."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    code_dir = root / "code"
    if not code_dir.exists():
        freeze_source(checkout or Path.cwd(), code_dir)

    smoke_dir = root / "smoke"
    smoke_dir.mkdir(exist_ok=True)
    base = yaml.safe_load(Path(base_config).read_text())
    smoke_cfg = copy.deepcopy(base)
    smoke_cfg.update(COMMON_OVERRIDES)
    smoke_cfg.update(num_classes=1, tissue_spatial_loss_weight=0, max_epochs=1, camera_exposure_mode="auto_percentile")
    calib_yaml = smoke_dir / "calib_input.yaml"
    calib_yaml.write_text(yaml.safe_dump(smoke_cfg, sort_keys=False))
    calib_yaml.chmod(0o444)

    q = shlex.quote
    calib_py = (
        "import json, random, torch, yaml, numpy as np; "
        "from pathlib import Path; "
        "from data.io import expand_config; "
        "from data.datasets import SyntheticMicroscopeData; "
        "from data.preprocessing import generate_bead_templates; "
        "from physics.masks import get_initial_phase_mask; "
        "from physics.phase_io import quantize_phase; "
        "from physics.simulation import OpticsSimulation; "
        f"raw=yaml.safe_load(Path({q(str(calib_yaml))}).read_text()); "
        f"cfg=expand_config(dict(raw), {q(str(smoke_dir))}); "
        f"generate_bead_templates(cfg, {q(str(smoke_dir))}); "
        "np.random.seed(2026112301); random.seed(2026112301); torch.manual_seed(2026112301); "
        "ds=SyntheticMicroscopeData(4, cfg); scenes=[ds[i] for i in range(4)]; "
        "sim=OpticsSimulation(cfg, torch.device('cuda:0')).eval(); "
        "g=quantize_phase(torch.from_numpy(get_initial_phase_mask(cfg)).float().cuda(), cfg.get('slm_bit_depth', 8)); "
        "calib=torch.cat([sim(g, xyz[None].cuda()) for xyz, _ in scenes], dim=0); "
        "robust=float(torch.quantile(calib.flatten(), cfg['robust_max_percentile'])); "
        "scale=(cfg['camera_max_adu']/cfg['camera_gain'])*cfg['target_saturation_ratio']/(robust+cfg['epsilon']); "
        "proto=dict(fixed_exposure_scale=scale, calibration_gaussian_ideal_percentile=robust, calibration_seed=2026112301, calibration_scenes=4, lowpass_pinhole_radius_mm=cfg['lowpass_pinhole_radius_mm'], image_volume=cfg['image_volume']); "
        f"Path({q(str(root / 'fixed_dose_protocol.json'))}).write_text(json.dumps(proto, indent=2)+'\\n'); "
        "raw['camera_exposure_mode']='fixed'; raw['fixed_exposure_scale']=scale; "
        f"Path({q(str(smoke_dir / 'input.yaml'))}).write_text(yaml.safe_dump(raw, sort_keys=False)); "
        "print('CALIBRATED_FIXED_SCALE', scale, flush=True)"
    )
    cmd = (
        f"{q(python)} -c {q(calib_py)}\n"
        f"{q(python)} -u -m training.training --config {q(str(smoke_dir / 'input.yaml'))} "
        f"--run-dir {q(str(smoke_dir))} --worker-timeout 60 --progress-every 32 "
        "--require-phase-gradient --wall-seconds 1500 --stop-margin-seconds 120"
    )
    sbatch = smoke_dir / "smoke.sbatch"
    _write_sbatch(sbatch, "dd_rr_smoke", account, "short_gpu", "l40s", 2, "00:30:00", smoke_dir, code_dir, python, cmd)
    return sbatch


def prepare_arms(root, base_config, account="lsmsmart_gpu", schedule=None, fixed_exposure_scale=None, python=PYTHON_DEFAULT):
    """Prepare the 3 matched arms with immutable configs, segment plans, and sbatch scripts."""
    root = Path(root).resolve()
    code_dir = root / "code"
    if not (code_dir / "training/segments.py").is_file():
        freeze_source(Path.cwd(), code_dir)

    if fixed_exposure_scale is None:
        proto_path = root / "fixed_dose_protocol.json"
        if not proto_path.is_file():
            raise FileNotFoundError(f"Missing {proto_path}; run prepare-smoke on GPU or pass --fixed-exposure-scale")
        fixed_exposure_scale = float(json.loads(proto_path.read_text())["fixed_exposure_scale"])

    sched = dict(DEFAULT_SCHEDULE if schedule is None else schedule)
    bme_gpus = sum(int(v["count"]) for v in sched.values() if v["qos"] == "p_bme_gpu")
    if bme_gpus > 4:
        raise ValueError(f"BME GPU total ({bme_gpus}) exceeds permitted cap of 4")

    base = yaml.safe_load(Path(base_config).read_text())
    configs = arm_configs(base, fixed_exposure_scale)
    runs = {}
    q = shlex.quote

    for name, raw in configs.items():
        req = sched[name]
        segments = int(req.get("segments", 1))
        if not 1 <= segments <= 10:
            raise ValueError(f"Invalid segment count {segments} for {name}")
        run = root / "runs" / name
        run.mkdir(parents=True, exist_ok=False)

        input_path = run / "input.yaml"
        input_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        input_path.chmod(0o444)

        plan = dict(
            segment_limit=segments,
            config_sha256=sha256_file(input_path),
            expected_gpu_count=int(req["count"]),
            source_snapshot=str(code_dir),
            requested_gpu_type=req["gpu"],
            minimum_actual_training_seconds=0,
        )
        plan_path = run / "segment_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")
        plan_path.chmod(0o444)

        wall_s = _wall_seconds(req["wall"])
        margin_s = min(900, max(120, wall_s // 8))
        scripts = []
        for idx in range(1, segments + 1):
            sbatch = run / f"segment_{idx:02d}.sbatch"
            cmd = (
                f"{q(python)} -u -m training.segments run --run-dir {q(str(run))} "
                f"--segment-index {idx} --segment-limit {segments} "
                f"--wall-seconds {wall_s - 300} --margin-seconds {margin_s}"
            )
            _write_sbatch(
                sbatch, f"dd_{name[:14]}_{idx:02d}", account, req["qos"],
                req["gpu"], int(req["count"]), req["wall"], run, code_dir, python, cmd,
            )
            scripts.append(str(sbatch))

        runs[name] = dict(
            run_dir=str(run),
            scripts=scripts,
            job_ids=[],
            resources=req,
            config_sha256=sha256_file(input_path),
        )

    manifest = dict(
        runs=runs,
        source_snapshot=str(code_dir),
        fixed_exposure_scale=fixed_exposure_scale,
        bme_gpus_used=bme_gpus,
        notes="40% reduced galvo radius (1.62 mm) & axicon angle (2.4 deg); 1003 um safe emitter span; fixed exposure; 100 epochs",
    )
    (root / "study_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def submit_study(root):
    """Submit prepared runs with afterok dependency chains."""
    root = Path(root).resolve()
    manifest_path = root / "study_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, run in manifest["runs"].items():
        predecessor = run["job_ids"][-1] if run["job_ids"] else None
        for script in run["scripts"][len(run["job_ids"]):]:
            cmd = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes"]
            if predecessor is not None:
                cmd.append(f"--dependency=afterok:{predecessor}")
            cmd.append(script)
            out = subprocess.check_output(cmd, text=True).strip()
            job_id = int(out.split(";")[0])
            run["job_ids"].append(job_id)
            predecessor = job_id
            tmp = manifest_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, indent=2) + "\n")
            tmp.replace(manifest_path)
            print(name, job_id, flush=True)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare-smoke", "prepare-arms", "submit"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base-config", type=Path, default=Path("configs/tissue_study.example.yaml"))
    p.add_argument("--account", default="lsmsmart_gpu")
    p.add_argument("--schedule", type=Path)
    p.add_argument("--fixed-exposure-scale", type=float)
    p.add_argument("--python", default=PYTHON_DEFAULT)
    args = p.parse_args()

    if args.action == "prepare-smoke":
        print(prepare_smoke(args.root, args.base_config, account=args.account, python=args.python))
    elif args.action == "prepare-arms":
        sched = json.loads(args.schedule.read_text()) if args.schedule else None
        prepare_arms(
            args.root, args.base_config, account=args.account, schedule=sched,
            fixed_exposure_scale=args.fixed_exposure_scale, python=args.python,
        )
    else:
        submit_study(args.root)
