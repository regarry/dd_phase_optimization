"""Slurm-native inference, beam-profiler, and fixed-dose evaluation queue."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

PYTHON_DEFAULT = "/rsstu/users/a/agrinba/DeepDesign/deepdesign/bin/python"


def _latest_epoch(run_dir):
    ckpt = Path(run_dir) / "checkpoints" / "latest.pt"
    if ckpt.is_file():
        import torch
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        return int(state["epoch"]), ckpt
    models = Path(run_dir) / "models"
    epochs = []
    if models.is_dir():
        for p in models.glob("net_*.pt"):
            m = re.match(r"net_(\d+)\.pt", p.name)
            if m:
                epochs.append(int(m.group(1)))
    if not epochs:
        raise FileNotFoundError(f"No checkpoint or net_*.pt found in {run_dir}")
    return max(epochs), None


def prepare_evaluation(study_root, account="lsmsmart_gpu", qos="short_gpu", gpu="l40s", python=PYTHON_DEFAULT):
    """Prepare evaluation plan and Slurm sbatch scripts for a completed study."""
    study_root = Path(study_root).resolve()
    manifest = json.loads((study_root / "study_manifest.json").read_text())
    code_dir = Path(manifest["source_snapshot"])
    eval_root = study_root / "evaluation_report"
    eval_root.mkdir(parents=True, exist_ok=True)
    fixed_root = eval_root / "fixed_dose"
    fixed_root.mkdir(exist_ok=True)

    runs_plan = []
    fixed_runs = []
    profiler_cmds = []
    q = shlex.quote

    for name, info in manifest["runs"].items():
        run_dir = Path(info["run_dir"])
        epoch, ckpt = _latest_epoch(run_dir)
        out_dir = eval_root / name
        out_dir.mkdir(exist_ok=True)
        ckpt_path = ckpt if ckpt is not None else run_dir / "checkpoints" / "latest.pt"
        ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        runs_plan.append(dict(
            name=name,
            run_dir=str(run_dir),
            checkpoint=str(ckpt_path),
            checkpoint_sha256=ckpt_sha,
            input_yaml=str(run_dir / "input.yaml"),
            output=str(out_dir),
            epoch=epoch,
        ))
        fixed_runs.append(dict(
            name=name,
            cohort="reduced_radius",
            checkpoint=str(ckpt_path),
            checkpoint_sha256=ckpt_sha,
            artifacts=str(run_dir),
        ))
        profiler_cmds.append(f"{q(python)} RunProfilerInference.py {q(str(run_dir))} {epoch}")

    plan_path = eval_root / "plan.json"
    plan_path.write_text(json.dumps(dict(output=str(eval_root), runs=runs_plan), indent=2) + "\n")

    fixed_plan_path = fixed_root / "plan.json"
    fixed_plan = dict(
        output=str(fixed_root),
        doses=[0.25, 0.5, 1.0, 2.0, 4.0],
        runs=fixed_runs,
    )
    fixed_plan_path.write_text(json.dumps(fixed_plan, indent=2) + "\n")

    sbatch = eval_root / "evaluate_all.sbatch"
    profiler_block = "\n".join(profiler_cmds)
    sbatch.write_text(
        f"""#!/bin/bash
#SBATCH --job-name=dd_rr_eval
#SBATCH --account={account}
#SBATCH --partition=gpu_partners
#SBATCH --qos={qos}
#SBATCH --gres=gpu:{gpu}:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpu19
#SBATCH --output={eval_root}/eval.%j.out
#SBATCH --error={eval_root}/eval.%j.err
set -euo pipefail
export PYTHONPATH={q(str(code_dir))}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR={q(str(eval_root / 'cache/mpl'))}
mkdir -p "$MPLCONFIGDIR"
cd {q(str(code_dir))}
{profiler_block}
{q(python)} -m scripts.evaluate_tissue_study all --plan {q(str(plan_path))} --count 4
{q(python)} -m scripts.evaluate_fixed_dose --plan {q(str(fixed_plan_path))}
{q(python)} -m scripts.render_fixed_dose_report --plan {q(str(fixed_plan_path))} --study-report {q(str(eval_root))}
"""
    )
    subprocess.run(["bash", "-n", str(sbatch)], check=True)
    sbatch.chmod(0o444)
    return sbatch


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--account", default="lsmsmart_gpu")
    p.add_argument("--qos", default="short_gpu")
    p.add_argument("--gpu", default="l40s")
    p.add_argument("--python", default=PYTHON_DEFAULT)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    script = prepare_evaluation(args.study, args.account, args.qos, args.gpu, args.python)
    print(script)
    if args.submit:
        out = subprocess.check_output(["sbatch", "--parsable", str(script)], text=True).strip()
        print("SUBMITTED", out)
