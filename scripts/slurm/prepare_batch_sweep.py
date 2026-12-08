"""Prepare and optionally submit a Slurm parameter sweep from batch_config.yaml."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess

import yaml

from scripts.slurm.site import directives, load_local_env, module_setup, settings

PLACEHOLDERS = (
    '__PHASE_MASK__',
    '__NUM_CLASSES__',
    '__CE_WEIGHT__',
    '__DICE_WEIGHT__',
    '__MAE_WEIGHT__',
    '__MSE_WEIGHT__',
    '__SLL_WEIGHT__',
    '__SIDE_LOBE_RADIUS__',
)


def render_batch_yaml(template_text, *, phase_mask, num_classes, ce_weight, dice_weight,
                      mae_weight, mse_weight, sll_weight, side_lobe_radius):
    replacements = {
        '__PHASE_MASK__': str(phase_mask),
        '__NUM_CLASSES__': str(int(num_classes)),
        '__CE_WEIGHT__': str(ce_weight),
        '__DICE_WEIGHT__': str(dice_weight),
        '__MAE_WEIGHT__': str(mae_weight),
        '__MSE_WEIGHT__': str(mse_weight),
        '__SLL_WEIGHT__': str(sll_weight),
        '__SIDE_LOBE_RADIUS__': str(side_lobe_radius),
    }
    text = template_text
    for token, value in replacements.items():
        text = text.replace(token, value)
    for token in PLACEHOLDERS:
        if token in text:
            raise ValueError(f'Unreplaced placeholder remains in rendered config: {token}')
    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise ValueError('Rendered config must parse as a YAML mapping')
    return text


def prepare(checkout, config_path='batch_config.yaml', output_dir=None,
            masks=('gaussian', 'axicon', 'random'), num_classes=(1,),
            ce_weights=(1.0,), dice_weights=(1.0,), mae_weights=(0.0,),
            mse_weights=(0.0,), sll_weights=(0.0,), side_lobe_radii=(5,),
            wall_time='24:00:00', gres=None, qos=None, submit=False, max_jobs=16):
    checkout = Path(checkout).resolve()
    load_local_env(checkout / '.env')
    template_path = Path(config_path)
    if not template_path.is_absolute():
        template_path = checkout / template_path
    template_text = template_path.read_text(encoding='utf-8')

    lengths = {len(ce_weights), len(dice_weights), len(mae_weights), len(mse_weights), len(sll_weights)}
    if len(lengths) != 1:
        raise ValueError('Loss weight lists must have equal length')

    days, clock = wall_time.split('-', 1) if '-' in wall_time else ('0', wall_time)
    parts = list(map(int, clock.split(':')))
    if len(parts) != 3 or any(v < 0 for v in parts) or parts[1] >= 60 or parts[2] >= 60:
        raise ValueError('wall_time must be [D-]HH:MM:SS')
    seconds = int(days) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]
    if seconds <= 1800:
        raise ValueError('Batch training wall time must exceed 30 minutes')

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    root = Path(output_dir).resolve() if output_dir else (checkout / 'training_results' / f'batch_sweep_{stamp}')
    root.mkdir(parents=True, exist_ok=False)

    site = settings()
    python = site['python']
    q = shlex.quote
    mods = module_setup()
    header = directives(qos=qos, gres=gres)
    runs = {}

    combos = [
        (mask, nc, slr, i)
        for mask in masks
        for nc in num_classes
        for slr in side_lobe_radii
        for i in range(len(ce_weights))
    ]
    if submit and len(combos) > max_jobs:
        raise ValueError(f'Refusing to submit {len(combos)} jobs (exceeds --max-jobs {max_jobs})')

    for mask, nc, slr, i in combos:
        ce_w = ce_weights[i]
        dice_w = dice_weights[i]
        mae_w = mae_weights[i]
        mse_w = mse_weights[i]
        sll_w = sll_weights[i]
        name = f'{mask}_c{nc}_ce{ce_w}_dice{dice_w}_sll{sll_w}_slr{slr}'
        run = root / name
        run.mkdir(parents=True, exist_ok=False)
        rendered = render_batch_yaml(
            template_text,
            phase_mask=mask,
            num_classes=nc,
            ce_weight=ce_w,
            dice_weight=dice_w,
            mae_weight=mae_w,
            mse_weight=mse_w,
            sll_weight=sll_w,
            side_lobe_radius=slr,
        )
        cfg_path = run / 'input.yaml'
        cfg_path.write_text(rendered, encoding='utf-8')
        cfg_path.chmod(0o444)

        parsed = yaml.safe_load(rendered)
        grad_flag = '' if parsed.get('freeze_slm', False) else ' --require-phase-gradient'
        sbatch_path = run / 'job.sbatch'
        script = f'''#!/bin/bash
#SBATCH --job-name=dd_{name[:24]}
{header}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time={wall_time}
#SBATCH --output={run}/slurm.%j.out
#SBATCH --error={run}/slurm.%j.err
set -euo pipefail
{mods}
export PYTHONPATH={q(str(checkout))}
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLCONFIGDIR={q(str(run / 'cache/mpl'))}
export XDG_CACHE_HOME={q(str(run / 'cache/xdg'))}
export TORCH_HOME={q(str(run / 'cache/torch'))}
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME/torch/kernels" "$TORCH_HOME"
cd {q(str(checkout))}
source ./scripts/slurm/worker_runtime.sh
{q(python)} -m utils.worker_preflight --report {q(str(run / 'preflight.json'))}
{q(python)} -u -m training.training --config {q(str(cfg_path))} --run-dir {q(str(run))} \\
    --worker-timeout 60 --progress-every 32 --wall-seconds {seconds - 900} --stop-margin-seconds 900{grad_flag}
'''
        sbatch_path.write_text(script, encoding='utf-8')
        subprocess.run(['bash', '-n', str(sbatch_path)], check=True)
        sbatch_path.chmod(0o444)
        job_id = None
        if submit:
            out = subprocess.check_output(['sbatch', '--parsable', str(sbatch_path)], text=True).strip()
            job_id = int(out.split(';')[0])
        runs[name] = dict(run_dir=str(run), config=str(cfg_path), script=str(sbatch_path), job_id=job_id)

    manifest = dict(root=str(root), template=str(template_path), dry_run=not submit, runs=runs)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='batch_config.yaml')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--masks', nargs='+', default=['gaussian', 'axicon', 'random'])
    parser.add_argument('--num-classes', nargs='+', type=int, default=[1])
    parser.add_argument('--ce-weights', nargs='+', type=float, default=[1.0])
    parser.add_argument('--dice-weights', nargs='+', type=float, default=[1.0])
    parser.add_argument('--mae-weights', nargs='+', type=float, default=[0.0])
    parser.add_argument('--mse-weights', nargs='+', type=float, default=[0.0])
    parser.add_argument('--sll-weights', nargs='+', type=float, default=[0.0])
    parser.add_argument('--side-lobe-radii', nargs='+', type=int, default=[5])
    parser.add_argument('--wall-time', default='24:00:00')
    parser.add_argument('--gres', default=None)
    parser.add_argument('--qos', default=None)
    parser.add_argument('--dry-run', action='store_true', default=True)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--max-jobs', type=int, default=16)
    args = parser.parse_args()
    manifest = prepare(
        Path.cwd(),
        config_path=args.config,
        output_dir=args.output_dir,
        masks=args.masks,
        num_classes=args.num_classes,
        ce_weights=args.ce_weights,
        dice_weights=args.dice_weights,
        mae_weights=args.mae_weights,
        mse_weights=args.mse_weights,
        sll_weights=args.sll_weights,
        side_lobe_radii=args.side_lobe_radii,
        wall_time=args.wall_time,
        gres=args.gres,
        qos=args.qos,
        submit=args.submit,
        max_jobs=args.max_jobs,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
