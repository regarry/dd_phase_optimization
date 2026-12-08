"""Find the maximum safe bead count on one L40S GPU without CUDA OOM.

Runs each candidate bead count in an isolated subprocess inside a single Slurm
GPU allocation so CUDA out-of-memory failures do not poison subsequent trials.
"""
import argparse
import copy
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import torch
import yaml

from scripts.slurm.prepare_batch_sweep import PLACEHOLDERS, render_batch_yaml
from scripts.slurm.site import directives, load_local_env, module_setup, settings

OOM_EXIT_CODE = 42


def load_or_render_config(config_path):
    text = Path(config_path).read_text(encoding='utf-8')
    if any(token in text for token in PLACEHOLDERS):
        text = render_batch_yaml(
            text,
            phase_mask='gaussian',
            num_classes=1,
            ce_weight=1.0,
            dice_weight=1.0,
            mae_weight=0.0,
            mse_weight=0.0,
            sll_weight=0.0,
            side_lobe_radius=5,
        )
    return yaml.safe_load(text)


def run_trial(config_path, work_dir, num_beads):
    from data.datasets import SyntheticMicroscopeData
    from data.io import expand_config
    from data.preprocessing import generate_bead_templates
    from models.wrappers import ParallelEndToEndModel
    from physics.masks import get_initial_phase_mask
    from physics.phase_io import quantize_phase
    from physics.simulation import TotalVariationLoss
    from training.seeds import seed_all
    from training.training import (
        BinaryDiceLoss,
        DynamicSpatialWellLoss,
        MultiClassDiceLoss,
        compute_total_loss,
    )

    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Bead capacity trial requires a Slurm CUDA allocation')

    trial_dir = Path(work_dir).resolve() / f'trial_{num_beads}'
    trial_dir.mkdir(parents=True, exist_ok=True)
    raw = load_or_render_config(config_path)
    raw.update(
        num_particles_range=[int(num_beads), int(num_beads) + 1],
        batch_size=1,
        accumulation_steps=2,
        ntrain=2,
        nvalid=1,
        max_epochs=1,
        cnn_device='cuda:0',
    )
    cfg = expand_config(copy.deepcopy(raw), str(trial_dir))
    generate_bead_templates(cfg, str(trial_dir))
    seed_all(int(cfg.get('random_seed', 21)))

    try:
        torch.cuda.set_device(0)
        device = torch.device('cuda:0')
        torch.cuda.reset_peak_memory_stats(0)
        model = ParallelEndToEndModel(cfg).train()
        initial_mask = get_initial_phase_mask(cfg)
        mask_param = torch.nn.Parameter(
            torch.from_numpy(initial_mask).float().to(device),
            requires_grad=not cfg.get('freeze_slm', False),
        )
        groups = [{'params': list(model.parameters()), 'lr': float(cfg.get('unet_learning_rate') or cfg['initial_learning_rate'])}]
        if not cfg.get('freeze_slm', False):
            groups.append({'params': [mask_param], 'lr': float(cfg.get('slm_learning_rate') or cfg['initial_learning_rate'])})
        optimizer = torch.optim.Adam(groups)

        num_classes = int(cfg.get('num_classes', 1))
        if num_classes == 3:
            ce_w = torch.tensor(cfg.get('ce_class_weights', [1.0, 1.0, 1.0])).float().to(device)
            funcs = {'ce_loss': torch.nn.CrossEntropyLoss(weight=ce_w), 'dice_loss': MultiClassDiceLoss()}
        else:
            funcs = {'ce_loss': torch.nn.BCEWithLogitsLoss(), 'dice_loss': BinaryDiceLoss()}
        funcs['mse_loss'] = torch.nn.MSELoss()
        funcs['mae_loss'] = torch.nn.L1Loss()
        funcs['tv_loss'] = TotalVariationLoss()
        funcs['spatial_multi_well_loss'] = DynamicSpatialWellLoss(
            x_bound=cfg.get('spatial_well_x'),
            y_target=cfg.get('spatial_well_y'),
            steepness=cfg.get('spatial_well_steepness', 1.0),
        )

        ds = SyntheticMicroscopeData(2, cfg)
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        last_loss = None
        for idx in range(2):
            xyz, target = ds[idx]
            xyz = xyz[None].to(device)
            target = target[None].to(device)
            physical = quantize_phase(mask_param, cfg.get('slm_bit_depth', 8))
            if cfg.get('SpatialMulitWellLoss', False):
                outputs, col_sums = model(physical, xyz)
            else:
                outputs = model(physical, xyz)
                col_sums = None
            loss, _ = compute_total_loss(outputs, target, physical, cfg, funcs, col_sums)
            loss.backward()
            last_loss = float(loss.item())
        for g in optimizer.param_groups:
            for p in g['params']:
                if p.grad is not None:
                    p.grad.div_(2.0)
        optimizer.step()
        torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started

        total_bytes = torch.cuda.get_device_properties(device).total_memory
        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_res = torch.cuda.max_memory_reserved(device)
        grad_norm = float(mask_param.grad.norm().item()) if mask_param.grad is not None else 0.0
        result = dict(
            num_beads=int(num_beads),
            ok=True,
            oom=False,
            loss=last_loss,
            phase_grad_norm=grad_norm,
            step_seconds=elapsed,
            peak_allocated_gb=peak_alloc / (1024 ** 3),
            peak_reserved_gb=peak_res / (1024 ** 3),
            total_gpu_gb=total_bytes / (1024 ** 3),
            headroom_gb=(total_bytes - peak_res) / (1024 ** 3),
            gpu_name=torch.cuda.get_device_name(device),
        )
        print('TRIAL_RESULT ' + json.dumps(result), flush=True)
        return result
    except RuntimeError as exc:
        if 'out of memory' in str(exc).lower():
            result = dict(num_beads=int(num_beads), ok=False, oom=True, error=str(exc).splitlines()[0])
            print('TRIAL_RESULT ' + json.dumps(result), flush=True)
            sys.exit(OOM_EXIT_CODE)
        raise


def _invoke_trial(config_path, work_dir, num_beads):
    proc = subprocess.run(
        [
            sys.executable, '-u', '-m', 'scripts.slurm.probe_max_beads',
            'trial', '--config', str(config_path), '--work-dir', str(work_dir),
            '--beads', str(num_beads),
        ],
        capture_output=True,
        text=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith('TRIAL_RESULT '):
            return json.loads(line[len('TRIAL_RESULT '):])
    if proc.returncode == OOM_EXIT_CODE or 'out of memory' in (proc.stderr + proc.stdout).lower():
        return dict(num_beads=int(num_beads), ok=False, oom=True, error='CUDA out of memory')
    raise RuntimeError(
        f'Trial for {num_beads} beads failed unexpectedly (rc={proc.returncode}):\n{proc.stderr[-1500:]}'
    )


def search_capacity(config_path, work_dir, start=600, step=200, precision=25, max_beads=4000, runner=None):
    runner = runner or (lambda n: _invoke_trial(config_path, work_dir, n))
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    trials = {}

    def test(n):
        n = int(n)
        if n not in trials:
            res = runner(n)
            trials[n] = res
            print(f"[beads={n}] ok={res['ok']} oom={res['oom']} alloc={res.get('peak_allocated_gb', 'N/A')} GB", flush=True)
        return trials[n]

    first = test(start)
    if not first['ok']:
        high_oom = start
        low_ok = None
        curr = max(50, start // 2)
        while curr >= 50:
            res = test(curr)
            if res['ok']:
                low_ok = curr
                break
            high_oom = curr
            if curr == 50:
                break
            curr = max(50, curr // 2)
        if low_ok is None:
            summary = dict(max_safe_beads=0, recommended_beads=0, trials=sorted(trials.values(), key=lambda x: x['num_beads']))
            (work_dir / 'results.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
            return summary
    else:
        low_ok = start
        high_oom = None
        curr = start + step
        while curr <= max_beads:
            res = test(curr)
            if res['ok']:
                low_ok = curr
                curr += step
            else:
                high_oom = curr
                break

    if high_oom is not None:
        while high_oom - low_ok > precision:
            mid = (low_ok + high_oom) // 2
            if mid == low_ok or mid == high_oom:
                break
            if test(mid)['ok']:
                low_ok = mid
            else:
                high_oom = mid

    ordered = sorted(trials.values(), key=lambda x: x['num_beads'])
    safe_90 = [t for t in ordered if t['ok'] and t.get('peak_reserved_gb', 0) <= 0.90 * t.get('total_gpu_gb', 1)]
    recommended = safe_90[-1]['num_beads'] if safe_90 else int(low_ok * 0.9)
    summary = dict(
        config=str(config_path),
        max_safe_beads=low_ok,
        first_oom_beads=high_oom,
        recommended_beads=recommended,
        trials=ordered,
    )
    (work_dir / 'results.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('CAPACITY_SEARCH_DONE ' + json.dumps(dict(max_safe_beads=low_ok, first_oom_beads=high_oom, recommended_beads=recommended)), flush=True)
    return summary


def prepare_job(checkout, config_path='batch_config.yaml', output_dir=None,
                start=600, step=200, precision=25, max_beads=4000,
                gres='gpu:l40s:1', wall_minutes=60, submit=False):
    checkout = Path(checkout).resolve()
    load_local_env(checkout / '.env')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    root = Path(output_dir).resolve() if output_dir else (checkout / 'training_results' / f'bead_capacity_{stamp}')
    root.mkdir(parents=True, exist_ok=False)

    site = settings()
    python = site['python']
    q = shlex.quote
    qos = site['smoke_qos'] or None
    mods = module_setup()
    header = directives(qos=qos, gres=gres)
    sbatch_path = root / 'probe_beads.sbatch'
    script = f'''#!/bin/bash
#SBATCH --job-name=dd_bead_cap
{header}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time={wall_minutes // 60:02d}:{wall_minutes % 60:02d}:00
#SBATCH --output={root}/probe_beads.%j.out
#SBATCH --error={root}/probe_beads.%j.err
set -euo pipefail
{mods}
export PYTHONPATH={q(str(checkout))}
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLCONFIGDIR={q(str(root / 'cache/mpl'))}
export XDG_CACHE_HOME={q(str(root / 'cache/xdg'))}
export TORCH_HOME={q(str(root / 'cache/torch'))}
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME/torch/kernels" "$TORCH_HOME"
cd {q(str(checkout))}
source ./scripts/slurm/worker_runtime.sh
hostname
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
{q(python)} -u -m scripts.slurm.probe_max_beads search \\
    --config {q(str(config_path))} --work-dir {q(str(root))} \\
    --start {int(start)} --step {int(step)} --precision {int(precision)} --max-beads {int(max_beads)}
'''
    sbatch_path.write_text(script, encoding='utf-8')
    subprocess.run(['bash', '-n', str(sbatch_path)], check=True)
    job_id = None
    if submit:
        out = subprocess.check_output(['sbatch', '--parsable', str(sbatch_path)], text=True).strip()
        job_id = int(out.split(';')[0])
    manifest = dict(root=str(root), config=str(config_path), script=str(sbatch_path), job_id=job_id)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd')

    p_prep = sub.add_parser('prepare')
    p_prep.add_argument('--config', default='batch_config.yaml')
    p_prep.add_argument('--output-dir', type=Path, default=None)
    p_prep.add_argument('--start', type=int, default=600)
    p_prep.add_argument('--step', type=int, default=200)
    p_prep.add_argument('--precision', type=int, default=25)
    p_prep.add_argument('--max-beads', type=int, default=4000)
    p_prep.add_argument('--gres', default='gpu:l40s:1')
    p_prep.add_argument('--wall-minutes', type=int, default=60)
    p_prep.add_argument('--submit', action='store_true')

    p_search = sub.add_parser('search')
    p_search.add_argument('--config', default='batch_config.yaml')
    p_search.add_argument('--work-dir', type=Path, required=True)
    p_search.add_argument('--start', type=int, default=600)
    p_search.add_argument('--step', type=int, default=200)
    p_search.add_argument('--precision', type=int, default=25)
    p_search.add_argument('--max-beads', type=int, default=4000)

    p_trial = sub.add_parser('trial')
    p_trial.add_argument('--config', required=True)
    p_trial.add_argument('--work-dir', type=Path, required=True)
    p_trial.add_argument('--beads', type=int, required=True)

    argv = sys.argv[1:]
    if not argv or argv[0] not in ('prepare', 'search', 'trial', '-h', '--help'):
        argv = ['prepare', *argv]
    args = parser.parse_args(argv)
    if args.cmd == 'prepare':
        print(json.dumps(prepare_job(
            Path.cwd(),
            config_path=args.config,
            output_dir=args.output_dir,
            start=args.start,
            step=args.step,
            precision=args.precision,
            max_beads=args.max_beads,
            gres=args.gres,
            wall_minutes=args.wall_minutes,
            submit=args.submit,
        ), indent=2))
    elif args.cmd == 'search':
        search_capacity(args.config, args.work_dir, args.start, args.step, args.precision, args.max_beads)
    elif args.cmd == 'trial':
        run_trial(args.config, args.work_dir, args.beads)


if __name__ == '__main__':
    main()
