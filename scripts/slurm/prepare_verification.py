"""Prepare and run bounded 1-GPU and 2-GPU Slurm verification jobs."""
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

import numpy as np
import tifffile
import torch
import yaml

from scripts.slurm.site import directives, load_local_env, module_setup, settings


def _render_script(path, job_name, gres, minutes, run_root, checkout, commands):
    site = settings()
    python = site['python']
    q = shlex.quote
    qos = site['smoke_qos'] or None
    mods = module_setup()
    block = directives(qos=qos, gres=gres)
    body = '\n'.join(commands)
    script = f'''#!/bin/bash
#SBATCH --job-name={job_name}
{block}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time={minutes // 60:02d}:{minutes % 60:02d}:00
#SBATCH --output={run_root}/{job_name}.%j.out
#SBATCH --error={run_root}/{job_name}.%j.err
set -euo pipefail
{mods}
export PYTHONPATH={q(str(checkout))}
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLCONFIGDIR={q(str(run_root / 'cache/mpl'))}
export XDG_CACHE_HOME={q(str(run_root / 'cache/xdg'))}
export TORCH_HOME={q(str(run_root / 'cache/torch'))}
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME/torch/kernels" "$TORCH_HOME"
cd {q(str(checkout))}
source ./scripts/slurm/worker_runtime.sh
hostname
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
{body}
'''
    path.write_text(script, encoding='utf-8')
    subprocess.run(['bash', '-n', str(path)], check=True)
    return str(path)


def prepare(checkout, output_dir=None, write_calibration=False, gres_1gpu='gpu:l40s:1',
            gres_2gpu='gpu:l40s:2', wall_minutes=45, submit=False):
    load_local_env(Path(checkout) / '.env')
    checkout = Path(checkout).resolve()
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    root = Path(output_dir).resolve() if output_dir else (checkout / 'training_results' / f'verify_{stamp}')
    root.mkdir(parents=True, exist_ok=False)
    python = settings()['python']
    q = shlex.quote

    calib_cmd = (
        f"{q(python)} -u -m scripts.calibrate_fixed_exposure --config config.yaml "
        f"--output-json {q(str(root / 'calibration.json'))}"
    )
    if write_calibration:
        calib_cmd += ' --write config.yaml batch_config.yaml'

    cmds_1gpu = [
        f"{q(python)} -m utils.worker_preflight --report {q(str(root / 'preflight_1gpu.json'))}",
        calib_cmd,
        f"{q(python)} -m pytest -q tests",
        f"{q(python)} -u -m scripts.slurm.prepare_verification smoke-check --config config.yaml "
        f"--run-dir {q(str(root / 'smoke_1gpu'))} --expected-gpus 1",
        f"{q(python)} -u -m scripts.slurm.prepare_verification beam-compare "
        f"--config {q(str(root / 'smoke_1gpu/config.yaml'))} --output {q(str(root / 'beam_compare'))}",
        f"{q(python)} -c {q('import json,pathlib; pathlib.Path(' + repr(str(root / 'verify_1gpu_success.json')) + ').write_text(json.dumps(dict(success=True), indent=2))')}",
    ]
    cmds_2gpu = [
        f"{q(python)} -m utils.worker_preflight --report {q(str(root / 'preflight_2gpu.json'))}",
        f"{q(python)} -u -m scripts.transfer_smoke --config configs/phase_transfer.example.yaml "
        f"--output {q(str(root / 'transfer_smoke'))}",
        f"{q(python)} -u -m scripts.slurm.prepare_verification smoke-check --config config.yaml "
        f"--run-dir {q(str(root / 'smoke_2gpu'))} --expected-gpus 2",
        f"{q(python)} -c {q('import json,pathlib; pathlib.Path(' + repr(str(root / 'verify_2gpu_success.json')) + ').write_text(json.dumps(dict(success=True), indent=2))')}",
    ]

    sbatch_1 = _render_script(root / 'verify_1gpu.sbatch', 'dd_verify_1gpu', gres_1gpu, wall_minutes, root, checkout, cmds_1gpu)
    sbatch_2 = _render_script(root / 'verify_2gpu.sbatch', 'dd_verify_2gpu', gres_2gpu, wall_minutes, root, checkout, cmds_2gpu)

    manifest = dict(
        root=str(root),
        checkout=str(checkout),
        write_calibration=bool(write_calibration),
        scripts=dict(verify_1gpu=sbatch_1, verify_2gpu=sbatch_2),
        job_ids={},
    )
    if submit:
        out1 = subprocess.check_output(['sbatch', '--parsable', sbatch_1], text=True).strip()
        job1 = int(out1.split(';')[0])
        out2 = subprocess.check_output(
            ['sbatch', '--parsable', '--kill-on-invalid-dep=yes', f'--dependency=afterok:{job1}', sbatch_2],
            text=True,
        ).strip()
        job2 = int(out2.split(';')[0])
        manifest['job_ids'] = dict(verify_1gpu=job1, verify_2gpu=job2)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def run_smoke_check(config_path, run_dir, expected_gpus=None):
    from training.checkpoint import read_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError('Smoke verification requires CUDA')
    visible = torch.cuda.device_count()
    if expected_gpus is not None and visible != int(expected_gpus):
        raise RuntimeError(f'Expected {expected_gpus} visible GPUs, found {visible}')

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    raw.update(
        ntrain=4,
        nvalid=4,
        batch_size=1,
        accumulation_steps=2,
        max_epochs=1,
        save_epoch_interval=1,
        ce_loss_weight=1.0,
        dice_loss_weight=1.0,
    )
    smoke_cfg = run_dir / 'smoke_input.yaml'
    smoke_cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')

    subprocess.run(
        [
            sys.executable, '-u', '-m', 'training.training',
            '-c', str(smoke_cfg), '--run-dir', str(run_dir),
            '--worker-timeout', '60', '--progress-every', '2',
            '--require-phase-gradient',
        ],
        check=True,
    )

    ckpt_path = run_dir / 'checkpoints/latest.pt'
    state1 = read_checkpoint(ckpt_path)
    if state1['epoch'] != 0 or len(state1['train_losses']) != 1:
        raise RuntimeError('Epoch 0 smoke checkpoint verification failed')
    grad_info = json.loads((run_dir / 'first_phase_gradient.json').read_text(encoding='utf-8'))
    if not math.isfinite(grad_info['norm']) or grad_info['norm'] <= 0.0:
        raise RuntimeError('Smoke run did not record finite positive phase gradient')
    expected_groups = 1 if raw.get('freeze_slm', False) else 2
    if len(state1['optimizer']['param_groups']) != expected_groups:
        raise RuntimeError(f'Expected {expected_groups} optimizer param groups')

    resume_cfg = run_dir / 'smoke_resume.yaml'
    resume_cfg.write_text(
        yaml.safe_dump(dict(resume_checkpoint=str(ckpt_path), max_epochs=2), sort_keys=False),
        encoding='utf-8',
    )
    subprocess.run(
        [
            sys.executable, '-u', '-m', 'training.training',
            '-c', str(resume_cfg), '--run-dir', str(run_dir),
            '--worker-timeout', '60', '--progress-every', '2',
            '--require-phase-gradient',
        ],
        check=True,
    )

    state2 = read_checkpoint(ckpt_path)
    if state2['epoch'] != 1 or len(state2['train_losses']) != 2 or len(state2['val_losses']) != 2:
        raise RuntimeError('Smoke resume checkpoint verification failed')
    if not all(math.isfinite(v) for v in state2['train_losses'] + state2['val_losses']):
        raise RuntimeError('Nonfinite loss recorded during smoke verification')
    if not torch.isfinite(state2['raw_phase']).all():
        raise RuntimeError('Nonfinite phase recorded during smoke verification')

    summary = dict(
        success=True,
        visible_gpus=visible,
        gpu_names=[torch.cuda.get_device_name(i) for i in range(visible)],
        train_losses=state2['train_losses'],
        val_losses=state2['val_losses'],
        first_phase_gradient=grad_info,
        param_groups=[dict(name=g.get('name', i), lr=g['lr']) for i, g in enumerate(state2['optimizer']['param_groups'])],
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),
    )
    (run_dir / 'smoke_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('SMOKE_VERIFY_SUCCESS ' + json.dumps(summary), flush=True)
    return summary


def run_beam_compare(config_path, output_dir):
    from beam_profiler import run_beam_profiler
    from physics.masks import get_initial_phase_mask
    from physics.phase_io import quantize_phase
    from physics.simulation import OpticsSimulation

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))

    profiles = {}
    spectra = {}
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    for label, enabled in (('enabled', True), ('disabled', False)):
        cfg = copy.deepcopy(base)
        cfg['pixel_transfer_enabled'] = enabled
        cfg['initial_phase_mask'] = 'axicon'
        cfg_path = out / f'{label}.yaml'
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        run_beam_profiler(config_path=str(cfg_path), output_dir=str(out / label), gen_phase_mask='axicon')
        bp = tifffile.imread(str(out / label / 'beam_profile/beam_profile.tiff')).astype(np.float64)
        profiles[label] = bp

        sim = OpticsSimulation(cfg, device).eval()
        phase = quantize_phase(
            torch.from_numpy(get_initial_phase_mask(cfg)).float().to(device),
            cfg.get('slm_bit_depth', 8),
        )
        with torch.no_grad():
            field = sim.sample_4f(phase)
            spec = torch.fft.fft2(field).abs().squeeze().cpu().numpy()
        spectra[label] = spec

    spec_ratio_dc = float((spectra['enabled'][0, 0] / max(spectra['disabled'][0, 0], 1e-12)) ** 2)
    axis = str(base.get('slm_carrier_axis', 'x')).lower()
    if axis == 'x':
        pos_mean = float(spectra['enabled'][0, 1:16].mean())
        neg_mean = float(spectra['enabled'][0, -15:].mean())
    else:
        pos_mean = float(spectra['enabled'][1:16, 0].mean())
        neg_mean = float(spectra['enabled'][-15:, 0].mean())

    summary = dict(
        success=True,
        pixel_transfer_dc_power_ratio=spec_ratio_dc,
        expected_sinc2_025=float(np.sinc(0.25) ** 2),
        adding_side_mean_amp=pos_mean,
        subtracting_side_mean_amp=neg_mean,
        adding_lt_subtracting=pos_mean < neg_mean,
        beam_profile_rel_l2_diff=float(
            np.linalg.norm(profiles['enabled'] - profiles['disabled'])
            / max(np.linalg.norm(profiles['disabled']), 1e-12)
        ),
        enabled_peak=float(profiles['enabled'].max()),
        disabled_peak=float(profiles['disabled'].max()),
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('BEAM_COMPARE_SUCCESS ' + json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd')

    p_prep = sub.add_parser('prepare')
    p_prep.add_argument('--output-dir', type=Path, default=None)
    p_prep.add_argument('--write-calibration', action='store_true')
    p_prep.add_argument('--gres-1gpu', default='gpu:l40s:1')
    p_prep.add_argument('--gres-2gpu', default='gpu:l40s:2')
    p_prep.add_argument('--wall-minutes', type=int, default=45)
    p_prep.add_argument('--submit', action='store_true')

    p_smoke = sub.add_parser('smoke-check')
    p_smoke.add_argument('--config', type=Path, required=True)
    p_smoke.add_argument('--run-dir', type=Path, required=True)
    p_smoke.add_argument('--expected-gpus', type=int, default=None)

    p_beam = sub.add_parser('beam-compare')
    p_beam.add_argument('--config', type=Path, required=True)
    p_beam.add_argument('--output', type=Path, required=True)

    argv = sys.argv[1:]
    if not argv or argv[0] not in ('prepare', 'smoke-check', 'beam-compare', '-h', '--help'):
        argv = ['prepare', *argv]
    args = parser.parse_args(argv)
    if args.cmd == 'prepare':
        manifest = prepare(
            Path.cwd(),
            output_dir=getattr(args, 'output_dir', None),
            write_calibration=getattr(args, 'write_calibration', False),
            gres_1gpu=getattr(args, 'gres_1gpu', 'gpu:l40s:1'),
            gres_2gpu=getattr(args, 'gres_2gpu', 'gpu:l40s:2'),
            wall_minutes=getattr(args, 'wall_minutes', 45),
            submit=getattr(args, 'submit', False),
        )
        print(json.dumps(manifest, indent=2))
    elif args.cmd == 'smoke-check':
        run_smoke_check(args.config, args.run_dir, args.expected_gpus)
    elif args.cmd == 'beam-compare':
        run_beam_compare(args.config, args.output)


if __name__ == '__main__':
    main()
