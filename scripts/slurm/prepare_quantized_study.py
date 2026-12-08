"""Prepare and optionally submit the 6-run, 100-epoch quantized training study."""
import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import yaml

from scripts.slurm.prepare_batch_sweep import render_batch_yaml
from scripts.slurm.site import directives, load_local_env, module_setup, settings
from training.tissue_loss import validate_tissue_config

DEFAULT_SCHEDULE = {
    'axicon_bce_dice': {'qos': 'p_bme_gpu', 'gpu': 'l40s', 'count': 2, 'segments': 1, 'wall': '16:00:00'},
    'gaussian_bce_dice': {'qos': 'p_bme_gpu', 'gpu': 'l40s', 'count': 2, 'segments': 1, 'wall': '16:00:00'},
    'axicon_two_sided': {'qos': 'scavenger_gpu', 'gpu': 'h200', 'count': 2, 'segments': 1, 'wall': '16:00:00'},
    'gaussian_two_sided': {'qos': 'short_gpu', 'gpu': 'rtx_6000_pro', 'count': 2, 'segments': 8, 'wall': '02:00:00'},
    'axicon_between_beads': {'qos': 'short_gpu', 'gpu': 'rtx_6000_pro', 'count': 2, 'segments': 8, 'wall': '02:00:00'},
    'gaussian_between_beads': {'qos': 'short_gpu', 'gpu': 'rtx_6000_pro', 'count': 2, 'segments': 8, 'wall': '02:00:00'},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_wall_seconds(wall):
    days, clock = wall.split('-', 1) if '-' in wall else ('0', wall)
    parts = list(map(int, clock.split(':')))
    if len(parts) != 3 or any(v < 0 for v in parts) or parts[1] >= 60 or parts[2] >= 60:
        raise ValueError(f'Invalid wall time {wall!r}; expected [D-]HH:MM:SS')
    return int(days) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def build_run_configs(base_template_text):
    rendered = render_batch_yaml(
        base_template_text,
        phase_mask='gaussian',
        num_classes=1,
        ce_weight=1.0,
        dice_weight=1.0,
        mae_weight=0.0,
        mse_weight=0.0,
        sll_weight=0.0,
        side_lobe_radius=5,
    )
    common = yaml.safe_load(rendered)
    common.update(
        num_particles_range=[1200, 1201],
        image_volume=[128, 256, 256],
        gaussian_z_bead_dist=True,
        z_gaussian_mu=0.0,
        z_gaussian_sigma_divisor=10,
        ntrain=128,
        nvalid=32,
        batch_size=1,
        accumulation_steps=32,
        max_epochs=100,
        save_epoch_interval=5,
        early_stopping_patience=200,
        early_stopping_min_delta=0.001,
        freeze_unet=False,
        freeze_slm=False,
        convolve_psf_ground_truth=False,
        z_depth_list=[0],
        resume_checkpoint=None,
        resume_reset_early_stopping=False,
        random_seed=21,
        training_seed=211,
        validation_seed=212,
        ce_loss_weight=1.0,
        dice_loss_weight=1.0,
        mae_loss_weight=0.0,
        mse_loss_weight=0.0,
        spatial_multi_well_loss_weight=0.0,
        tv_loss_weight=0.01,
        gaussian_phase_mode='focused',
    )
    for key in list(common):
        if key.startswith('tissue_'):
            common.pop(key)

    configs = {}
    for init in ('axicon', 'gaussian'):
        for loss_name in ('bce_dice', 'two_sided', 'between_beads'):
            name = f'{init}_{loss_name}'
            raw = copy.deepcopy(common)
            raw['initial_phase_mask'] = init
            if loss_name == 'bce_dice':
                raw.update(num_classes=1, tissue_spatial_loss_weight=0.0)
            elif loss_name == 'two_sided':
                raw.update(
                    num_classes=1,
                    tissue_spatial_loss_weight=0.01,
                    tissue_z_bounds_um=[-100, 100],
                    tissue_profile_z_bounds_um=[-150, 150],
                    tissue_profile_x_um=[-120, -60, 0, 60, 120],
                    tissue_core_halfwidth_um=5,
                    tissue_core_min_fraction=0.8,
                    tissue_core_floor_weight=10,
                    tissue_core_uniformity_weight=0,
                )
            else:
                raw.update(
                    num_classes=3,
                    ce_class_weights=[0.1, 1.0, 2.0],
                    tissue_spatial_loss_weight=0.0,
                )
            validate_tissue_config(raw)
            configs[name] = raw
    return configs


def freeze_code_snapshot(checkout, root):
    code = root / 'code'
    code.mkdir(parents=True, exist_ok=False)
    files = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
        cwd=checkout,
    ).decode().split('\0')
    checks = {}
    for name in files:
        if not name:
            continue
        source = checkout / name
        if not source.is_file():
            continue
        target = code / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        target.chmod(0o444)
        checks[name] = sha256(target)
    (root / 'source_checksums.json').write_text(json.dumps(checks, indent=2) + '\n', encoding='utf-8')
    (root / 'source_checksums.json').chmod(0o444)
    (root / 'verify_source.py').write_text(
        '''import hashlib, json
from pathlib import Path

root = Path(__file__).resolve().parent
checks = json.loads((root / 'source_checksums.json').read_text())
for rel, expected in checks.items():
    if hashlib.sha256((root / 'code' / rel).read_bytes()).hexdigest() != expected:
        raise RuntimeError('Frozen source file changed: ' + rel)
print('Verified frozen source snapshot:', len(checks), 'files.', flush=True)
''',
        encoding='utf-8',
    )
    (root / 'verify_source.py').chmod(0o444)
    return code


def prepare(checkout, output_dir=None, config_path='batch_config.yaml', schedule=None, submit=False):
    checkout = Path(checkout).resolve()
    load_local_env(checkout / '.env')
    site = settings()
    python = site['python']
    mods = module_setup()
    template_path = Path(config_path)
    if not template_path.is_absolute():
        template_path = checkout / template_path
    configs = build_run_configs(template_path.read_text(encoding='utf-8'))
    schedule = copy.deepcopy(schedule or DEFAULT_SCHEDULE)
    if set(schedule) != set(configs):
        raise ValueError('Schedule must define assignments for all 6 study runs')

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    root = Path(output_dir).resolve() if output_dir else (checkout / 'training_results' / f'quantized_study_{stamp}')
    root.mkdir(parents=True, exist_ok=False)
    code = freeze_code_snapshot(checkout, root)

    runs = {}
    q = shlex.quote
    for name, raw in configs.items():
        assign = schedule[name]
        qos = assign['qos']
        gpu = assign['gpu']
        count = int(assign['count'])
        segments = int(assign['segments'])
        wall = assign['wall']
        wall_seconds = parse_wall_seconds(wall)
        if not 1 <= segments <= 32:
            raise ValueError('segment_limit must be in [1, 32]')
        if wall_seconds <= 1800:
            raise ValueError('Segment wall time must exceed 30 minutes')

        run = root / 'runs' / name
        run.mkdir(parents=True, exist_ok=False)
        input_path = run / 'input.yaml'
        input_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
        input_path.chmod(0o444)

        plan = dict(
            segment_limit=segments,
            config_sha256=sha256(input_path),
            expected_gpu_count=count,
            source_snapshot=str(code),
            requested_gpu_type=gpu,
            maximum_preemptions=3,
        )
        plan_path = run / 'segment_plan.json'
        plan_path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
        plan_path.chmod(0o444)

        header = directives(qos=qos, gres=f'gpu:{gpu}:{count}')
        scripts = []
        active_wall = wall_seconds - 300
        for index in range(1, segments + 1):
            script_path = run / f'segment_{index:02d}.sbatch'
            requeue_line = '#SBATCH --requeue\n' if qos == 'scavenger_gpu' else ''
            script = f'''#!/bin/bash
#SBATCH --job-name=ddq_{name[:18]}_{index:02d}
{header}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time={wall}
{requeue_line}#SBATCH --output={run}/segment_{index:02d}.%j.out
#SBATCH --error={run}/segment_{index:02d}.%j.err
set -euo pipefail
{mods}
export PYTHONPATH={q(str(code))}
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLCONFIGDIR={q(str(run / 'cache/mpl'))}
export XDG_CACHE_HOME={q(str(run / 'cache/xdg'))}
export TORCH_HOME={q(str(run / 'cache/torch'))}
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME/torch/kernels" "$TORCH_HOME"
cd {q(str(code))}
source ./scripts/slurm/worker_runtime.sh
hostname
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
{q(python)} {q(str(root / 'verify_source.py'))}
{q(python)} -m utils.worker_preflight --report {q(str(run / f'preflight_{index:02d}.json'))}
{q(python)} -u -m training.segments run --run-dir {q(str(run))} --segment-index {index} --segment-limit {segments} --wall-seconds {active_wall} --margin-seconds 900
'''
            script_path.write_text(script, encoding='utf-8')
            subprocess.run(['bash', '-n', str(script_path)], check=True)
            script_path.chmod(0o444)
            scripts.append(str(script_path))

        runs[name] = dict(
            run_dir=str(run),
            scripts=scripts,
            job_ids=[],
            resources=assign,
            config_sha256=sha256(input_path),
            max_epochs=100,
        )

    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=checkout, text=True).strip()
    manifest = dict(
        root=str(root),
        checkout=str(checkout),
        source_commit=commit,
        source_snapshot=str(code),
        dry_run=not submit,
        shared_settings=dict(
            num_particles_range=[1200, 1201],
            image_volume=[128, 256, 256],
            gaussian_z_bead_dist=True,
            z_gaussian_sigma_divisor=10,
            ntrain=128,
            nvalid=32,
            batch_size=1,
            accumulation_steps=32,
            max_epochs=100,
            z_depth_list=[0],
            freeze_unet=False,
            freeze_slm=False,
            convolve_psf_ground_truth=False,
            pixel_transfer_enabled=True,
            tv_loss_weight=0.01,
            fixed_exposure_scale=0.900144,
        ),
        runs=runs,
    )
    manifest_path = root / 'study_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    if submit:
        manifest = submit_study(root)
    return manifest


def submit_study(root):
    root = Path(root).resolve()
    manifest_path = root / 'study_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['dry_run'] = False
    for name, run in manifest['runs'].items():
        predecessor = run['job_ids'][-1] if run['job_ids'] else None
        for script in run['scripts'][len(run['job_ids']):]:
            cmd = ['sbatch', '--parsable']
            if predecessor is not None:
                cmd.extend(['--kill-on-invalid-dep=yes', f'--dependency=afterok:{predecessor}'])
            cmd.append(script)
            resp = subprocess.check_output(cmd, text=True).strip()
            job_id = int(resp.split(';')[0])
            run['job_ids'].append(job_id)
            predecessor = job_id
            tmp = manifest_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
            tmp.replace(manifest_path)
            print(name, job_id, flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd')

    p_prep = sub.add_parser('prepare')
    p_prep.add_argument('--output-dir', type=Path, default=None)
    p_prep.add_argument('--config', default='batch_config.yaml')
    p_prep.add_argument('--submit', action='store_true')

    p_sub = sub.add_parser('submit')
    p_sub.add_argument('--root', type=Path, required=True)

    argv = sys.argv[1:]
    if not argv or argv[0] not in ('prepare', 'submit', '-h', '--help'):
        argv = ['prepare', *argv]
    args = parser.parse_args(argv)
    if args.cmd == 'prepare':
        manifest = prepare(Path.cwd(), output_dir=args.output_dir, config_path=args.config, submit=args.submit)
        print(json.dumps(manifest, indent=2))
    else:
        manifest = submit_study(args.root)
        print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
