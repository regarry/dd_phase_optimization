"""Calibrate 1x fixed_exposure_scale from 4 seeded focused-Gaussian scenes."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import re
import tempfile

import numpy as np
import torch

from data.datasets import SyntheticMicroscopeData
from data.io import expand_config, load_config
from data.preprocessing import generate_bead_templates
from physics.masks import get_initial_phase_mask
from physics.phase_io import quantize_phase
from physics.simulation import OpticsSimulation


def calibrate_scale(raw_config, device=None, num_scenes=4, seed=2026112301):
    if device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    with tempfile.TemporaryDirectory() as tmpdir:
        base = copy.deepcopy(raw_config)
        base.update(
            num_classes=1,
            z_depth_list=[0],
            SpatialMulitWellLoss=False,
            spatial_multi_well_loss_weight=0.0,
            tissue_spatial_loss_weight=0.0,
            camera_exposure_mode='auto_percentile',
        )
        cfg = expand_config(base, tmpdir)
        generate_bead_templates(cfg, tmpdir)
        sim = OpticsSimulation(cfg, device).eval()
        gaussian_cfg = dict(cfg, initial_phase_mask='gaussian', gaussian_phase_mode='focused')
        gaussian = quantize_phase(
            torch.from_numpy(get_initial_phase_mask(gaussian_cfg)).float().to(device),
            cfg.get('slm_bit_depth', 8),
        )
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        ds = SyntheticMicroscopeData(num_scenes, cfg)
        with torch.no_grad():
            calib = torch.cat([sim(gaussian, ds[i][0][None].to(device)) for i in range(num_scenes)], dim=0)
        robust = float(torch.quantile(calib.flatten(), cfg['robust_max_percentile']))
        if robust <= 0.0:
            raise RuntimeError('Calibration percentile intensity must be positive')
        scale = float(
            (cfg['camera_max_adu'] / cfg['camera_gain'])
            * cfg['target_saturation_ratio']
            / (robust + cfg['epsilon'])
        )
    return dict(
        fixed_exposure_scale=scale,
        robust_percentile_signal=robust,
        seed=seed,
        num_scenes=num_scenes,
        device=device,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),
    )


def update_yaml_scale(path, scale):
    text = Path(path).read_text(encoding='utf-8')
    updated, count = re.subn(
        r'(?m)^fixed_exposure_scale:\s*.*$',
        f'fixed_exposure_scale: {scale:.8g} # Calibrated 1x focused-Gaussian scale',
        text,
    )
    if count != 1:
        raise ValueError(f'Expected 1 fixed_exposure_scale line in {path}, found {count}')
    Path(path).write_text(updated, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--write', nargs='*', type=Path, default=[])
    parser.add_argument('--output-json', type=Path, default=None)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    raw = load_config(str(args.config))
    result = calibrate_scale(raw, device=args.device)
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + '\n', encoding='utf-8')
    for target in args.write:
        update_yaml_scale(target, result['fixed_exposure_scale'])


if __name__ == '__main__':
    main()
