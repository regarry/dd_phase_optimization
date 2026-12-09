"""Evaluate all 6 quantized-study runs and render an HTML report.

Includes:
- Detection metrics (Precision, Recall, F1) on fresh and saved validation scenes
- Training & validation loss curves (loss_history.png)
- Camera-only diagnostics (no expected-image panels)
- Learned quantized phase mask (phase_mask.png)
- Field at the FFT of the phase mask (phase_fft.png)
- Illumination beam profile & FOV widths (beam_profile.png, fov_widths.json)
"""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from data.datasets import SyntheticMicroscopeData
from models.wrappers import ParallelEndToEndModel
from physics.phase_io import quantize_phase
from scripts.evaluate_tissue_study import class_scores, confusion, inference_state_dict, initialize_cuda_metrics
from training.checkpoint import read_checkpoint
from utils.beam_metrics import lobe_width, power_interval


def evaluate_run(name, run_dir, out_dir, count=8):
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / 'checkpoints/latest.pt'
    state = read_checkpoint(ckpt_path)
    cfg = dict(state['config'])
    cfg['SpatialMulitWellLoss'] = False
    gpu_count = torch.cuda.device_count()
    initialize_cuda_metrics(torch.cuda, gpu_count)

    torch.set_num_threads(4)
    torch.manual_seed(20261209)
    np.random.seed(20261209)
    random.seed(20261209)

    model = ParallelEndToEndModel(cfg).eval()
    model.load_state_dict(inference_state_dict(state['model'], model.state_dict(), gpu_count), strict=True)
    raw_phase = state['raw_phase']
    phase = quantize_phase(raw_phase.to('cuda:0'), cfg.get('slm_bit_depth', 8))

    fresh = SyntheticMicroscopeData(count, cfg)
    cases = [('fresh', i, *fresh[i]) for i in range(count)]
    cases += [('saved_validation', i, *v) for i, v in enumerate(state['val_samples'][:count])]

    classes = 2 if cfg['num_classes'] == 1 else cfg['num_classes']
    matrices = {'fresh': np.zeros((classes, classes), dtype=np.int64),
                'saved_validation': np.zeros((classes, classes), dtype=np.int64)}
    sample_cam, sample_truth = None, None

    with torch.no_grad():
        for group, i, xyz, target in cases:
            seed = 20261209 + i + (1000 if group == 'saved_validation' else 0)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            xyz_t = torch.as_tensor(xyz).float()
            truth = np.asarray(target).squeeze().astype(np.int64)
            camera = model.physics(phase, xyz_t[None].to('cuda:0'))
            logits = model.unet(camera)
            if classes == 2:
                pred = (logits.sigmoid().squeeze() >= 0.5).cpu().numpy().astype(np.int64)
            else:
                pred = logits.softmax(1).squeeze(0).argmax(0).cpu().numpy().astype(np.int64)
            matrices[group] += confusion(truth, pred, classes)
            if group == 'fresh' and i == 0:
                sample_cam = camera.squeeze().cpu().numpy() * cfg['camera_max_adu']
                sample_truth = truth

        # 1. FFT of the quantized phase mask (transmittance exp(1j * phase))
        ta = torch.exp(1j * phase.to(torch.complex64))
        fft_field = torch.fft.fftshift(torch.fft.fft2(ta)).abs().cpu().numpy()
        # Also incident-weighted launch field FFT
        sim = model.physics.replicas[0]
        launch = sim.incident_gaussian.to('cuda:0') * ta
        fft_launch = torch.fft.fftshift(torch.fft.fft2(launch)).abs().cpu().numpy()

        # 2. Illumination beam profile across x in [-120, 120] um
        px_um = float(sim.px) * 1e6
        width = int(cfg['image_volume'][1])
        x_um = np.linspace(-width // 2 + 4, width // 2 - 4, 33) * px_um
        x_px = np.round(x_um / px_um).astype(np.int64)
        n = int(sim.N)
        z_um = (np.arange(n) - (n // 2 - 1)) * px_um
        z_sel = (z_um >= -150.0) & (z_um <= 150.0)
        z_axis = z_um[z_sel]
        field_4f = sim.sample_4f(phase)
        rows = []
        for xp in x_px.tolist():
            prop = sim.angular_spectrum_propagation(field_4f, int(xp), pad=True)
            prof = prop.abs().square().sum(dim=-2).squeeze().cpu().numpy()[z_sel]
            rows.append(prof)
        beam_2d = np.stack(rows)

    # Save plots
    # A. Training & validation loss
    train_l = np.asarray(state['train_losses'])
    val_l = np.asarray(state['val_losses'])
    epochs = np.arange(1, len(train_l) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_l, label='Training')
    ax.plot(epochs, val_l, label='Validation')
    ax.set(xlabel='Epoch', ylabel='Total Loss', title=f'{name} | {len(train_l)} epochs')
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / 'loss_history.png', dpi=150)
    plt.close(fig)

    # B. Learned phase mask
    phase_np = phase.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(phase_np, cmap='twilight', vmin=-np.pi, vmax=np.pi)
    ax.set_title(f'{name} | Quantized Phase (rad)')
    fig.colorbar(im, ax=ax, label='rad')
    fig.tight_layout()
    fig.savefig(out_dir / 'phase_mask.png', dpi=150)
    plt.close(fig)

    # C. Field at FFT of phase mask
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    im0 = axes[0].imshow(np.log10(fft_field + 1e-3), cmap='inferno')
    axes[0].set_title(f'{name} | log10|FFT(exp(i*phi))|')
    fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(np.log10(fft_launch + 1e-3), cmap='inferno')
    axes[1].set_title(f'{name} | log10|FFT(U0 * exp(i*phi))|')
    fig.colorbar(im1, ax=axes[1])
    fig.tight_layout()
    fig.savefig(out_dir / 'phase_fft.png', dpi=150)
    plt.close(fig)

    # D. Camera-only diagnostics (no expected image)
    pts = np.argwhere(sample_truth == 1)
    cy, cx = pts[0] if len(pts) else np.array(sample_cam.shape) // 2
    y0 = max(0, int(cy) - 24)
    x0 = max(0, int(cx) - 24)
    crop = sample_cam[y0:min(y0 + 49, sample_cam.shape[0]), x0:min(x0 + 49, sample_cam.shape[1])]
    hi = max(1.0, float(np.quantile(sample_cam, 0.998)))
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5))
    for ax, img, title in [(axes[0], sample_cam, 'Simulated Camera ADU (0–99.8th pct)'),
                           (axes[1], crop, 'Local Camera Crop')]:
        im = ax.imshow(img, cmap='gray', vmin=0, vmax=hi, aspect='equal')
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label='ADU')
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out_dir / 'camera_diagnostics.png', dpi=150)
    plt.close(fig)

    # E. Beam profile & FOV widths
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(
        beam_2d.T,
        aspect='auto',
        origin='lower',
        extent=[x_um[0], x_um[-1], z_axis[0], z_axis[-1]],
        cmap='inferno',
    )
    ax.set(xlabel='Propagation x (µm)', ylabel='Thickness z (µm)', title=f'{name} | Illumination Beam Profile')
    fig.colorbar(im, ax=ax, label='Intensity (a.u.)')
    fig.tight_layout()
    fig.savefig(out_dir / 'beam_profile.png', dpi=150)
    plt.close(fig)

    fov_rows = []
    for loc, idx in [('left edge', 0), ('center', len(x_um) // 2), ('right edge', len(x_um) - 1)]:
        row = beam_2d[idx]
        peak = int(row.argmax())
        interval = power_interval(z_axis, row)
        fov_rows.append(dict(
            location=loc,
            x_um=float(x_um[idx]),
            main_lobe_1e_um=lobe_width(z_axis, row, peak),
            peak_z_um=float(z_axis[peak]),
            optical_sectioning_63_um=interval['width_um'],
        ))
    (out_dir / 'fov_widths.json').write_text(json.dumps(fov_rows, indent=2) + '\n')

    scores = {k: class_scores(m) for k, m in matrices.items()}
    summary = dict(
        run=name,
        epochs=state['epoch'] + 1,
        train_hours=state.get('progress', {}).get('train_seconds', 0) / 3600.0,
        final_train_loss=float(train_l[-1]),
        final_val_loss=float(val_l[-1]),
        scores=scores,
        fov_widths=fov_rows,
    )
    (out_dir / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')

    del model, state, phase, sim, ta, launch, field_4f
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def render_html(report_dir, summaries):
    sections = []
    summary_rows = []
    for s in summaries:
        bead_fresh = s['scores']['fresh'][1]
        bead_val = s['scores']['saved_validation'][1]
        center_fov = next(r for r in s['fov_widths'] if r['location'] == 'center')
        f1_f = f"{bead_fresh['f1']:.3f}" if bead_fresh['f1'] is not None else 'N/A'
        f1_v = f"{bead_val['f1']:.3f}" if bead_val['f1'] is not None else 'N/A'
        os_c = f"{center_fov['optical_sectioning_63_um']:.2f}" if center_fov['optical_sectioning_63_um'] is not None else 'N/A'
        ml_c = f"{center_fov['main_lobe_1e_um']:.2f}" if center_fov['main_lobe_1e_um'] is not None else 'N/A'
        summary_rows.append(
            f"<tr><td>{s['run']}</td><td>{s['epochs']}</td><td>{s['train_hours']:.2f} h</td>"
            f"<td>{s['final_train_loss']:.4f} / {s['final_val_loss']:.4f}</td>"
            f"<td>{f1_f}</td><td>{f1_v}</td><td>{ml_c} µm</td><td>{os_c} µm</td></tr>"
        )
        fov_trs = ''.join(
            f"<tr><td>{r['location']}</td><td>{r['x_um']:.1f}</td>"
            f"<td>{r['main_lobe_1e_um']:.2f}</td><td>{r['optical_sectioning_63_um']:.2f}</td>"
            f"<td>{r['peak_z_um']:.1f}</td></tr>"
            for r in s['fov_widths']
        )
        name = s['run']
        sections.append(f'''<section>
<h2>{name}</h2>
<p><b>Epochs:</b> {s['epochs']} | <b>Train time:</b> {s['train_hours']:.2f} h |
<b>Fresh Bead F1:</b> {f1_f} (P={bead_fresh['precision'] or 0:.3f}, R={bead_fresh['recall'] or 0:.3f}) |
<b>Saved Val Bead F1:</b> {f1_v}</p>
<h3>Training &amp; Validation Loss</h3>
<img src="{name}/loss_history.png">
<h3>Learned Phase Mask &amp; Field at FFT of Phase Mask</h3>
<img src="{name}/phase_mask.png">
<img src="{name}/phase_fft.png">
<h3>Illumination Beam Profile &amp; FOV Widths</h3>
<img src="{name}/beam_profile.png">
<table><thead><tr><th>Location</th><th>x (µm)</th><th>Main lobe 1/e (µm)</th><th>OS 63% (µm)</th><th>Peak z (µm)</th></tr></thead><tbody>{fov_trs}</tbody></table>
<h3>Camera Diagnostics</h3>
<img src="{name}/camera_diagnostics.png">
</section>''')

    html = f'''<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Quantized Study Evaluation Report</title>
<style>
body{{max-width:1400px;margin:24px auto;font-family:Arial,sans-serif;line-height:1.4}}
table{{border-collapse:collapse;width:100%;margin-bottom:18px}}
th,td{{border:1px solid #999;padding:6px 8px;text-align:left}}
img{{display:block;max-width:100%;height:auto;margin:10px 0}}
section{{border-top:2px solid #ccc;padding-top:16px;margin-top:28px}}
</style></head><body>
<h1>Quantized Study Evaluation Report (100 Epochs, 6 Runs)</h1>
<p>Matched 1.15 µm pitch, pixel-transfer H_pixel, circular TV (0.01), calibrated fixed exposure (0.900144), Gaussian axial bead distribution (div=10), 1200 emitters (600/GPU). Expected-image panels excluded.</p>
<table>
<thead><tr><th>Run</th><th>Epochs</th><th>Train Time</th><th>Final Train/Val Loss</th><th>Fresh Bead F1</th><th>Val Bead F1</th><th>Center 1/e</th><th>Center OS63%</th></tr></thead>
<tbody>{''.join(summary_rows)}</tbody>
</table>
{''.join(sections)}
</body></html>'''
    (report_dir / 'index.html').write_text(html, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--count', type=int, default=8)
    args = p.parse_args()

    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Evaluation requires a Slurm GPU allocation')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.study / 'study_manifest.json').read_text())
    summaries = []
    for name, entry in manifest['runs'].items():
        summaries.append(evaluate_run(name, Path(entry['run_dir']), args.output / name, count=args.count))
    (args.output / 'all_metrics.json').write_text(json.dumps(summaries, indent=2) + '\n')
    render_html(args.output, summaries)
    print('EVALUATION_REPORT_COMPLETE', args.output / 'index.html', flush=True)


if __name__ == '__main__':
    main()
