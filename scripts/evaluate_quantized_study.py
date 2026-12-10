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
import tifffile
import torch

from data.datasets import SyntheticMicroscopeData
from models.wrappers import ParallelEndToEndModel
from physics.phase_io import quantize_phase
from scripts.evaluate_tissue_study import class_scores, confusion, inference_state_dict, initialize_cuda_metrics
from training.checkpoint import read_checkpoint
from utils.beam_metrics import lobe_width, power_interval


def _loss_details(raw_cfg):
    items = []
    if raw_cfg.get('ce_loss_weight', 0):
        if int(raw_cfg.get('num_classes', 1)) == 3:
            items.append(('CrossEntropyLoss (3-class)', raw_cfg['ce_loss_weight'], f"weights={raw_cfg.get('ce_class_weights')}"))
        else:
            items.append(('BCEWithLogitsLoss', raw_cfg['ce_loss_weight'], '1-class'))
    if raw_cfg.get('dice_loss_weight', 0):
        kind = 'MultiClassDiceLoss' if int(raw_cfg.get('num_classes', 1)) == 3 else 'BinaryDiceLoss'
        items.append((kind, raw_cfg['dice_loss_weight'], ''))
    if raw_cfg.get('tv_loss_weight', 0):
        items.append(('Circular TotalVariationLoss', raw_cfg['tv_loss_weight'], '1 - cos(dphi)'))
    if raw_cfg.get('tissue_spatial_loss_weight', 0):
        items.append((
            'TissueAwareProfileLoss (two_sided)',
            raw_cfg['tissue_spatial_loss_weight'],
            f"tissue_z={raw_cfg.get('tissue_z_bounds_um')} um, core_half={raw_cfg.get('tissue_core_halfwidth_um')} um, min_frac={raw_cfg.get('tissue_core_min_fraction')}, floor_w={raw_cfg.get('tissue_core_floor_weight')}",
        ))
    if raw_cfg.get('spatial_multi_well_loss_weight', 0):
        items.append(('DynamicSpatialWellLoss', raw_cfg['spatial_multi_well_loss_weight'], ''))
    if raw_cfg.get('mae_loss_weight', 0):
        items.append(('L1Loss', raw_cfg['mae_loss_weight'], ''))
    if raw_cfg.get('mse_loss_weight', 0):
        items.append(('MSELoss', raw_cfg['mse_loss_weight'], ''))
    return items


def evaluate_run(name, run_dir, out_dir, count=8):
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / 'checkpoints/latest.pt'
    state = read_checkpoint(ckpt_path)
    cfg = dict(state['config'])
    raw_cfg = dict(state['raw_config'])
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
    sample_cam, sample_truth, sample_prob, sample_pred, sample_xyz = None, None, None, None, None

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
                prob = logits.sigmoid().squeeze().cpu().numpy()
                pred = (prob >= 0.5).astype(np.int64)
            else:
                probs = logits.softmax(1).squeeze(0).cpu().numpy()
                prob = probs[1]
                pred = probs.argmax(0)
            matrices[group] += confusion(truth, pred, classes)
            if group == 'fresh' and i == 0:
                sample_cam = camera.squeeze().cpu().numpy() * cfg['camera_max_adu']
                sample_truth = truth
                sample_prob = prob
                sample_pred = pred
                sample_xyz = xyz_t.cpu().numpy()

        # 1. FFT intensity of the quantized phase mask (|FFT|^2) & Transfer Functions
        ta = torch.exp(1j * phase.to(torch.complex64))
        fft_int = torch.fft.fftshift(torch.fft.fft2(ta)).abs().square().cpu().numpy()
        sim = model.physics.replicas[0]
        launch = sim.incident_gaussian.to('cuda:0') * ta
        fft_launch_c = torch.fft.fftshift(torch.fft.fft2(launch))
        fft_launch_int = fft_launch_c.abs().square().cpu().numpy()

        # H_pixel and H_LP on the N x N grid
        ny, nx = phase.shape
        h_pix = torch.fft.fftshift(sim._build_fourier_pixel_transfer((ny, nx), device=phase.device)).abs().cpu().numpy()
        fx = torch.fft.fftshift(torch.fft.fftfreq(nx, d=sim.px, device='cuda:0'))
        fy = torch.fft.fftshift(torch.fft.fftfreq(ny, d=sim.px, device='cuda:0'))
        FX, FY = torch.meshgrid(fx, fy, indexing='xy')
        r_pinhole = float(cfg.get('lowpass_pinhole_radius_mm', 0)) * 1e-3
        f_max = (r_pinhole * sim.focal_length_3) / (sim.wavelength * sim.focal_length_2 * sim.focal_length_4)
        h_lp = (torch.sqrt(FX ** 2 + FY ** 2) <= f_max).float().cpu().numpy() if r_pinhole > 0 else np.ones_like(h_pix)
        h_comb = h_pix * h_lp
        fft_mod_int = (fft_launch_c.cpu().numpy() * h_comb)
        fft_mod_int = np.abs(fft_mod_int) ** 2

        # 2. Illumination beam profile & 2D (y, z) cross-sections every 5 um, 50 um beyond bead_volume on each end
        px_um = float(sim.px) * 1e6
        half_bead_um = float(cfg['bead_volume'][1]) * px_um / 2.0
        x_max_um = float(np.ceil((half_bead_um + 50.0) / 5.0) * 5.0)
        x_um = np.arange(-x_max_um, x_max_um + 0.1, 5.0)
        x_px = np.round(x_um / px_um).astype(np.int64)
        n = int(sim.N)
        z_um = (np.arange(n) - (n // 2 - 1)) * px_um
        z_sel = (z_um >= -150.0) & (z_um <= 150.0)
        z_axis = z_um[z_sel]
        y_sel = (z_um >= -150.0) & (z_um <= 150.0)
        field_4f = sim.sample_4f(phase)
        cs_dir = out_dir / 'cross_sections'
        cs_dir.mkdir(exist_ok=True)
        for old_tif in cs_dir.glob('*.tiff'):
            old_tif.unlink()
        rows = []
        cs_slices = []
        cs_targets_um = sorted({float(x_um[int(np.argmin(np.abs(x_um - t)))]) for t in (-x_max_um, -half_bead_um, 0.0, half_bead_um, x_max_um)})
        sample_targets = set(cs_targets_um)
        for idx_x, (target_x, xp) in enumerate(zip(x_um.tolist(), x_px.tolist())):
            prop = sim.angular_spectrum_propagation(field_4f, int(xp), pad=True)
            img_2d = prop.abs().square().squeeze().cpu().numpy()[np.ix_(y_sel, z_sel)].astype(np.float32)
            tifffile.imwrite(str(cs_dir / f'cs_{idx_x:03d}_x_{target_x:+06.1f}um.tiff'), img_2d)
            rows.append(img_2d.sum(axis=0))
            if target_x in sample_targets:
                cs_slices.append((target_x, img_2d))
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

    # C2. Pixel transfer (H_pixel) vs Low-pass filter (H_LP) vs Combined & Modified Fourier field
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, arr, title in [
        (axes[0, 0], h_pix, f'{name} | |H_pixel(fx, fy)|'),
        (axes[0, 1], h_lp, f'{name} | Low-Pass Filter H_LP (r={r_pinhole*1e3:.1f}mm)'),
        (axes[1, 0], h_comb, f'{name} | Combined |H_pixel * H_LP|'),
        (axes[1, 1], np.log10(fft_mod_int + 1e-6), f'{name} | log10|FFT(U0*exp(i*phi)) * H_pixel * H_LP|^2'),
    ]:
        im = ax.imshow(arr, cmap='inferno')
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / 'transfer_functions.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, arr, title in [
        (axes[0, 0], np.log10(fft_int + 1e-6), f'{name} | log10|FFT(exp(i*phi))|^2'),
        (axes[0, 1], fft_int, f'{name} | Linear |FFT(exp(i*phi))|^2'),
        (axes[1, 0], np.log10(fft_launch_int + 1e-6), f'{name} | log10|FFT(U0 * exp(i*phi))|^2'),
        (axes[1, 1], fft_launch_int, f'{name} | Linear |FFT(U0 * exp(i*phi))|^2'),
    ]:
        im = ax.imshow(arr, cmap='inferno')
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / 'phase_fft.png', dpi=150)
    plt.close(fig)

    # D. Detection performance panel: Camera + TP/FP/FN overlay, Ground Truth, Probabilities
    hi = max(1.0, float(np.quantile(sample_cam, 0.998)))
    tp_pts = np.argwhere((sample_truth == 1) & (sample_pred == 1))
    fp_pts = np.argwhere((sample_truth != 1) & (sample_pred == 1))
    fn_pts = np.argwhere((sample_truth == 1) & (sample_pred != 1))
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, sharey=True)
    axes[0].imshow(sample_cam, cmap='gray', vmin=0, vmax=hi, aspect='equal')
    if len(tp_pts):
        axes[0].scatter(tp_pts[:, 1], tp_pts[:, 0], s=28, facecolors='none', edgecolors='lime', linewidths=1.2, label=f'TP ({len(tp_pts)})')
    if len(fp_pts):
        axes[0].scatter(fp_pts[:, 1], fp_pts[:, 0], s=28, facecolors='none', edgecolors='magenta', linewidths=1.2, label=f'FP ({len(fp_pts)})')
    if len(fn_pts):
        axes[0].scatter(fn_pts[:, 1], fn_pts[:, 0], s=28, facecolors='none', edgecolors='red', linewidths=1.2, label=f'FN ({len(fn_pts)})')
    axes[0].set_title(f'{name} | Camera ADU + Detection Overlay')
    axes[0].legend(loc='upper right', fontsize=8, framealpha=0.8)
    axes[1].imshow((sample_truth == 1).astype(float), cmap='gray', vmin=0, vmax=1, aspect='equal')
    axes[1].set_title('Ground Truth (Bead Class = 1)')
    im_p = axes[2].imshow(sample_prob, cmap='viridis', vmin=0, vmax=1, aspect='equal')
    axes[2].set_title('Detection Probability (Bead Class)')
    fig.colorbar(im_p, ax=axes[2], fraction=0.02, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_dir / 'detection_panel.png', dpi=150)
    plt.close(fig)

    # E. Confusion matrix (fresh scenes)
    cm = matrices['fresh']
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    labels = ['Bg', 'Bead'] if classes == 2 else ['Bg', 'Bead', 'Between']
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
    ax.set(xticks=range(classes), yticks=range(classes), xticklabels=labels, yticklabels=labels,
           xlabel='Predicted', ylabel='True', title=f'{name} | Fresh Confusion Matrix')
    for r in range(classes):
        for c in range(classes):
            ax.text(c, r, f'{cm[r, c]}\n({cm_pct[r, c]:.1f}%)', ha='center', va='center',
                    color='white' if cm_pct[r, c] > 50 else 'black', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / 'confusion_matrix.png', dpi=150)
    plt.close(fig)

    # F. Beam profile, bead overlay, and static cross-sections
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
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

    # Bead locations overlaid on beam profile, color-coded by detection outcome
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.imshow(
        beam_2d.T,
        aspect='auto',
        origin='lower',
        extent=[x_um[0], x_um[-1], z_axis[0], z_axis[-1]],
        cmap='inferno',
    )
    bx_um = (sample_xyz[:, 0] - int(cfg['image_volume'][1]) / 2.0) * px_um
    bz_um = sample_xyz[:, 2] * px_um
    in_z = np.abs(sample_xyz[:, 2]) <= 150.0 / px_um
    in_focus = sample_xyz[:, 2] == 0
    oof = in_z & (~in_focus)
    ax.scatter(bx_um[oof], bz_um[oof], s=6, c='cyan', alpha=0.35, label='Out-of-focus')
    tp_b, fn_b = [], []
    for idx_b in np.where(in_focus)[0]:
        xi = int(round(sample_xyz[idx_b, 0]))
        yi = int(round(sample_xyz[idx_b, 1]))
        if 0 <= yi < sample_pred.shape[0] and 0 <= xi < sample_pred.shape[1] and sample_pred[yi, xi] == 1:
            tp_b.append(idx_b)
        else:
            fn_b.append(idx_b)
    if tp_b:
        ax.scatter(bx_um[tp_b], bz_um[tp_b], s=32, c='lime', edgecolors='black', linewidths=0.5, label=f'In-focus TP ({len(tp_b)})')
    if fn_b:
        ax.scatter(bx_um[fn_b], bz_um[fn_b], s=32, c='red', edgecolors='black', linewidths=0.5, label=f'In-focus FN ({len(fn_b)})')
    ax.set(xlabel='Propagation x (µm)', ylabel='Thickness z (µm)', xlim=(x_um[0], x_um[-1]), ylim=(z_axis[0], z_axis[-1]),
           title=f'{name} | Beam Profile + Bead Detection Overlay')
    ax.legend(loc='upper right', fontsize=8, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out_dir / 'beam_bead_overlay.png', dpi=150)
    plt.close(fig)

    # Static cross-sections along beam profile (1D) & 2D (y, z) cross-sections
    fig, ax = plt.subplots(figsize=(8, 4))
    for target_x in cs_targets_um:
        xi = int(np.argmin(np.abs(x_um - target_x)))
        prof = beam_2d[xi]
        ax.plot(z_axis, prof / max(float(prof.max()), 1e-12), label=f'x={x_um[xi]:.0f} µm')
    ax.set(xlabel='Thickness z (µm)', ylabel='Normalized Intensity', title=f'{name} | Static Beam Cross-Sections')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / 'beam_cross_sections.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(cs_slices), figsize=(15, 3.4), sharey=True)
    for ax, (x_actual, img_2d) in zip(axes, cs_slices):
        im = ax.imshow(img_2d, origin='lower', extent=[z_axis[0], z_axis[-1], z_axis[0], z_axis[-1]], cmap='inferno', aspect='equal')
        tag = 'outside' if abs(x_actual) > half_bead_um else ('center' if abs(x_actual) < 1.0 else 'inside')
        ax.set_title(f'x={x_actual:+.0f} µm ({tag})', fontsize=9)
        ax.set_xlabel('z (µm)')
    axes[0].set_ylabel('y (µm)')
    fig.suptitle(f'{name} | 2D (y, z) Beam Cross-Sections')
    fig.tight_layout()
    fig.savefig(out_dir / 'cross_sections_2d.png', dpi=150)
    plt.close(fig)

    # Spatial loss plot for two_sided
    has_spatial = bool(raw_cfg.get('tissue_spatial_loss_weight', 0) > 0)
    if has_spatial:
        fig, ax = plt.subplots(figsize=(8, 4))
        tlo, thi = raw_cfg['tissue_z_bounds_um']
        half = raw_cfg['tissue_core_halfwidth_um']
        ax.axvspan(tlo, thi, color='orange', alpha=0.12, label=f'Penalized tissue [{tlo}, {thi}] µm')
        ax.axvspan(-half, half, color='green', alpha=0.18, label=f'Core [±{half} µm]')
        for target_x in (-120.0, 0.0, 120.0):
            xi = int(np.argmin(np.abs(x_um - target_x)))
            prof = beam_2d[xi]
            ax.plot(z_axis, prof / max(float(prof.max()), 1e-12), label=f'x={x_um[xi]:.0f} µm')
        ax.set(xlabel='Thickness z (µm)', ylabel='Normalized Intensity',
               title=f'{name} | Spatial Loss Geometry (weight={raw_cfg["tissue_spatial_loss_weight"]})')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / 'spatial_loss_profile.png', dpi=150)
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
        losses=[dict(name=n, weight=w, details=d) for n, w, d in _loss_details(raw_cfg)],
        has_spatial=has_spatial,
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
        loss_trs = ''.join(
            f"<tr><td>{l['name']}</td><td>{l['weight']}</td><td>{l['details']}</td></tr>"
            for l in s['losses']
        )
        spatial_html = (
            f'<h3>Spatial Loss Profile</h3><img src="{name}/spatial_loss_profile.png">'
            if s.get('has_spatial') else ''
        )
        sections.append(f'''<section>
<h2>{name}</h2>
<p><b>Epochs:</b> {s['epochs']} | <b>Train time:</b> {s['train_hours']:.2f} h |
<b>Fresh Bead F1:</b> {f1_f} (P={bead_fresh['precision'] or 0:.3f}, R={bead_fresh['recall'] or 0:.3f}) |
<b>Saved Val Bead F1:</b> {f1_v}</p>
<h3>Loss Functions &amp; Relative Weights</h3>
<table><thead><tr><th>Loss Function</th><th>Weight</th><th>Configuration</th></tr></thead><tbody>{loss_trs}</tbody></table>
<h3>Training &amp; Validation Loss</h3>
<img src="{name}/loss_history.png">
<h3>Detection Performance (Sensor ADU + TP/FP/FN Overlay, Ground Truth, Probabilities &amp; Confusion Matrix)</h3>
<img src="{name}/detection_panel.png">
<img src="{name}/confusion_matrix.png">
<h3>Learned Phase Mask &amp; Field at FFT of Phase Mask</h3>
<img src="{name}/phase_mask.png">
<img src="{name}/phase_fft.png">
<img src="{name}/transfer_functions.png">
<h3>Illumination Beam Profile, Bead Overlay, Static Cross-Sections &amp; FOV Widths</h3>
<img src="{name}/beam_profile.png">
<img src="{name}/beam_bead_overlay.png">
<img src="{name}/beam_cross_sections.png">
<img src="{name}/cross_sections_2d.png">
{spatial_html}
<table><thead><tr><th>Location</th><th>x (µm)</th><th>Main lobe 1/e (µm)</th><th>OS 63% (µm)</th><th>Peak z (µm)</th></tr></thead><tbody>{fov_trs}</tbody></table>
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
