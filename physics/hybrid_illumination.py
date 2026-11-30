"""Batched/checkpointed illumination map & indexed emitter rendering."""

import torch
from torch.utils.checkpoint import checkpoint


def _launch_field(sim, phase_mask_upsampled):
    approach = sim.lens_approach
    if approach == "sample_4f":
        return sim.sample_4f(phase_mask_upsampled)
    if approach == "fourier_lens" or approach == "convolution":
        return sim.fourier_lens(phase_mask_upsampled)
    if approach == "lensless":
        return sim.lensless(phase_mask_upsampled)
    if approach == "4f":
        return sim.fourf(phase_mask_upsampled, sim.pad_4f)
    if approach == "4f_plus":
        return sim.fourfplus(phase_mask_upsampled)
    if approach == "lazy_4f":
        return sim.lazy_fourf(phase_mask_upsampled)
    if approach == "5f":
        return sim.fivef(phase_mask_upsampled)
    if approach == "9f":
        return sim.ninef(phase_mask_upsampled)
    if approach == "against_lens":
        return sim.against_lens(phase_mask_upsampled)
    raise ValueError(f"lens approach not supported: {approach}")


def compute_illumination_map(
    sim,
    phase_mask,
    x_indices,
    z_indices,
    *,
    chunk_size=16,
    checkpoint_chunks=True,
):
    """Compute dithered illumination intensity I(x, z) of shape [len(x_indices), len(z_indices)]."""
    if sim.lens_approach != "lazy_4f" and sim.phase_mask_upsample_factor > 1:
        phase_up = sim.expand_matrix_kron_torch(phase_mask, sim.phase_mask_upsample_factor)
    else:
        phase_up = phase_mask

    output_layer = _launch_field(sim, phase_up)
    z_idx_t = torch.as_tensor(z_indices, device=output_layer.device, dtype=torch.long) + (sim.N // 2 - 1)
    x_list = [int(x) for x in x_indices]

    rows = []
    for start in range(0, len(x_list), max(1, int(chunk_size))):
        chunk_x = x_list[start : start + max(1, int(chunk_size))]

        def run_chunk(field, xs=chunk_x):
            x_t = torch.tensor(xs, device=field.device, dtype=field.real.dtype)
            u1 = sim.angular_spectrum_propagation_batch(field, x_t, pad=True)
            # u1: [len(xs), 1, N, N]; sum |U|^2 over scan axis y (-2)
            intensity_xz = (u1.real * u1.real + u1.imag * u1.imag).sum(dim=-2).squeeze(1)
            return intensity_xz.index_select(-1, z_idx_t)

        if checkpoint_chunks and torch.is_grad_enabled() and output_layer.requires_grad:
            rows.append(checkpoint(run_chunk, output_layer, use_reentrant=False))
        else:
            rows.append(run_chunk(output_layer))

    return torch.cat(rows, dim=0)


def render_from_illumination_map(sim, illum_map, xyz, z_start):
    """Render emitter PSF images using a precomputed/physical [W_x, D_z] illumination map."""
    from physics.simulation import interpolate_defocus_psf

    n_batch, n_emitters = xyz.shape[0], xyz.shape[1]
    if xyz.shape[-1] not in (3, 4):
        raise ValueError("Emitter rows must be [x,y,z] or [x,y,z,relative_strength]")
    if xyz.shape[-1] == 4 and (not torch.isfinite(xyz[..., 3]).all() or (xyz[..., 3] < 0).any()):
        raise ValueError("Emitter strengths must be finite and nonnegative")

    if not sim.conv3d:
        imgs3d = torch.zeros(
            n_batch, sim.Nimgs, sim.image_volume_size_px[0], sim.image_volume_size_px[1],
            dtype=torch.float32, device=illum_map.device,
        )
    elif sim.Nimgs > 1:
        imgs3d = torch.zeros(
            n_batch, 1, sim.Nimgs, sim.image_volume_size_px[0], sim.image_volume_size_px[1],
            dtype=torch.float32, device=illum_map.device,
        )
    else:
        raise ValueError("Nimgs must be > 1 to use conv3d")

    r = sim.psf_keep_radius
    for i in range(n_batch):
        for j in range(n_emitters):
            x_ori, y, z = [int(v.item()) for v in xyz[i, j, :3]]
            intensity = illum_map[x_ori, z - z_start]
            strength = xyz[i, j, 3] if xyz.shape[-1] == 4 else 1.0
            photons = intensity * sim.illumination_scaling_factor * strength
            for l, focal_offset in enumerate(sim.z_depth_list):
                psf = interpolate_defocus_psf(sim.gpu_defocused_beads, abs(z - focal_offset))
                if not sim.conv3d:
                    imgs3d[i, l, y - r : y + r + 1, x_ori - r : x_ori + r + 1] += psf * photons
                else:
                    imgs3d[i, 0, l, x_ori - r : x_ori + r + 1, y - r : y + r + 1] += psf * photons
    return imgs3d
