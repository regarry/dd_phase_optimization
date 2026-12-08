import copy
import numpy as np
import pytest
import scipy.io as sio
import torch
import yaml

from data.io import expand_config
from data.psf_gen import generate_bead_defocus_stack
from physics.simulation import OpticsSimulation, TotalVariationLoss
from training.training import build_optimizer


def _small_sim_config(**overrides):
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    cfg.update(
        phase_mask_pixel_size=32,
        phase_mask_upsample_factor=1,
        image_volume=[16, 32, 8],
        z_depth_list=[0],
        pixel_transfer_enabled=True,
        slm_pixel_fill_factor=1.0,
        slm_carrier_period_px=4.0,
        slm_carrier_axis='x',
        slm_pixel_normalize_dc=False,
        slm_crosstalk_sigma_um=0.0,
    )
    cfg.update(overrides)
    return cfg


def test_expand_config_pitch_bead_radius_px_and_upsample_guard(tmp_path):
    raw = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    expanded = expand_config(copy.deepcopy(raw), str(tmp_path))
    assert expanded['px'] == pytest.approx(1.15e-6)
    assert expanded['bead_radius_px'] == pytest.approx(0.5 / 1.15)

    bad = copy.deepcopy(raw)
    bad['phase_mask_upsample_factor'] = 2
    bad['pixel_transfer_enabled'] = True
    with pytest.raises(ValueError, match='phase_mask_upsample_factor == 1'):
        expand_config(bad, str(tmp_path))


def test_bead_defocus_stack_uses_micrometers_and_distinguishes_radii(tmp_path):
    psf = np.zeros((1, 21, 21), dtype=np.float64)
    psf[0, 10, 10] = 1.0
    profiles = []
    for radius_um in (0.5, 1.0, 1.5):
        run_dir = tmp_path / f'r_{radius_um}'
        run_dir.mkdir()
        cfg = {
            'psf_width_pixels': 21,
            'bead_radius': radius_um,
            'px': 1.15e-6,
            'bead_intensity': 1.0,
            'supersample_factor': 3,
            'defocused_beads_filename': 'defocused_beads.mat',
        }
        out = generate_bead_defocus_stack(cfg, str(run_dir), setup_defocus_psf=psf)[0]
        profiles.append(out / out.max())
        loaded = sio.loadmat(run_dir / 'defocused_beads.mat')['defocus_beads'][0]
        np.testing.assert_allclose(loaded / loaded.max(), out / out.max())

    assert not np.allclose(profiles[0], profiles[1])
    assert not np.allclose(profiles[1], profiles[2])
    assert profiles[0].sum() < profiles[1].sum() < profiles[2].sum()


def _make_optics_sim(tmp_path, **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = expand_config(_small_sim_config(**overrides), str(tmp_path))
    dummy = np.ones((1, cfg['psf_width_pixels'], cfg['psf_width_pixels']), dtype=np.float32)
    sio.savemat(tmp_path / cfg['defocused_beads_filename'], {'defocus_beads': dummy})
    return OpticsSimulation(cfg, 'cpu')


def test_fourier_pixel_transfer_dc_normalization_asymmetry_and_gradients(tmp_path):
    sim_raw = _make_optics_sim(tmp_path / 'raw', slm_pixel_normalize_dc=False)
    h_raw = sim_raw._build_fourier_pixel_transfer((2 * sim_raw.N, 2 * sim_raw.N))
    assert float(h_raw[0, 0] ** 2) == pytest.approx(float(np.sinc(0.25) ** 2), rel=1e-5)

    # Adding side (+fx) falls further from carrier main lobe than subtracting side (-fx).
    assert float(h_raw[0, 2].abs()) < float(h_raw[0, -2].abs())

    sim_norm = _make_optics_sim(tmp_path / 'norm', slm_pixel_normalize_dc=True)
    h_norm = sim_norm._build_fourier_pixel_transfer((2 * sim_norm.N, 2 * sim_norm.N))
    assert float(h_norm[0, 0]) == pytest.approx(1.0, rel=1e-5)

    phase = torch.nn.Parameter(torch.zeros((sim_raw.N, sim_raw.N), dtype=torch.float32))
    field = sim_raw.sample_4f(phase)
    loss = field.abs().square().sum()
    loss.backward()
    assert phase.grad is not None
    assert torch.isfinite(phase.grad).all() and float(phase.grad.abs().max()) > 0.0


def test_pixel_transfer_disabled_legacy_compat_and_new_instance(tmp_path):
    sim_off = _make_optics_sim(tmp_path, pixel_transfer_enabled=False)
    assert 'h_pixel_padded' not in sim_off.state_dict()

    sim_new = OpticsSimulation.__new__(OpticsSimulation)
    torch.nn.Module.__init__(sim_new)
    sim_new.N = 8
    sim_new.px = 1e-6
    sim_new.wavelength = 561e-9
    sim_new.refractive_index = 1.0
    sim_new.k = 2 * np.pi / 561e-9
    sim_new.device = 'cpu'
    sim_new.gamma_padded = sim_new._generate_gamma((16, 16))
    sim_new.gamma_unpadded = sim_new._generate_gamma((8, 8))
    sim_new.check_sampling_limit = lambda *a, **kw: None
    field = torch.ones(1, 1, 8, 8, dtype=torch.complex64)
    out = sim_new.angular_spectrum_propagation(field, 10.0, apply_pixel_transfer=True)
    assert out.shape == field.shape and torch.isfinite(out.real).all()


def test_circular_tv_is_wrap_invariant_and_penalizes_noise():
    torch.manual_seed(0)
    tv = TotalVariationLoss(weight=1.0, circular=True)
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(0).expand(32, 32)
    smooth = (0.5 * x).clone().requires_grad_(True)
    wrapped = (0.5 * x + 2.0 * np.pi * (x > 0).float()).clone().requires_grad_(True)

    loss_smooth = tv(smooth)
    loss_wrapped = tv(wrapped)
    torch.testing.assert_close(loss_smooth, loss_wrapped, rtol=1e-5, atol=1e-6)

    loss_smooth.backward()
    assert torch.isfinite(smooth.grad).all() and float(smooth.grad.abs().max()) > 0.0

    noisy = torch.rand(32, 32) * (2.0 * np.pi)
    assert float(tv(noisy)) > float(loss_smooth)


def test_build_optimizer_split_groups_freeze_and_fallback():
    model = torch.nn.Conv2d(1, 1, 1)
    mask = torch.nn.Parameter(torch.zeros(4, 4))

    opt = build_optimizer(
        model,
        mask,
        {'initial_learning_rate': 0.1, 'unet_learning_rate': 1e-3, 'slm_learning_rate': 5e-2, 'freeze_slm': False},
    )
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]['lr'] == pytest.approx(1e-3)
    assert opt.param_groups[1]['lr'] == pytest.approx(5e-2)

    opt_frozen = build_optimizer(
        model,
        mask,
        {'initial_learning_rate': 0.1, 'unet_learning_rate': 1e-3, 'slm_learning_rate': 5e-2, 'freeze_slm': True},
    )
    assert len(opt_frozen.param_groups) == 1
    assert opt_frozen.param_groups[0]['lr'] == pytest.approx(1e-3)

    opt_fallback = build_optimizer(
        model,
        mask,
        {'initial_learning_rate': 0.02, 'unet_learning_rate': None},
    )
    assert len(opt_fallback.param_groups) == 2
    assert opt_fallback.param_groups[0]['lr'] == pytest.approx(0.02)
    assert opt_fallback.param_groups[1]['lr'] == pytest.approx(0.02)
