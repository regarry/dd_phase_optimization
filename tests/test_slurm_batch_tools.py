from pathlib import Path
import pytest

from scripts.slurm.prepare_batch_sweep import PLACEHOLDERS, prepare as prepare_sweep
from scripts.slurm.prepare_verification import prepare as prepare_verify
from scripts.slurm.site import directives, settings


def test_site_exclude_directive_and_validation(monkeypatch):
    monkeypatch.delenv('DD_SLURM_EXCLUDE', raising=False)
    assert settings()['exclude'] == ''
    assert '--exclude=' not in directives()

    monkeypatch.setenv('DD_SLURM_EXCLUDE', 'gpu19')
    assert '--exclude=gpu19' in directives()

    monkeypatch.setenv('DD_SLURM_EXCLUDE', 'gpu19\n#SBATCH --extra')
    with pytest.raises(ValueError, match='exclude'):
        directives()


def test_prepare_verification_renders_valid_1gpu_and_2gpu_scripts(tmp_path, monkeypatch):
    monkeypatch.setenv('DD_SLURM_ACCOUNT', 'lsmsmart_gpu')
    monkeypatch.setenv('DD_SLURM_PARTITION', 'gpu_partners')
    monkeypatch.setenv('DD_SLURM_SMOKE_QOS', 'short_gpu')
    monkeypatch.setenv('DD_SLURM_EXCLUDE', 'gpu19')

    out_dir = tmp_path / 'verify_out'
    manifest = prepare_verify(Path.cwd(), output_dir=out_dir, write_calibration=True, submit=False)
    s1 = Path(manifest['scripts']['verify_1gpu']).read_text(encoding='utf-8')
    s2 = Path(manifest['scripts']['verify_2gpu']).read_text(encoding='utf-8')

    assert '#SBATCH --account=lsmsmart_gpu' in s1
    assert '#SBATCH --partition=gpu_partners' in s1
    assert '#SBATCH --qos=short_gpu' in s1
    assert '#SBATCH --gres=gpu:l40s:1' in s1
    assert '#SBATCH --exclude=gpu19' in s1
    assert 'calibrate_fixed_exposure --config config.yaml' in s1
    assert '--write config.yaml batch_config.yaml' in s1
    assert 'pytest -q tests' in s1
    assert 'smoke-check' in s1 and 'beam-compare' in s1

    assert '#SBATCH --gres=gpu:l40s:2' in s2
    assert 'scripts.transfer_smoke' in s2
    assert 'smoke-check' in s2
    assert manifest['job_ids'] == {}


def test_prepare_batch_sweep_replaces_placeholders_without_modifying_template(tmp_path, monkeypatch):
    monkeypatch.setenv('DD_SLURM_ACCOUNT', 'lsmsmart_gpu')
    monkeypatch.setenv('DD_SLURM_PARTITION', 'gpu_partners')
    monkeypatch.setenv('DD_SLURM_QOS', 'short_gpu')
    monkeypatch.setenv('DD_SLURM_GRES', 'gpu:l40s:1')
    monkeypatch.setenv('DD_SLURM_EXCLUDE', 'gpu19')

    template_before = Path('batch_config.yaml').read_text(encoding='utf-8')
    sweep_dir = tmp_path / 'sweep'
    manifest = prepare_sweep(
        Path.cwd(),
        config_path='batch_config.yaml',
        output_dir=sweep_dir,
        masks=('gaussian',),
        num_classes=(1,),
        ce_weights=(1.0,),
        dice_weights=(1.0,),
        mae_weights=(0.0,),
        mse_weights=(0.0,),
        sll_weights=(0.0,),
        side_lobe_radii=(5,),
        submit=False,
    )
    assert manifest['dry_run'] is True
    assert len(manifest['runs']) == 1
    entry = next(iter(manifest['runs'].values()))
    rendered_cfg = Path(entry['config']).read_text(encoding='utf-8')
    for token in PLACEHOLDERS:
        assert token not in rendered_cfg
    sbatch_text = Path(entry['script']).read_text(encoding='utf-8')
    assert '#SBATCH --exclude=gpu19' in sbatch_text
    assert 'training.training' in sbatch_text
    assert Path('batch_config.yaml').read_text(encoding='utf-8') == template_before


def test_probe_max_beads_search_and_script(tmp_path):
    from scripts.slurm.probe_max_beads import prepare_job, search_capacity

    def fake_runner(limit):
        def _run(n):
            if n <= limit:
                return dict(num_beads=n, ok=True, oom=False, peak_allocated_gb=n * 0.02, peak_reserved_gb=n * 0.025, total_gpu_gb=45.0)
            return dict(num_beads=n, ok=False, oom=True, error='CUDA out of memory')
        return _run

    summary = search_capacity('batch_config.yaml', tmp_path / 'up', start=600, step=200, precision=25, max_beads=2000, runner=fake_runner(1130))
    assert 1105 <= summary['max_safe_beads'] <= 1130
    assert summary['first_oom_beads'] > summary['max_safe_beads']

    down = search_capacity('batch_config.yaml', tmp_path / 'down', start=600, step=200, precision=25, max_beads=2000, runner=fake_runner(350))
    assert 325 <= down['max_safe_beads'] <= 350

    manifest = prepare_job(Path.cwd(), config_path='batch_config.yaml', output_dir=tmp_path / 'job', submit=False)
    script = Path(manifest['script']).read_text(encoding='utf-8')
    assert '#SBATCH --gres=gpu:l40s:1' in script
    assert 'scripts.slurm.probe_max_beads search' in script


def test_prepare_quantized_study_dry_run_and_configs(tmp_path):
    import yaml
    from data.io import expand_config
    from scripts.slurm.prepare_quantized_study import prepare

    out = tmp_path / 'study'
    manifest = prepare(Path.cwd(), output_dir=out, config_path='batch_config.yaml', submit=False)
    assert manifest['dry_run'] is True
    assert set(manifest['runs']) == {
        'axicon_bce_dice',
        'gaussian_bce_dice',
        'axicon_two_sided',
        'gaussian_two_sided',
        'axicon_between_beads',
        'gaussian_between_beads',
    }
    assert (out / 'verify_source.py').is_file()
    for name, entry in manifest['runs'].items():
        run_dir = Path(entry['run_dir'])
        raw = yaml.safe_load((run_dir / 'input.yaml').read_text(encoding='utf-8'))
        assert raw['freeze_unet'] is False
        assert raw['convolve_psf_ground_truth'] is False
        assert raw['ntrain'] == 128 and raw['nvalid'] == 32
        assert raw['z_depth_list'] == [0]
        assert raw['num_particles_range'] == [1200, 1201]
        assert raw['image_volume'] == [128, 1024, 256]
        assert raw['gaussian_z_bead_dist'] is True
        assert raw['z_gaussian_sigma_divisor'] == 10
        assert raw['max_epochs'] == 100
        expanded = expand_config(dict(raw), str(tmp_path / ('exp_' + name)))
        assert expanded['image_volume'] == [128, 1024, 256]
        if 'two_sided' in name:
            assert raw['tissue_spatial_loss_weight'] == 0.01
            assert raw['tissue_profile_x_um'] == [-400, -200, 0, 200, 400]
        if 'between_beads' in name:
            assert raw['num_classes'] == 3
        else:
            assert raw['num_classes'] == 1
        assert entry['job_ids'] == []
        sbatch_text = Path(entry['scripts'][0]).read_text(encoding='utf-8')
        assert 'training.segments run' in sbatch_text
