# Training and inference handoff

Start with [architecture](architecture.md), [segmented training](segmented-training.md), [checkpoint evaluation](checkpoint-evaluation.md) and [fixed dose](fixed-dose.md). Run jobs from an immutable source snapshot through the portable Slurm launcher. Set site resources using the launcher environment variables documented in the README and keep outputs in ignored `training_results/`. Use the same device requirements throughout a continuation chain.

For matched training budgets, set identical `max_epochs`, `ntrain`, batch size and accumulation. Set time/convergence controls so they allow the target to finish, then verify completed epochs, train scenes and optimizer updates in checkpoint progress. `models/net_310.pt` is the zero-based epoch 310 weights snapshot. It represents 311 epochs. Use `checkpoints/latest.pt` for resume and the model bundle for portable inference.

Fixed exposure holds the incident amplitude and camera signal multiplier constant. Train an exposure ablation with identical initialization, scenes, optimizer updates and geometry. At evaluation, render both models under the same fixed scale and optionally under auto exposure. Beam panels normalized to each peak reveal shape. Shared-scale intensity and power audits quantify throughput.

The experiment replay scripts below expect the saved artifacts from the corresponding experiments and a single allocated CUDA GPU. They write to an explicitly supplied output directory. Their checkpoint and scene counts are specific to these studies.

- `python -m scripts.evaluate_matched_grid_snapshots --study STUDY_DIR --output OUT_DIR` runs the nine frozen Gaussian grid arms at epoch index 310 on 128 paired fresh scenes. Results contain pooled metrics and exploratory scene-bootstrap intervals.
- `python -m scripts.evaluate_dose_scene_match --fixed-run FIXED_RUN --auto-run AUTO_RUN --output OUT_DIR` compares the fixed-dose final checkpoint at 34,048 scenes with the historical auto exposure epoch-34 snapshot and phase TIFF at 33,600 scenes. Shared inference settings support a historical comparison. Training geometry, brightness and validation cadence differ.

## Active 6-run quantized study (`quantized_study_20261208_143000`)

- **Branch & snapshot:** `feature/antigravity-quantization-error` (`0e16850` frozen code snapshot at `/rsstu/users/a/agrinba/DeepDesign/deepdesign/dd_phase_optimization/training_results/quantized_study_20261208_143000/code`).
- **Study root & manifest:** `/rsstu/users/a/agrinba/DeepDesign/deepdesign/dd_phase_optimization/training_results/quantized_study_20261208_143000/study_manifest.json`
- **Audit command:** `/rsstu/users/a/agrinba/DeepDesign/deepdesign/bin/python -m scripts.slurm.study_status --study /rsstu/users/a/agrinba/DeepDesign/deepdesign/dd_phase_optimization/training_results/quantized_study_20261208_143000 --output /rsstu/users/a/agrinba/DeepDesign/deepdesign/dd_phase_optimization/training_results/quantized_study_20261208_143000/status_latest.json`
- **Runs & Slurm job IDs (`max_epochs: 100`, 2 GPUs/run, `1200` beads = `600` beads/GPU):**
  - `axicon_bce_dice` (`p_bme_gpu`, `gpu:l40s:2`, 1×16h): `2449584`
  - `gaussian_bce_dice` (`p_bme_gpu`, `gpu:l40s:2`, 1×16h): `2449723`
  - `axicon_two_sided` (`scavenger_gpu`, `gpu:h200:2`, 1×16h, `--requeue`): `2449714`
  - `gaussian_two_sided` (`scavenger_gpu`, `gpu:h200:2`, 1×8h, `--requeue`): `2450808` (requeued from failed `rtx_6000_pro` `sm_120`, which is unsupported by PyTorch 2.4.1)
  - `axicon_between_beads` (`short_gpu`, `gpu:l40s:2`, 4×2h `afterok`): `2450804..2450807`
  - `gaussian_between_beads` (`short_gpu`, `gpu:l40s:2`, 4×2h `afterok`): `2450809..2450812`

### Updated parameter rationale (for continuation & evaluation)
- **Optical & SLM physics (`1.15 µm` pitch + `H_pixel` + circular TV):** `slm_px: 1.15e-6` (`9.2 µm / 8` relay), `laser_beam_FWHC: 3.19e-4`, `lensless_prop_distance: 3.75e-3`, `bead_radius: 0.5` µm (`0.435 px`), `pixel_transfer_enabled: True` (`slm_carrier_period_px: 4.0`, verified DC power ratio `0.8079` vs `sinc^2(0.25) = 0.8106` in `2442627`), `tv_loss_weight: 0.01` with wrap-invariant circular TV (`1 - cos(Δφ)`), and split Adam LRs (`unet_learning_rate: 1.0e-3`, `slm_learning_rate: 5.0e-2`).
- **Fixed exposure (`0.900144`):** `camera_exposure_mode: fixed`, `fixed_exposure_scale: 0.900144` calibrated on 4 disjoint Gaussian scenes (`2442627`).
- **Bead count (`1200` total / `600` per GPU):** L40S VRAM probe `2445430` (`44.39 GiB` total) measured `600` beads/GPU at `37.87 GiB` reserved (`6.52 GiB` headroom), `675` max safe (`42.56 GiB`), and `700` OOM.
- **Volume & axial distribution (`[128, 256, 256]`, `gaussian_z_bead_dist: True`, `z_gaussian_sigma_divisor: 10`):**
  - Keeping `image_volume: [128, 256, 256]` preserves the `[31, 159, 256]` emitter safe box and avoids `expand_config` collapsing `Y` to `64` (`bead_vol_y = 5 px` at `Z = 128`) or expanding `bead_vol` area and halving 2D density (at `Z = 174`), while keeping `X = 256` (`294.4 µm`) large enough for `InstanceNorm2d` and `two_sided` propagation.
  - Measuring the 129-slice PSF stack (`1.15 µm/px`, `NA = 0.28`) showed single-bead peak drops `185×` by `46 µm` (`40 px`) and `487×` by `73.6 µm` (`64 px`). Setting `gaussian_z_bead_dist: True, z_gaussian_sigma_divisor: 10` (`σ = 29.3 µm`) puts `91.2%` of emitters inside `±50 µm` (`~20.1` in-focus `z=0` beads/frame and `~8.8` between-beads/frame vs `4.77` and `2.73` uniform) while retaining `~8.8%` (`~106` beads) in `50–147 µm` to penalize far sidelobes.
  - **Evaluation note:** Evaluate completed bundles on both the matched Gaussian-$z$ distribution and a uniform-$z$ slab (`[-100, 100] µm`) so gains are not overstated by the training prior.
- **Joint training & `two_sided` bounds:** `freeze_unet: False`, `convolve_psf_ground_truth: False`, `ntrain: 128`, `nvalid: 32`, `z_depth_list: [0]`, matched seeds `21/211/212`. For `two_sided`, `tissue_profile_x_um: [-120, -60, 0, 60, 120]` stays inside `[-147.2, +146.05] µm` (`X = 256`).
