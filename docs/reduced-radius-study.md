# Reduced-Radius & Reduced-Axicon Fixed-Exposure Study

Local log summary for agents and collaborators.
Full implementation plan: [implementation_plan.md](file:///home/regarry/.gemini/antigravity/brain/73b1d5ab-854f-4866-af6f-6ad4c27916b5/implementation_plan.md).

## Study Parameters
- **Optics (40% reduction)**: `lowpass_pinhole_radius_mm: 1.62` (from `2.7` mm), `bessel_half_cone_angle_degrees: 2.4` (from `4.0` deg), `laser_beam_FWHC: 0.0005` m.
- **Volume & FOV**: `image_volume: [128, 1100, 256]` (`bead_volume: [31, 1003, 256]`, 1,003 µm safe emitter span), symmetric `tissue_sample_z_bounds_um: [-100, 100]`.
- **Exposure**: `camera_exposure_mode: fixed` with `fixed_exposure_scale` calibrated on 4 scenes (`seed=2026112301`) during the smoke step.
- **Training budget**: 1,200 beads (`num_particles_range: [1200, 1201]`), 100 epochs (`early_stopping_patience: 200`), `ntrain: 128`, `nvalid: 32`, `batch_size: 1`, `accumulation_steps: 32`, focused Gaussian initialization (`initial_phase_mask: gaussian`, `gaussian_phase_mode: focused`), both SLM & U-Net trainable.
- **Three arms**:
  1. `between_beads_gaussian`: 3-class CE + Multiclass Dice, `ce_class_weights: [0.1, 1.0, 4.0]` (optimal from `frozen_gaussian_20261123` 128-scene evaluation).
  2. `bce_dice_gaussian`: 1-class BCE + Binary Dice.
  3. `two_sided_gaussian`: 1-class BCE + Binary Dice + two-sided tissue spatial loss (`tissue_spatial_loss_weight: 0.01`, `tissue_z_bounds_um: [-100, 100]`).

## Slurm Preparation & Submission
- `p_bme_gpu` (4-GPU cap): `two_sided_gaussian` (`l40s:2`) and `between_beads_gaussian` (`l40s:2`).
- `short_gpu`: `bce_dice_gaussian` (`l40s:2`, 6 chained 2-hour `afterok` segments via `training.segments`).
- Preparer: `scripts/slurm/prepare_reduced_radius_study.py` (`prepare-smoke`, `prepare-arms`, `submit`).
- Evaluation & Reporting: `scripts/slurm/queue_inference_slurm.py` (runs `RunProfilerInference.py` for static `beam_sections/*.tiff` + dithered views, `scripts/evaluate_tissue_study.py` for enlarged-bead overlays & `bead_xz_overlay.png`, `scripts/evaluate_fixed_dose.py`, and `scripts/render_fixed_dose_report.py`).

## Agent Execution Note & Active Jobs
- **For future agents**: When the user approves a training plan and says **"implement"** (or **"implement the plan"**), that means **execute the full plan including preparing and submitting the Slurm jobs**—do not stop after code/tests without submitting.
- **Active study root**: `training_results/reduced_radius_study`
  - `between_beads_gaussian`: Slurm job `2368422` (`p_bme_gpu`, 2× `l40s`)
  - `two_sided_gaussian`: Slurm job `2368429` (`p_bme_gpu`, 2× `l40s`)
  - `bce_dice_gaussian`: Slurm jobs `2368423`–`2368428` (`short_gpu`, 2× `l40s`, 6× 2h `afterok` chain)
