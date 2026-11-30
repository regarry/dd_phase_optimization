import os
import sys
import time
# Add the parent directory to sys.path so we can import 'data', 'models', etc.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import numpy as np
import torch
import random
import pickle
import torch.nn as nn
import torch.optim as optim
from torch.optim import Adam
from torch.utils.data import DataLoader
from datetime import datetime
from skimage import io
import torch.nn.functional as F

# --- Local Imports ---
from data.io import expand_config, load_config, makedirs, save_png, savePhaseMask, save_normalized_png
from data.datasets import SyntheticMicroscopeData, ValidationDataset
from models.wrappers import ParallelEndToEndModel
from data.preprocessing import generate_bead_templates
from utils.debug import MemorySnapshot, print_all_gpu_stats
from physics.masks import get_initial_phase_mask
from physics.simulation import TotalVariationLoss
from physics.phase_io import quantize_phase, save_codes, levels
from training.checkpoint import read_checkpoint, resume_config, restore_checkpoint, save_checkpoint
from training.runtime import TrainingRuntime, atomic_json
from training.seeds import isolated_seed, seed_all
from training.tissue_loss import TissueAwareProfileLoss, validate_tissue_config
import yaml
import copy

def compute_total_loss(outputs, targets, physical_slm_phase, config, loss_funcs, column_sums=None):
    """
    Robust multi-loss computer sharing the 'ce_loss' key for both 1-class and 3-class setups.
    Outputs: Raw U-Net logits shape (Batch, Num_Classes, H, W)
    Targets: Ground Truth shape (Batch, 1, H, W)
    """
    loss_dict = {}
    total_loss = 0.0
    num_classes = outputs.shape[1]

    for loss_name, criterion in loss_funcs.items():
        default_weight = 1.0 if loss_name in ['ce_loss', 'dice_loss'] else 0.0
        weight = config.get(f'{loss_name}_weight', default_weight)
        
        if weight == 0.0:
            continue

        # --- COMBINED CLASSIFICATION BRANCH ---
        if loss_name == 'ce_loss':
            if num_classes == 3:
                # Multi-class CrossEntropy expects (Batch, H, W) Long targets
                targets_ce = targets.squeeze(1).long()
                val = criterion(outputs, targets_ce)
            else:
                # 1-Class BCEWithLogitsLoss expects matching shape and Float targets
                val = criterion(outputs, targets.float())

        # --- OVERLAP LOSSES (Dice) ---
        elif loss_name == 'dice_loss':
            val = criterion(outputs, targets)

        # --- CONTINUOUS IMAGE REGRESSION (MSE / MAE) ---
        elif loss_name in ['mse_loss', 'mae_loss']:
            if num_classes == 3:
                # Extract bead probabilities (Channel 1) against isolated bead target mask
                probs = torch.softmax(outputs, dim=1)
                bead_prob_map = probs[:, 1:2, :, :]
                bead_target_mask = (targets == 1).float()
                val = criterion(bead_prob_map, bead_target_mask)
            else:
                activated_outputs = torch.sigmoid(outputs)
                val = criterion(activated_outputs, targets.float())

        # --- PHYSICAL / AUXILIARY LOSSES ---
        elif loss_name == 'tv_loss':
            val = criterion(physical_slm_phase)
            
        elif loss_name in ['spatial_multi_well_loss','tissue_spatial_loss']:
            val = criterion(column_sums)
            
        else:
            val = criterion(outputs, targets)
        
        loss_dict[loss_name] = val * weight
        total_loss += loss_dict[loss_name]

    if not loss_dict:
        raise ValueError('Enable at least one loss weight in YAML')
    return total_loss, loss_dict

def require_accumulation_steps(config):
    """One mandatory YAML key; reject old names instead of silently falling back."""
    if 'gradient_accumulation_steps' in config:
        raise ValueError('Use accumulation_steps, not gradient_accumulation_steps, in YAML')
    if 'accumulation_steps' not in config:
        raise ValueError('Missing required YAML key: accumulation_steps')
    steps = config['accumulation_steps']
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError('accumulation_steps must be a positive integer')
    return steps

def _grid_spec(config):
    w = int(config['image_volume'][1])
    d = int(config['image_volume'][2])
    return {
        'sim_px_um': float(config['px']) * 1e6,
        'num_x': w,
        'x_origin_index': w // 2,
        'num_z': d,
        'z_start_px': -(d // 2),
    }


def _acquire_physical_map(slm_client, model, physical_phase, config, training_status):
    from physics.hybrid_illumination import compute_illumination_map
    grid = _grid_spec(config)
    sim = model.physics.replicas[0]
    x_indices = np.arange(grid['num_x']) - grid['x_origin_index']
    z_indices = np.arange(grid['num_z']) + grid['z_start_px']
    sim_guide = None
    if config.get('slm_send_sim_guide', True):
        with torch.no_grad():
            sim_guide = compute_illumination_map(
                sim,
                physical_phase.detach(),
                x_indices,
                z_indices,
                chunk_size=config.get('slm_asm_chunk_size', 16),
                checkpoint_chunks=False,
            ).cpu().numpy()
    phys_np = slm_client.acquire_illumination(
        physical_phase.detach().cpu().numpy(),
        grid,
        sim_guide=sim_guide,
        training_status=training_status,
        bit_depth=config.get('slm_bit_depth', 8),
    )
    return torch.from_numpy(phys_np).to(device=physical_phase.device, dtype=torch.float32)


def train_one_epoch(model, dataloader, optimizer, loss_funcs, mask_param, config, epoch, progress=None, sample_observer=None, slm_client=None, train_history=None):
    """
    Runs one epoch of training using dynamic loss functions.
    loss_funcs: dict of standard PyTorch loss functions, e.g., {'mse': nn.MSELoss(), 'tv_loss': TVLoss()}
    """
    model.train()
    total_loss = 0.0
    main_device = torch.device(config.get('cnn_device', 'cuda:0'))
    grad_accum = require_accumulation_steps(config)
    window_samples = 0
    total_samples = 0
    optimizer.zero_grad(set_to_none=True)
    illum_leaf = None
    active_x_set = set()
    prev_phase_np = None

    for batch_idx, (bead_xyz_list, targets) in enumerate(dataloader):
        bead_xyz_list = bead_xyz_list.to(main_device)
        targets = targets.to(main_device)
        
        # 1. APPLY HARDWARE PHYSICS
        physical_slm_phase = quantize_phase(mask_param, config.get('slm_bit_depth', 8))
        if slm_client is not None:
            if illum_leaf is None:
                cur_np = physical_slm_phase.detach().cpu().numpy()
                delta_rad = float(np.sqrt(np.mean((cur_np - prev_phase_np) ** 2))) if prev_phase_np is not None else 0.0
                prev_phase_np = cur_np
                status = {
                    'phase': 'train',
                    'epoch': int(epoch),
                    'max_epochs': int(config['max_epochs']),
                    'step': int(batch_idx),
                    'total_steps': len(dataloader),
                    'learning_rate': float(optimizer.param_groups[0]['lr']),
                    'train_loss': float(train_history[-1]) if train_history else None,
                    'phase_delta_rad': delta_rad,
                }
                phys_t = _acquire_physical_map(slm_client, model, physical_slm_phase, config, status)
                illum_leaf = phys_t.detach().requires_grad_(True)
                active_x_set.clear()
            active_x_set.update(int(v) for v in bead_xyz_list[..., 0].reshape(-1).tolist())

        # 2. FORWARD PASS
        if config.get('SpatialMulitWellLoss', False):
            outputs, column_sums = model(physical_slm_phase, bead_xyz_list, illum_map=illum_leaf)
        else:
            outputs = model(physical_slm_phase, bead_xyz_list, illum_map=illum_leaf)
        
        # 3. LOSS & OPTIMIZATION
        loss, components = compute_total_loss(outputs, targets, physical_slm_phase, config, loss_funcs, column_sums if config.get('SpatialMulitWellLoss', False) else None)
        
        # Losses are microbatch means. Weight by sample count so a smaller
        # final microbatch does not receive the same weight as a full one.
        batch_samples = bead_xyz_list.shape[0]
        (loss * batch_samples).backward()
        if progress is not None:
            progress('train', batch_idx, len(dataloader), loss.item(), mask_param.grad)
        window_samples += batch_samples

        stepped=(batch_idx + 1) % grad_accum == 0 or batch_idx == (len(dataloader) - 1)
        if stepped:
            if slm_client is not None and mask_param.requires_grad and illum_leaf is not None and illum_leaf.grad is not None:
                from physics.hybrid_illumination import compute_illumination_map
                grid = _grid_spec(config)
                active_x_ori = sorted(active_x_set)
                if active_x_ori:
                    x_offsets = [x - grid['x_origin_index'] for x in active_x_ori]
                    z_indices = np.arange(grid['num_z']) + grid['z_start_px']
                    sim_phase = quantize_phase(mask_param, config.get('slm_bit_depth', 8))
                    sim_active = compute_illumination_map(
                        model.physics.replicas[0],
                        sim_phase,
                        x_offsets,
                        z_indices,
                        chunk_size=config.get('slm_asm_chunk_size', 16),
                        checkpoint_chunks=True,
                    )
                    grad_slice = illum_leaf.grad.index_select(0, torch.tensor(active_x_ori, device=main_device, dtype=torch.long))
                    sim_active.backward(grad_slice)
                illum_leaf = None
            # Normalize before Adam/SGD sees the gradients, including the last
            # partial accumulation window. Apply to model AND phase parameters.
            for group in optimizer.param_groups:
                for parameter in group['params']:
                    if parameter.grad is not None:
                        parameter.grad.div_(window_samples)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            window_samples = 0

        if sample_observer is not None:
            sample_observer('train',batch_samples,bead_xyz_list.shape[0]*bead_xyz_list.shape[1],components,stepped)
        total_loss += loss.item() * batch_samples
        total_samples += batch_samples

    if total_samples == 0:
        raise ValueError('Training dataloader is empty')
    return total_loss / total_samples


def validate_one_epoch(model, dataloader, loss_funcs, mask_param, config, epoch, progress=None, sample_observer=None, slm_client=None):
    """
    Runs one epoch of validation using dynamic loss functions.
    """
    model.eval()
    total_loss = 0.0
    main_device = torch.device(config.get('cnn_device', 'cuda:0'))
    
    with torch.no_grad():
        physical_slm_phase = quantize_phase(mask_param, config.get('slm_bit_depth', 8))
        illum_val = None
        if slm_client is not None:
            illum_val = _acquire_physical_map(
                slm_client,
                model,
                physical_slm_phase,
                config,
                {'phase': 'val', 'epoch': int(epoch), 'max_epochs': int(config['max_epochs']), 'step': 0},
            )
        
        for batch_idx, (bead_xyz_list, targets) in enumerate(dataloader):
            bead_xyz_list = bead_xyz_list.to(main_device)
            targets = targets.to(main_device)
            
            # FORWARD PASS
            if config.get('SpatialMulitWellLoss', False):
                outputs, column_sums = model(physical_slm_phase, bead_xyz_list, illum_map=illum_val)
            else:
                outputs = model(physical_slm_phase, bead_xyz_list, illum_map=illum_val)
            
            # LOSS CALCULATION
            loss, components = compute_total_loss(outputs, targets, physical_slm_phase, config, loss_funcs, column_sums if config.get('SpatialMulitWellLoss', False) else None)
            total_loss += loss.item()
            if sample_observer is not None:
                sample_observer('validation',bead_xyz_list.shape[0],bead_xyz_list.shape[0]*bead_xyz_list.shape[1],components)
            if progress is not None:
                progress('validation', batch_idx, len(dataloader), loss.item())

    avg_loss = total_loss / len(dataloader)
    print(f"==> Validation Epoch {epoch+1} Complete. Avg Loss: {avg_loss:.4f}")
    
    return avg_loss

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0):
        """
        Args:
            patience (int): How many epochs to wait after last time validation loss improved.
                            Default: 7
            min_delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                               Default: 0
            path (str): Path for the checkpoint to be saved to.
                               Default: 'checkpoint.pt'
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
            #self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_loss - self.min_delta:
            # Loss didn't improve enough
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            # Loss improved
            self.best_loss = val_loss
            #self.save_checkpoint(val_loss, model)
            self.counter = 0
class BinaryDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        logits: [Batch, 1, H, W] (Raw scores from model)
        targets: [Batch, H, W] or [Batch, 1, H, W] (0 or 1)
        """
        # 1. Apply Sigmoid (Not Softmax!)
        probs = torch.sigmoid(logits)
        
        # 2. Flatten targets to match probs
        targets = targets.view_as(probs).float()
        
        # 3. Calculate Intersection (Element-wise multiplication)
        #    Sum over spatial dims (Batch, Channel, H, W) -> Sum over (2,3)
        dims = (2, 3) 
        if probs.dim() == 5: dims = (2, 3, 4) # Handle 3D volumes
            
        intersection = (probs * targets).sum(dim=dims)
        cardinality = (probs + targets).sum(dim=dims)
        
        # 4. Dice Score
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        
        return 1.0 - dice_score.mean()
    
class MultiClassDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(MultiClassDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        logits: [Batch, Classes, D, H, W] (Raw scores, BEFORE softmax)
        targets: [Batch, D, H, W] (Integer class indices 0, 1, 2...)
        """
        # 1. Apply Softmax to get probabilities
        probs = F.softmax(logits, dim=1)
        
        # 2. One-Hot Encode the targets to match probs shape
        #    Output: [Batch, Classes, D, H, W]
        # .long() converts the tensor to int64, which F.one_hot requires
        if targets.ndim == logits.ndim:
            targets = targets.squeeze(1)
        targets_one_hot = F.one_hot(targets.long(), num_classes=logits.shape[1]).movedim(-1, 1).float()
        dims = tuple(range(2, logits.ndim))
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)
        
        # 4. Calculate Dice Score
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        
        # 5. Loss is 1 - Dice (Averaged over classes and batch)
        return 1.0 - dice_score.mean()

class DynamicSpatialWellLoss(nn.Module):
    def __init__(self, x_bound, y_target, steepness=1.0):
        super().__init__()
        self.x = x_bound
        self.y = y_target
        self.steepness = float(steepness)
        if not np.isfinite(self.steepness) or self.steepness <= 0:
            raise ValueError('spatial_well_steepness must be finite and positive')
        self.last_cost_map = None

    def forward(self, top_down_view_dithed):
        # 1. Collapse to 1D lateral profile
        column_profile = torch.sum(top_down_view_dithed, dim=1) 
        
        # 2. Peak Normalization (Range: 0 to 1)
        # We find the min and max for each beam in the batch
        p_min = column_profile.min(dim=-1, keepdim=True)[0]
        p_max = column_profile.max(dim=-1, keepdim=True)[0]
        
        # Scale to [0, 1]. The 1e-8 prevents division by zero if the beam is empty.
        norm_profile = (column_profile - p_min) / (p_max - p_min + 1e-8)
        
        cols = column_profile.shape[-1]
        center = (cols - 1) / 2
        d = torch.abs(torch.arange(cols, device=top_down_view_dithed.device).float() - center)
        
        # ====================================================================
        # ADJUSTED SHAPE LOGIC: Smooth Rectangular Plateau (No features dropped)
        # ====================================================================
        # 1. Smoothly transition from 0 to 1 starting right at x_bound
        rise = torch.sigmoid(self.steepness * (d - self.x))
        
        # 2. Smoothly transition from 1 to 0 starting right at y_target
        fall = torch.sigmoid(self.steepness * (self.y - d))
        
        # 3. Combine them to form a flat-topped window penalty zone
        cost_map = rise * fall
        # ====================================================================
        
        # --- NEW CODE: Capture the exact generated internal tensor ---
        self.last_cost_map = cost_map.detach().cpu()
        
        # 4. Normalize and calculate final scalar loss
        # We want the optimizer to focus on high-intensity areas in the penalty zone
        return torch.mean(norm_profile * cost_map)
    
def plot_sidelobe_curve(loss_module):
    if loss_module.last_cost_map is None:
        print("Error: Run a forward pass through the loss function first to generate data!")
        return

    # Grab the exact array calculated inside your forward pass
    y_values = loss_module.last_cost_map.numpy()
    
    # Recreate the X-axis labels (Minus to Plus) based purely on the array's size
    num_cols = len(y_values)
    center = (num_cols - 1) / 2
    x_values = torch.arange(num_cols).float().numpy() - center
    
    # Plotting
    plt.figure(figsize=(9, 4.5))
    plt.plot(x_values, y_values, color='indigo', linewidth=2, label='Internal Cost Function Shape')
    
    # Visual cues using the module's actual parameters
    plt.axvline(x=loss_module.x, color='g', linestyle='--', alpha=0.5, label='x_bound')
    plt.axvline(x=-loss_module.x, color='g', linestyle='--')
    
    plt.title("Actual Internal Cost Map Curve")
    plt.xlabel("Distance from Center (- to +)")
    plt.ylabel("Cost")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()    

def main():
    start_time = time.time()
    # 1. Load & Expand Config
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', default='config.yaml', help='Path to config')
    parser.add_argument('--run-dir', help='Explicit persistent run folder; resume must keep the saved folder')
    parser.add_argument('--worker-timeout', type=float, default=0,
                        help='DataLoader worker timeout in seconds; Slurm launchers use 60')
    parser.add_argument('--progress-every', type=int, default=0)
    parser.add_argument('--wall-seconds', type=float)
    parser.add_argument('--stop-margin-seconds', type=float, default=900)
    parser.add_argument('--require-phase-gradient', action='store_true')
    args = parser.parse_args()
    
    raw_config = load_config(args.config)
    validate_tissue_config(raw_config)
    if raw_config.get('tissue_spatial_loss_weight',0)>0 and not any(
            raw_config.get(k+'_loss_weight',0)>0 for k in ('ce','dice','mae','mse')):
        raise ValueError('Tissue-aware training requires a nonzero detection loss alongside the optical loss')
    resume = raw_config.get('resume_checkpoint')
    checkpoint = read_checkpoint(resume) if resume else None
    if checkpoint is not None:
        raw_config = resume_config(raw_config, checkpoint)
    
    require_accumulation_steps(raw_config)
    if raw_config.get('freeze_slm', False) and args.require_phase_gradient:
        raise ValueError('--require-phase-gradient requires a trainable phase; freeze_slm is true')
    levels(raw_config.get('slm_bit_depth', 8))
    if not any(raw_config.get(k + '_weight', 0) > 0 for k in
               ('ce_loss', 'dice_loss', 'mae_loss', 'mse_loss', 'tv_loss', 'spatial_multi_well_loss')):
        raise ValueError('Enable at least one loss weight in YAML')
    if checkpoint is not None and checkpoint['epoch'] + 1 >= raw_config['max_epochs']:
        raise ValueError('max_epochs must exceed the completed checkpoint epoch count')
    if checkpoint is not None and checkpoint['early_stopping']['early_stop'] and not raw_config.get('resume_reset_early_stopping', False):
        raise ValueError('Set resume_reset_early_stopping: true to continue an early-stopped run')
    # 3. Directories
    model_name = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    training_results_dir = (checkpoint['config']['training_results_dir'] if checkpoint is not None
                            else os.path.abspath(args.run_dir or os.path.join(raw_config.get('training_data_path', 'training_results'), model_name)))
    if checkpoint is not None and args.run_dir and os.path.abspath(args.run_dir)!=os.path.abspath(training_results_dir):
        raise ValueError('Resume must preserve the checkpoint run directory')
    if checkpoint is None and os.path.exists(os.path.join(training_results_dir,'checkpoints','latest.pt')):
        raise ValueError('Run already has a checkpoint; use resume_checkpoint instead of restarting')
    makedirs(training_results_dir)
    runtime=TrainingRuntime(training_results_dir,args.progress_every,args.wall_seconds,
                            args.stop_margin_seconds,args.require_phase_gradient,time.monotonic())
    runtime.restore_progress(checkpoint.get('progress') if checkpoint else None,
                             checkpoint['epoch']+1 if checkpoint else 0)
    maximum_training_seconds=float(raw_config.get("maximum_training_seconds", float("inf")))
    if maximum_training_seconds <= 0 or np.isnan(maximum_training_seconds):
        raise ValueError("maximum_training_seconds must be positive")
    minimum_training_seconds=float(raw_config.get('minimum_training_seconds',0))
    if maximum_training_seconds < minimum_training_seconds:
        raise ValueError('maximum_training_seconds cannot be less than minimum_training_seconds')
    if not np.isfinite(minimum_training_seconds) or minimum_training_seconds<0:
        raise ValueError('minimum_training_seconds must be finite and nonnegative')
    atomic_json(os.path.join(training_results_dir,'runtime_controls.json'),vars(args))
    
    config = expand_config(copy.deepcopy(raw_config), training_results_dir)

    # 2. Setup Seeding
    random_seed = config.get('random_seed', 42)
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)
    
    # Save the FULL config (including the calculated values) for reproducibility
    config_name = 'resume_config.yaml' if checkpoint is not None else 'config.yaml'
    with open(os.path.join(training_results_dir, config_name), 'w') as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"🚀 Training started: {model_name}")
    print(f"   Image Volume: {config['image_volume']}")
    print(f"   Bead Volume: {config['bead_volume']}")

    # 4. Pre-processing & Model
    generate_bead_templates(config, training_results_dir)
    
    model = ParallelEndToEndModel(config)
    
    main_device = torch.device(config.get('cnn_device', 'cuda:0'))
    initial_mask = (checkpoint['raw_phase'].numpy() if checkpoint is not None
                    else get_initial_phase_mask(config))
    # save initial mask as a png scaled between 0-255
    if checkpoint is None:
        save_normalized_png(initial_mask, os.path.join(training_results_dir, 'initial_phase_mask.png'))
    mask_param = nn.Parameter(torch.from_numpy(initial_mask).float().to(main_device),
                              requires_grad=not config.get('freeze_slm', False))
    frozen_phase = mask_param.detach().cpu().clone() if config.get('freeze_slm', False) else None
    
    # Loss setup
    criterion_dict = {}
    num_classes = config.get('num_classes', 1)

    # 1. Class-Dependent Core Losses
    if num_classes == 3:
        ce_class_weights = torch.tensor(config.get('ce_class_weights', [1.0, 1.0, 1.0])).float().to(main_device)
        criterion_dict['ce_loss'] = nn.CrossEntropyLoss(weight=ce_class_weights)
        criterion_dict['dice_loss'] = MultiClassDiceLoss()
        print("Initialized 3-class core losses: CrossEntropy & MultiClassDiceLoss.")

    elif num_classes == 1:
        criterion_dict['ce_loss'] = nn.BCEWithLogitsLoss()
        criterion_dict['dice_loss'] = BinaryDiceLoss()
        print("Initialized 1-class core losses: BCEWithLogitsLoss & BinaryDiceLoss.")
        
    else:
        raise ValueError(f"Unsupported number of classes: {num_classes}. Only 1 or 3 are supported.")

    # 2. General Regression & Auxiliary Losses (Always populated, controlled via config weights)
    criterion_dict['mse_loss'] = nn.MSELoss()
    criterion_dict['mae_loss'] = nn.L1Loss()  # Added Mean Absolute Error (L1) Loss
    criterion_dict['tv_loss'] = TotalVariationLoss()
    criterion_dict['spatial_multi_well_loss'] = DynamicSpatialWellLoss(
        x_bound=config.get('spatial_well_x'), 
        y_target=config.get('spatial_well_y'),
        steepness=config.get('spatial_well_steepness', 1.0)
    )
    if config.get('tissue_spatial_loss_weight',0)>0:
        criterion_dict['tissue_spatial_loss'] = TissueAwareProfileLoss(config)


    # The penalty shape is a fixed YAML hyperparameter, not an optimizer parameter.
    params = list(model.parameters())
    if not config.get('freeze_slm', False):
        params.append(mask_param)
    optimizer = Adam(params, lr=config['initial_learning_rate'])

    # 2. Setup Scheduler
    # mode='min': We want to reduce LR when loss stops decreasing (minimizing)
    # factor=0.5: When triggered, cut LR in half.
    # patience=10: Wait 10 epochs with no improvement before cutting LR.
    # verbose=True: Print a message when the LR changes.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=config['learning_rate_scheduler_factor'], 
        patience=config['learning_rate_scheduler_patience']
    )
    
    early_stopper = EarlyStopping(
        patience=config['early_stopping_patience'], 
        min_delta=config['early_stopping_min_delta']
    )
    
    
    # 5. Training Dataloader
    train_steps_per_epoch = int(config['ntrain'] / config['batch_size'])
    train_ds = SyntheticMicroscopeData(epoch_length=train_steps_per_epoch, config=config)
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True, num_workers=4, timeout=args.worker_timeout)
    
    # Validation Dataloader
    val_samples = []
    labels_dict = {}
    val_steps_per_epoch = int(config['nvalid'] / config['batch_size'])
    print("Caching validation data...")
    if checkpoint is not None:
        val_samples = checkpoint['val_samples']
    else:
        with isolated_seed(config.get('validation_seed')):
            val_samples = [train_ds[i] for i in range(val_steps_per_epoch)]
    for i, (xyz, target) in enumerate(val_samples):
        labels_dict[i] = {'xyz': xyz.tolist(), 'target': target.tolist()}

    path_labels = os.path.join(training_results_dir,'labels.pickle')
    with open(path_labels, 'wb') as handle:
        pickle.dump(labels_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
    
    val_ds = ValidationDataset(val_samples)
    val_loader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False, num_workers=4, timeout=args.worker_timeout)
    
    
    # 6. Loop
    train_losses = list(checkpoint['train_losses']) if checkpoint is not None else []
    val_losses = list(checkpoint['val_losses']) if checkpoint is not None else []
    start_epoch = 0
    if checkpoint is not None:
        # Restore RNG last, after all model/data construction has consumed randomness.
        start_epoch = restore_checkpoint(checkpoint, model, mask_param, optimizer, scheduler,
                                         early_stopper, raw_config.get('resume_reset_early_stopping', False))
    if start_epoch >= config['max_epochs']:
        raise ValueError('max_epochs must exceed the completed checkpoint epoch count')
    slm_client = None
    slm_calibration = checkpoint.get('slm_calibration') if checkpoint is not None else None
    if config.get('physical_slm_enabled', False):
        from physics.slm_mailbox import MailboxIlluminationClient
        from physics.hybrid_illumination import compute_illumination_map
        slm_client = MailboxIlluminationClient(
            config['slm_mailbox_dir'],
            run_id=model_name,
            acquire_timeout_s=config.get('slm_acquire_timeout_s', 300.0),
            heartbeat_stale_s=config.get('slm_heartbeat_stale_s', 60.0),
            cache_by_phase_hash=config.get('slm_cache_by_phase_hash', True),
        )
        if slm_calibration is not None:
            slm_client.reference_scale = float(slm_calibration['reference_scale'])
        elif config.get('slm_fixed_calibration_scale') is not None:
            slm_client.reference_scale = float(config['slm_fixed_calibration_scale'])
            slm_calibration = {'reference_scale': slm_client.reference_scale, 'source': 'config'}
        else:
            ref_cfg = dict(config, initial_phase_mask=config.get('slm_reference_mask_mode', 'gaussian'), gaussian_phase_mode='focused')
            ref_phase = torch.from_numpy(get_initial_phase_mask(ref_cfg)).float().to(main_device)
            grid = _grid_spec(config)
            x_idx = np.arange(grid['num_x']) - grid['x_origin_index']
            z_idx = np.arange(grid['num_z']) + grid['z_start_px']
            with torch.no_grad():
                sim_ref = compute_illumination_map(
                    model.physics.replicas[0],
                    quantize_phase(ref_phase, config.get('slm_bit_depth', 8)),
                    x_idx,
                    z_idx,
                    chunk_size=config.get('slm_asm_chunk_size', 16),
                    checkpoint_chunks=False,
                ).cpu().numpy()
            slm_calibration = slm_client.calibrate_reference_scale(
                ref_phase.cpu().numpy(), sim_ref, grid, bit_depth=config.get('slm_bit_depth', 8)
            )
            atomic_json(os.path.join(training_results_dir, 'slm_calibration.json'), slm_calibration)

    with MemorySnapshot(os.path.join(training_results_dir, "crash_snapshot.pickle")) as snapshot:
        for epoch in range(start_epoch, config['max_epochs']):
            if not runtime.can_start_epoch():
                if not runtime.timings:
                    raise RuntimeError('No full epoch fits before the configured stop margin')
                print('Stopping at verified checkpoint before another epoch would exceed the wall-time margin.',flush=True)
                break
            runtime.begin_epoch(epoch)
            if config.get('training_seed') is not None:
                seed_all(config['training_seed']+epoch)
            cycle_started=time.monotonic()
            loss = train_one_epoch(model, train_loader, optimizer, criterion_dict, 
                                   mask_param, config, epoch, progress=runtime.progress, sample_observer=runtime.observe_batch,
                                   slm_client=slm_client, train_history=train_losses)
            train_ended=time.monotonic()
            train_losses.append(loss)
            val_loss = validate_one_epoch(model, val_loader, criterion_dict, mask_param, config, epoch, progress=runtime.progress, sample_observer=runtime.observe_batch, slm_client=slm_client)
            validation_ended=time.monotonic()
            val_losses.append(val_loss)
            scheduler.step(val_loss)
            next_progress=runtime.completed_progress(train_ended-cycle_started,validation_ended-train_ended)
            early_stopper(val_loss)
            if next_progress['train_seconds']<minimum_training_seconds:
                early_stopper.early_stop=False
            current_lr = optimizer.param_groups[0]['lr']
            print(f"🟢 Epoch {epoch+1} Loss: {loss:.4f}| Val Loss: {val_loss:.4f}| LR: {current_lr:.2e}")
            if epoch == 0:
                print_all_gpu_stats()
                # also save the gpu stats to txt file
                with open(os.path.join(training_results_dir, "gpu_stats.txt"), "w") as f:
                    # save gpu statistics to text
                    if torch.cuda.is_available():
                        num_devices = torch.cuda.device_count()
                        print("-" * 30,file=f)
                        for i in range(num_devices):
                            prop = torch.cuda.get_device_properties(i)
                            allocated = torch.cuda.memory_allocated(i) / 1024**2
                            reserved = torch.cuda.memory_reserved(i) / 1024**2
                            print(f"GPU {i}: {prop.name} | Alloc: {allocated:.2f} MB | Res: {reserved:.2f} MB | Cap: {prop.total_memory / 1024**2:.2f} MB", file=f)
                        print("-" * 30, file=f)
                snapshot.dump()
                snapshot.end()
                
            np.savetxt(os.path.join(training_results_dir, 'train_losses.txt'), train_losses)
            np.savetxt(os.path.join(training_results_dir, 'val_losses.txt'), val_losses)
            phase_rad = mask_param.detach().cpu().numpy().astype(np.float32)
            phase_dir = os.path.join(training_results_dir, 'learned_phase_masks')
            os.makedirs(os.path.join(phase_dir, 'radians'), exist_ok=True)
            io.imsave(os.path.join(phase_dir, 'radians', f'mask_phase_epoch_{epoch}.tif'), phase_rad)
            bits = config.get('slm_bit_depth', 8)
            save_codes(phase_rad, os.path.join(phase_dir, 'tif', f'mask_phase_epoch_{epoch}.tif'), bits)
            if bits <= 8:
                save_codes(phase_rad, os.path.join(phase_dir, 'bmp', f'mask_phase_epoch_{epoch}.bmp'), bits)
            # Always write a complete latest checkpoint after a finished epoch.
            save_checkpoint(os.path.join(training_results_dir, 'checkpoints', 'latest.pt'),
                            model, mask_param, optimizer, scheduler, early_stopper, epoch,
                            raw_config, config, train_losses, val_losses, val_samples, progress=next_progress,
                            slm_calibration=slm_calibration)

            if epoch % config.get('save_epoch_interval', 5) == 0 or epoch == config['max_epochs'] - 1 or early_stopper.early_stop:
                epoch_model_path = os.path.join(training_results_dir, "models", f'net_{epoch}.pt')
                os.makedirs(os.path.dirname(epoch_model_path), exist_ok=True)
                torch.save(model.state_dict(), epoch_model_path)

            checkpoint_path=os.path.join(training_results_dir,'checkpoints','latest.pt')
            verified=read_checkpoint(checkpoint_path)
            if frozen_phase is not None and not torch.equal(verified['raw_phase'], frozen_phase):
                raise RuntimeError('Frozen raw phase changed; refusing to continue')
            if verified['epoch']!=epoch or len(verified['train_losses'])!=len(train_losses):
                raise RuntimeError('Checkpoint epoch/history read-back verification failed')
            runtime.record_epoch(epoch,train_ended-cycle_started,validation_ended-train_ended,
                                 time.monotonic()-validation_ended,len(train_loader),len(val_loader),
                                 loss,val_loss,checkpoint_path)
            del verified
                
            if runtime.totals["train_seconds"] >= maximum_training_seconds:
                print("Requested actual training-time budget reached at a verified epoch boundary.", flush=True)
                break
            if early_stopper.early_stop:
                print(f"Early stopping triggered at epoch {epoch+1}. No improvement in validation loss for {early_stopper.patience} epochs.")
                break
    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed/60/60:.2f} hours.")
if __name__ == '__main__':
    main()
