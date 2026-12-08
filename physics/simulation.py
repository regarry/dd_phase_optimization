# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from math import pi
import torch.fft
import skimage.io
import matplotlib.pyplot as plt
from datetime import datetime
import os
import scipy.io as sio
from datetime import datetime
#from data.io import load_tiff_sequence

# nohup python mask_learning.py &> ./logs/01-31-25-09-38.txt &

class TotalVariationLoss(nn.Module):
    """
    A PyTorch module to calculate the anisotropic total variation loss.
    """
    def __init__(self, weight=1.0, circular=False):
        """
        Args:
            weight (float): The weight for the TV loss in the total loss calculation.
            circular (bool): When True, compute wrap-invariant circular phasor TV.
        """
        super(TotalVariationLoss, self).__init__()
        self.weight = weight
        self.circular = bool(circular)

    def forward(self, img):
        """
        Calculates the TV loss for the input image tensor.
        
        Args:
            img (torch.Tensor): The input image tensor. 
                                Expected shape: (N, C, H, W)
        
        Returns:
            torch.Tensor: The weighted total variation loss.
        """
        if img.dim() == 2:
            img = img.unsqueeze(0).unsqueeze(0)
        elif img.dim() == 3:
            img = img.unsqueeze(0)

        batch_size = img.shape[0]
        horizontal_diff = img[:, :, :, 1:] - img[:, :, :, :-1]
        vertical_diff = img[:, :, 1:, :] - img[:, :, :-1, :]

        if self.circular:
            tv_loss = (1.0 - torch.cos(horizontal_diff)).mean() + (1.0 - torch.cos(vertical_diff)).mean()
            return self.weight * tv_loss

        tv_loss = torch.sum(torch.abs(horizontal_diff)) + torch.sum(torch.abs(vertical_diff))
        return self.weight * tv_loss / batch_size

# This function creates a 2D gaussian filter with std=1, without normalization.
# during training this filter is scaled with a random std to simulate different blur per emitter
def gaussian2D_unnormalized(shape=(7, 7), sigma=1.0):
    """
    2D gaussian mask - should give the same result as MATLAB's
    fspecial('gaussian',[shape],[sigma])
    """
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    h = np.exp(-(x * x + y * y) / (2. * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    hV = torch.from_numpy(h).type(torch.FloatTensor)
    return hV



def NextPowerOfTwo(number):
    # Returns next power of two following 'number'
    return 2 ** math.ceil(math.log(number, 2))

class BlurLayer(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.gauss = gaussian2D_unnormalized(shape=(7, 7)).to(device)
        self.std_min = 0.8
        self.std_max = 1.2

    def forward(self, img_4d, device):
        # number of the input PSF images
        Nbatch = img_4d.size(0)
        Nemitters = img_4d.size(1)
        # generate random gaussian blur for each emitter
        RepeatedGaussian = self.gauss.expand(1, Nemitters, 7, 7)
        stds = (self.std_min + (self.std_max - self.std_min) * torch.rand((Nemitters, 1))).to(device)
        MultipleGaussians = torch.zeros_like(RepeatedGaussian)
        for i in range(Nemitters):
            MultipleGaussians[:, i, :, :] = 1 / (2 * pi * stds[i] ** 2) * torch.pow(RepeatedGaussian[:, i, :, :],
                                                                                    1 / (stds[i] ** 2))
        # blur each emitter with slightly different gaussian
        images4D_blur = F.conv2d(img_4d, MultipleGaussians, padding=(2, 2))
        return images4D_blur


# ================================
# Cropping layer: keeps only the center part of the FOV to prevent unnecessary processing
# ==============================
class Croplayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, images4D):
        H = images4D.size(2)
        mid = int((H - 1) / 2)
        images4D_crop = images4D[:, :, mid - 20:mid + 21, mid - 20:mid + 21]
        return images4D_crop


class imgs4dto3d(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, images4D, xyz):
        Nbatch, Nemitters, H, W = images4D.shape[0], images4D.shape[1], images4D.shape[2], images4D.shape[3]
        img = torch.zeros((Nbatch, 1, 200, 200)).type(torch.FloatTensor).to(self.device)
        #img.requires_grad_()
        for i in range(Nbatch):
            for j in range(Nemitters):
                x = int(xyz[i, j, 0])
                y = int(xyz[i, j, 1])
                img[i, 0, x - 15:x + 16, y - 15: y + 16] += images4D[i, j]
        return img


class poisson_noise_approx(nn.Module):
    def __init__(self, device, Nimgs, conv3d):
        super().__init__()
        self.H, self.W = 200, 200
        self.device = device
        self.mean = 3e8
        self.std = 2e8
        self.Nimgs = Nimgs
        self.conv3d = conv3d

    def forward(self, input):
        # number of images
        Nbatch = input.size(0)
        # approximate the poisson noise using CLT and reparameterization
        input = input + 1e5 + (self.std * torch.randn(input.size()) + self.mean).type(torch.FloatTensor).to(self.device)
        input[input <= 0] = 0
        if self.conv3d == True:
            input_poiss = input + torch.tensor(100) * torch.sqrt(input) * torch.randn(Nbatch, 1, self.Nimgs, self.H, self.W).type(
                torch.FloatTensor).to(self.device)
        else:
            #input_poiss = input + torch.tensor(100) * torch.sqrt(input) * torch.randn(Nbatch, self.Nimgs, self.H, self.W).type(
            #    torch.FloatTensor).to(self.device)
            input_poiss = input + torch.tensor(100) * torch.sqrt(input) * torch.randn(Nbatch, 1, self.H, self.W).type(
                torch.FloatTensor).to(self.device) # same noise applied to each z depth
        
        # if torch.isnan(input_poiss).any():
        #     print('yes')

        # result
        return input_poiss

class RelativeNoise(nn.Module):
    def __init__(self, noise_fraction=0.05):
        super().__init__()
        # noise_fraction 0.05 means 5% noise relative to signal
        self.noise_fraction = noise_fraction

    def forward(self, x):
        # 1. Generate standard normal noise
        noise = torch.randn_like(x)
        
        # 2. Scale noise by the signal itself and the fraction
        # Use .abs() to ensure gradients don't flip and noise is valid
        relative_noise = noise * (x.abs() * self.noise_fraction)
        
        return x + relative_noise

class NoiseLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Fixed Camera Params
        self.quantum_efficiency = torch.tensor(config['quantum_efficiency'], dtype=torch.float32)
        self.dark_current_mean = torch.tensor(config['dark_current_mean'], dtype=torch.float32)
        self.read_noise_std = torch.tensor(config['read_noise_std'], dtype=torch.float32)
        self.camera_gain = torch.tensor(config['camera_gain'], dtype=torch.float32)
        self.camera_max_adu = torch.tensor(config['camera_max_adu'], dtype=torch.float32)
        
        # Hyperparameters (extracted from hardcoded values)
        self.robust_max_percentile = float(config['robust_max_percentile'])
        self.target_saturation_ratio = float(config['target_saturation_ratio'])
        self.epsilon = float(config['epsilon'])
        self.min_clip_value = float(config['min_clip_value'])
        from physics.exposure import exposure_settings
        self.exposure_mode,self.fixed_exposure_scale=exposure_settings(config)

    def scale_for(self, img):
        """Signal multiplier; fixed mode has no quantile or scene normalization."""
        if self.exposure_mode=='fixed':
            return img.new_full((img.size(0),1,1,1),self.fixed_exposure_scale)
        batch_flat=img.view(img.size(0),-1)
        robust_max=torch.quantile(batch_flat,self.robust_max_percentile,dim=1)
        full_well_electrons=self.camera_max_adu.to(img.device)/self.camera_gain.to(img.device)
        target_peak_electrons=full_well_electrons*self.target_saturation_ratio
        return (target_peak_electrons/(robust_max+self.epsilon)).view(-1,1,1,1)

    def forward(self, ideal_image_volume):
        device=ideal_image_volume.device
        img=ideal_image_volume.to(device=device,dtype=torch.float32)
        scaling_factor=self.scale_for(img)

        # Apply Scale
        img_scaled = img * scaling_factor
        
        # --- Continue with Physics ---
        mean_signal = img_scaled * self.quantum_efficiency.to(device)
        mean_total = torch.clamp_min(mean_signal + self.dark_current_mean.to(device), self.min_clip_value)
        
        # Shot Noise
        shot_std = torch.sqrt(mean_total + self.epsilon)
        electrons_shot = mean_total + (shot_std * torch.randn_like(mean_total))
        
        # Read Noise & ADU
        electrons_total = electrons_shot + (self.read_noise_std.to(device) * torch.randn_like(electrons_shot))
        raw_adu = electrons_total * self.camera_gain.to(device)
        
        # Hard Clamp
        final_adu = torch.clamp(raw_adu, min=self.min_clip_value, max=self.camera_max_adu.to(device))
        
        return final_adu

# class NoiseLayer(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         # Use float32 for parameters to match the rest of the pipeline
#         self.quantum_efficiency = torch.tensor(config['quantum_efficiency'], dtype=torch.float32)
#         self.dark_current_mean = torch.tensor(config['dark_current_mean'], dtype=torch.float32)
#         self.read_noise_std = torch.tensor(config['read_noise_std'], dtype=torch.float32)
#         self.camera_gain = torch.tensor(config['camera_gain'], dtype=torch.float32)
#         self.camera_max_adu = torch.tensor(config['camera_max_adu'], dtype=torch.float32)

#     def forward(self, ideal_image_volume):
#         """
#         Args:
#             ideal_image_volume (Tensor): Shape [Batch, 1, H, W] or [Batch, D, H, W].
#                                          Can be float32 or float64.
#         """
#         # 0. Setup: Move scalar params to the correct device
#         device = ideal_image_volume.device
        
#         # CAST TO FLOAT32 IMMEDIATELY
#         # This saves memory and ensures fast GPU operations
#         img = ideal_image_volume.to(device=device, dtype=torch.float32)
        
#         qe = self.quantum_efficiency.to(device)
#         dark_mean = self.dark_current_mean.to(device)
#         read_std = self.read_noise_std.to(device)
#         gain = self.camera_gain.to(device)
#         max_adu = self.camera_max_adu.to(device)

#         # 1. Total Mean Electrons (Signal + Dark)
#         # Physics: Flux adds up linearly
#         mean_signal = img * qe
#         mean_total = mean_signal + dark_mean
        
#         # Safety clamp for sqrt
#         mean_total = torch.clamp_min(mean_total, 0.0)

#         # 2. Shot Noise (Poisson approx via Gaussian)
#         # Variance = Mean, so Std = sqrt(Mean)
#         shot_std = torch.sqrt(mean_total)
        
#         # Generate noise (float32 is plenty random enough)
#         epsilon_shot = torch.randn_like(mean_total)
        
#         # Electrons with shot noise
#         electrons_shot = mean_total + (shot_std * epsilon_shot)

#         # 3. Read Noise (Gaussian)
#         epsilon_read = torch.randn_like(electrons_shot)
#         electrons_total = electrons_shot + (read_std * epsilon_read)

#         # 4. Conversion to ADU & Clipping
#         raw_adu = electrons_total * gain
#         final_adu = torch.clamp(raw_adu, min=0.0, max=max_adu)

#         return final_adu
# class Normalize01(nn.Module):
#     def __init__(self):
#         super().__init__()

#     def forward(self, result_noisy):
#         Nbatch = result_noisy.size(0)
#         result_noisy_01 = torch.zeros_like(result_noisy)
#         #min_val = (result_noisy[0, 0, :, :]).min()
#         min_val = 0
#         #max_val = (result_noisy[:, :, :, :]).max()
#         #print(max_val)
#         max_val = 4e9
#         # if torch.isnan(result_noisy).any():
#         #     print('yes')
#         result_noisy[result_noisy <= 10] = 1
#         result_noisy[result_noisy >= max_val] = max_val
#         # for i in range(Nbatch):

#         #     result_noisy_01[i, :, :, :] = (result_noisy[i, :, :, :] - min_val) / (max_val - min_val)
#         result_noisy_01 = (result_noisy) / (max_val)
#         return result_noisy_01


# ==================================================
# Physical encoding layer, from 3D to 2D:
# this layer takes in the learnable parameter "mask"
# and output the resulting 2D image corresponding to the emitters location.
# ===================================================
class PhysicalSLM(nn.Module):
    def __init__(self, slm_pixel_size, max_stroke=2*np.pi, bits=8):
        super().__init__()
        # 1. The Raw Learnable Parameter
        # Initialized randomly, totally unbounded. Adam loves this.
        self.resolution = (slm_pixel_size, slm_pixel_size) 
        self.raw_phase = nn.Parameter(torch.randn(self.resolution))
        
        # 2. Hardware specs
        self.max_stroke = max_stroke
        from physics.phase_io import levels
        if max_stroke != 2*np.pi:
            raise ValueError('Only a full 2pi phase period is supported')
        self.bits = bits
        self.levels = levels(bits)

    def forward(self):
        from physics.phase_io import quantize_phase
        return quantize_phase(self.raw_phase, self.bits)

def get_max_aperture_radius_pixels(wavelength_m, focal_length_m, pixel_size_m):
    """
    Calculates the maximum valid radius (in pixels) for a Fresnel lens 
    to prevent Nyquist aliasing at the edges.

    Args:
        wavelength_nm: Wavelength of the light in nanometers.
        focal_length_m: Target focal length of the lens in meters.
        pixel_size_um: Pixel pitch of the computational grid in micrometers.

    Returns:
        float: The maximum valid radius in pixels.
    """
    # Convert everything to standard SI units (meters)
    
    # Calculate physical maximum radius in meters
    r_max_m = (wavelength_m * focal_length_m) / (2 * pixel_size_m)
    
    # Convert physical radius to pixel radius
    r_max_pixels = r_max_m / pixel_size_m
    
    return r_max_pixels

def apply_8bit_physics(raw_phase, max_stroke=2*np.pi):
    """Legacy 8-bit API; training uses configurable quantize_phase instead."""
    from physics.phase_io import quantize_phase
    if max_stroke != 2*np.pi:
        raise ValueError('Only a full 2pi phase period is supported')
    return quantize_phase(raw_phase, 8)

def interpolate_defocus_psf(stack, defocus_px):
    """Linear intensity-PSF interpolation; integer offsets retain exact lookup."""
    distance = float(defocus_px)
    if not math.isfinite(distance) or distance < 0 or distance > len(stack) - 1:
        raise ValueError('Detection defocus lies outside the generated PSF stack')
    lower = int(math.floor(distance))
    fraction = distance - lower
    if fraction == 0:
        return stack[lower]
    return stack[lower] * (1 - fraction) + stack[lower + 1] * fraction


class OpticsSimulation(nn.Module):
    def __init__(self, config, device):
        super(OpticsSimulation, self).__init__()
        #unpack the config
        self.config = config
        self.device = device
        self.bfp_dir = config["bfp_dir"]
        self.magnification_factor = config.get('4f_magnification', 0.0)
        self.slm_px = float(config.get('slm_px', config['px']))  # physical pixel size of the SLM
        self.px = float(config['px'])  # the pixel size used
        from data.io import validate_pixel_transfer_config
        validate_pixel_transfer_config(config)
        self.pixel_transfer_enabled = bool(config.get('pixel_transfer_enabled', False))
        self.slm_pixel_fill_factor = float(config.get('slm_pixel_fill_factor', 1.0))
        period = config.get('slm_carrier_period_px', 0.0)
        self.slm_carrier_period_px = 0.0 if period is None else float(period)
        self.slm_carrier_axis = str(config.get('slm_carrier_axis', 'x')).lower()
        self.slm_pixel_normalize_dc = bool(config.get('slm_pixel_normalize_dc', False))
        self.slm_crosstalk_sigma_um = float(config.get('slm_crosstalk_sigma_um', 0.0))
        self.wavelength = config['wavelength']
        self.focal_length_1 = config['focal_length_1']
        self.laser_beam_FWHM = config.get('laser_beam_FWHM',config.get('laser_beam_FWHC'))
        self.refractive_index = config['refractive_index']
        image_volume = config['image_volume']
        psf_keep_radius = config['psf_keep_radius']
        training_results_dir = config['training_results_dir']
        self.lens_approach = config['lens_approach']
        if self.lens_approach == 'fresnel':
            max_intensity = config.get('max_intensity_fresnel', 5.0e+4)
        elif self.lens_approach == 'convolution':
            max_intensity = config.get('max_intensity_conv', 8.0e+10)
        else:
            max_intensity = config.get('max_intensity_conv', 8.0e+10)    
        self.psf_keep_radius = psf_keep_radius
        self.max_intensity = torch.tensor(max_intensity)
        self.counter = 0
        self.focal_length_2 = config['focal_length_2']  # for 4f approach
        self.focal_length_3 = config['focal_length_3']  # for 9f approach
        self.focal_length_4 = config['focal_length_4']  # for 9f approach
        self.focal_length_5 = config['focal_length_5']  # for 9f approach
        self.illumination_scaling_factor = torch.tensor(
            float(config.get('illumination_scaling_factor')), 
            dtype=torch.float32
                                                        )# scaling factor for the illumination
        camera_max_adu = config.get('camera_max_adu')  # maximum ADU for the camera
        self.lensless_prop_distance = config.get('lensless_prop_distance', 1.0e-3)  # distance for lensless propagation
        self.extra_prop_distance = config.get('extra_prop_distance', 0.0)  # extra distance for propagation    
        self.datetime = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.conv3d = config.get('conv3d', False)
        self.aperature = config.get('aperature', False)
        self.phase_mask_upsample_factor = config.get('phase_mask_upsample_factor', 1)  # scale factor for the phase mask upsampling
        self.debug_asm = config.get('debug_asm', False)
        self.scale_factor = config.get('scale_factor', 0.0)
        self.phase_mask_pixel_size = config['phase_mask_pixel_size']    
        self.N = config.get('N', self.phase_mask_upsample_factor * self.phase_mask_pixel_size)
        self.pad_4f = config.get('pad_4f', False)
        self.aberration = config.get('aberration', False)
        #self.N = self.phase_mask_upsample_factor * self.phase_mask_pixel_size # grid size for the physics calculations
        #self.z_spacing = config.get('z_spacing', 0)
        #self.z_img_mode = config.get('z_img_mode', 'edgecenter')
        #if self.z_img_mode == 'everyother':
            #self.z_depth_list = list(range(0,self.Nimgs,2))
        #if self.z_img_mode == 'edgecenter' and self.z_spacing > 0:
        #    self.z_depth_list = [-self.z_spacing, 0, self.z_spacing]
        #else:
        #    self.z_depth_list = list(range(-self.z_spacing,self.z_spacing+1))
        
        self.Nimgs = config['Nimgs']
        self.z_depth_list = config['z_depth_list']

        # to transer the physical size of the imaging volume
        self.image_volume_size_px = image_volume

        #self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        x = list(range(-self.N // 2, self.N // 2))
        y = list(range(-self.N // 2, self.N // 2))
        [X, Y] = np.meshgrid(x, y)
        X = X * self.px
        Y = Y * self.px
        
        # x_slm = list(range(-self.N // 2, self.N // 2))
        # y_slm = list(range(-self.N // 2, self.N // 2))
        # [X_slm, Y_slm] = np.meshgrid(x, y)
        # X = X * self.px
        # Y = Y * self.px
        
        xx = list(range(-self.N + 1, self.N + 1))
        yy = list(range(-self.N + 1, self.N + 1))
        [XX, YY] = np.meshgrid(xx, yy)
        self.XX = XX * self.px
        self.YY = YY * self.px

        
        # initialize phase mask
        incident_gaussian = 1 * np.exp(-(np.square(X) + np.square(Y)) / (2 * self.laser_beam_FWHM ** 2))
        incident_gaussian = torch.from_numpy(incident_gaussian).type(torch.FloatTensor)
        
        # --- Lens 1 (B1) and Propagation Kernel 1 (Q1) ---
        
        C1 = (np.pi / (self.wavelength * self.focal_length_1) * (np.square(X) + np.square(Y))) % (
            2 * np.pi)  # lens function lens as a phase transformer
        B1 = np.exp(-1j * C1)
        B1 = torch.from_numpy(B1).type(torch.cfloat)
    
        # refractive index is of the medium 
        #Q1 = np.exp(1j * (np.pi * self.refractive_index / (self.wavelength * self.focal_length_1)) * (
        #            np.square(XX) + np.square(YY)))  # Fresnel diffraction equation at distance = focal length
        #self.Q1 = torch.from_numpy(Q1).type(torch.cfloat).to(device)

        # --- Lens 2 (B2) and Propagation Kernel 2 (Q2) ---
        C2 = (np.pi / (self.wavelength * self.focal_length_2) * (np.square(X) + np.square(Y))) % (2 * np.pi)
        B2 = np.exp(-1j * C2)
        B2 = torch.from_numpy(B2).type(torch.cfloat)
        
        # lens 3
        C3 = (np.pi / (self.wavelength * self.focal_length_3) * (np.square(X) + np.square(Y))) % (2 * np.pi)
        B3 = np.exp(-1j * C3)
        B3 = torch.from_numpy(B3).type(torch.cfloat)
        
        # lens 4
        C4 = (np.pi / (self.wavelength * self.focal_length_4) * (np.square(X) + np.square(Y))) % (2 * np.pi)
        B4 = np.exp(-1j * C4)
        B4 = torch.from_numpy(B4).type(torch.cfloat)
        
        # lens 5
        C5 = (np.pi / (self.wavelength * self.focal_length_5) * (np.square(X) + np.square(Y))) % (2 * np.pi)
        B5 = np.exp(-1j * C5)
        B5 = torch.from_numpy(B5).type(torch.cfloat)
        

        ## Q2 for propagation over self.focal_length_2
        #Q2_val = np.exp(1j * (np.pi * self.refractive_index / (self.wavelength * self.focal_length_2)) * (np.square(self.XX) + np.square(self.YY)))
        #self.Q2 = torch.from_numpy(Q2_val).type(torch.cfloat).to(device)
        
        # angular specturm
        self.k = 2 * self.refractive_index * np.pi / self.wavelength
       
        # phy_x = self.N * self.px  # physical width (meters)
        # phy_y = self.N * self.px  # physical length (meters)
        # obj_size = [self.N, self.N]
        # # generate meshgrid
        # Fs_x = obj_size[1] / phy_x
        # Fs_y = obj_size[0] / phy_y
        # dFx = Fs_x / obj_size[1]
        # dFy = Fs_y / obj_size[0]
        # Fx = np.arange(-Fs_x / 2, Fs_x / 2, dFx)
        # Fy = np.arange(-Fs_y / 2, Fs_y / 2, dFy)
        # alpha and beta (wavenumber components) 
        
        # Generate spatial frequencies using np.fft.fftfreq
        # This function correctly produces N frequency bins.
        # The 'd' argument is the spatial sampling interval (px).

        # Padded (2N) for accurate propagation (avoids circular convolution)
        gamma_padded = self._generate_gamma((2 * self.N, 2 * self.N))
        
        # Unpadded (N) for quick approximations or memory-constrained tasks
        gamma_unpadded = self._generate_gamma((self.N, self.N))

        h_pixel_padded = (
            self._build_fourier_pixel_transfer((2 * self.N, 2 * self.N))
            if self.pixel_transfer_enabled
            else None
        )

        # read bead defocus stack
        # Load all TIFF images sequentially 
        #bead_defocus_dir = os.path.join(training_results_dir, 'bead_defocus_imgs')
        #self.bead_defocus_imgs = load_tiff_sequence(bead_defocus_dir)
        # tiff_files = sorted([f for f in os.listdir(data_path) if f.lower().endswith('.tiff')])
        # print(f"Found {len(tiff_files)} TIFF files in {data_path}:")
        # for idx, fname in enumerate(tiff_files):
        #     img_path = os.path.join(data_path, fname)
        #     img = skimage.io.imread(img_path)
        #     self.psf_imgs.append(img)
        #     print(f"Loaded [{idx}] {fname} with shape {img.shape}")
        # print(f"Total images loaded into self.imgs: {len(self.psf_imgs)}")
        # total_bytes = sum(img.nbytes for img in self.psf_imgs)
        # print(f"self.psf_imgs memory size: {total_bytes / 1024**2:.2f} MB")
            #plt.imshow(img[center_img + -psf_keep_radius:center_img+psf_keep_radius+1,\
            #                           center_img + -psf_keep_radius:center_img+psf_keep_radius+1])
            #plt.axis('off')  # Turn off axis labels
            #plt.show()



        #self.blur = BlurLayer(device)
        #self.crop = Croplayer()
        #self.img4dto3d = imgs4dto3d(device)
        self.noise = NoiseLayer(config)
        #self.norm01 = Normalize01()
        # Convert the list of images into a single 3D numpy array first
        defocused_bead_stack_path = os.path.join(training_results_dir, self.config.get('defocused_beads_filename'))
        # how to load the mat file made with sio.savemat(defocused_bead_stack_path, {'defocus_beads': defocused_beads_np})
        defocused_beads_arr = sio.loadmat(defocused_bead_stack_path)['defocus_beads']
        print(f"Defocused bead stack loaded from {defocused_bead_stack_path} with shape {defocused_beads_arr.shape} and max {defocused_beads_arr.max()}")

        
        #---- REGISTER BUFFERS ---
        
        # 1. Register the Incident Gaussian Beam
        self.register_buffer('incident_gaussian', incident_gaussian)
        
        self.register_buffer('gpu_defocused_beads', torch.from_numpy(defocused_beads_arr).float())
        #self.register_buffer('illumination_scaling_factor', torch.tensor(self.illumination_scaling_factor).float())
        self.register_buffer('B1', B1)
        self.register_buffer('B2', B2)
        self.register_buffer('B3', B3)
        self.register_buffer('B4', B4)
        self.register_buffer('B5', B5)
        
        self.register_buffer('camera_max_adu', torch.tensor(camera_max_adu).float())
        # 3. Register Angular Spectrum Propagation Constant
        self.register_buffer('gamma_padded', gamma_padded)
        self.register_buffer('gamma_unpadded', gamma_unpadded)
        self.register_buffer('h_pixel_padded', h_pixel_padded)
        #self.register_buffer('evanescent_mask_padded', evanescent_mask_padded)
        #self.register_buffer('evanescent_mask_unpadded', evanescent_mask_unpadded)

        # 4. Register the PSF Image Library
        # This converts the list of images (self.imgs) into one 3D GPU tensor
        # Shape: [Num_PSFs, Height, Width]
        #psf_stack = np.array(self.bead_defocus_imgs).astype('float32')
        #self.register_buffer('gpu_psfs', torch.from_numpy(psf_stack))

        # 5. Register the Z-Depth List
        # This allows the forward loop to find PSF indices on the GPU
        z_depths = torch.tensor(self.config['z_depth_list']).long()
        self.register_buffer('z_depth_buffer', z_depths)

        # 6. Pre-calculate k (Wave number)
        #self.k = 2 * self.config['refractive_index'] * np.pi / self.wavelength
        
        self.to(self.device)
      
    def _generate_gamma(self, grid_size):
        """
        Generates the transfer function kernel (Gamma) in unshifted (standard FFT) layout.
        Standard FFT layout has DC (freq=0) at indices [0,0].
        """
        ny, nx = grid_size
        
        # 1. Generate frequency coordinates directly in standard FFT order
        #    fftfreq returns: [0, 1, ..., N/2-1, -N/2, ..., -1] / (d*N)
        #    This matches the output of fft2 without needing ifftshift later.
        fx = torch.fft.fftfreq(nx, d=self.px, device=self.device)
        fy = torch.fft.fftfreq(ny, d=self.px, device=self.device)
        
        # 2. Create Meshgrid (unshifted)
        FX, FY = torch.meshgrid(fx, fy, indexing='xy')
        
        # 3. Convert to Alpha/Beta (Direction Cosines)
        #    alpha = fx * lambda_medium = fx * (lambda_0 / n)
        wavelength_medium = self.wavelength / self.refractive_index
        alpha = FX * wavelength_medium
        beta  = FY * wavelength_medium
        
        # 4. Calculate Gamma (SQRT term)
        #    We separate the argument to handle evanescent waves properly
        #    Gamma = sqrt(1 - alpha^2 - beta^2)
        argument = 1 - alpha**2 - beta**2
        
        # Handle Evanescent Waves:
        # Option A (Hard Filter): Set evanescent modes to 0 (blocks them).
        # This prevents 'ringing' from high-freq noise.
        #evanescent_mask = (argument >= 0) 
        
        # Clamp to 0 just for the sqrt calculation to avoid NaNs, 
        # but we will multiply by the mask later.
        gamma = torch.sqrt(torch.clamp(argument, min=0))
        
        return gamma.float()#, evanescent_mask.float()

    def _build_fourier_pixel_transfer(self, grid_size, device=None):
        """Build Fourier-domain SLM pixel aperture & crosstalk transfer function H_pixel."""
        ny, nx = grid_size
        target_device = self.device if device is None else device
        fx = torch.fft.fftfreq(nx, d=self.px, device=target_device)
        fy = torch.fft.fftfreq(ny, d=self.px, device=target_device)
        FX, FY = torch.meshgrid(fx, fy, indexing='xy')
        period = self.slm_carrier_period_px
        f_carrier = 0.0 if period == 0.0 else 1.0 / (period * self.slm_px)
        fx_eff = FX + (f_carrier if self.slm_carrier_axis == 'x' else 0.0)
        fy_eff = FY + (f_carrier if self.slm_carrier_axis == 'y' else 0.0)
        h_pix = (
            torch.sinc(self.slm_pixel_fill_factor * self.slm_px * fx_eff)
            * torch.sinc(self.slm_pixel_fill_factor * self.slm_px * fy_eff)
        )
        if self.slm_pixel_normalize_dc and f_carrier != 0.0:
            dc_gain = torch.sinc(torch.tensor(
                self.slm_pixel_fill_factor / period,
                device=target_device,
                dtype=h_pix.dtype,
            ))
            h_pix = h_pix / dc_gain
        if self.slm_crosstalk_sigma_um > 0.0:
            sigma_m = self.slm_crosstalk_sigma_um * 1e-6
            mtf = torch.exp(-2.0 * (np.pi * sigma_m) ** 2 * (fx_eff ** 2 + fy_eff ** 2))
            if self.slm_pixel_normalize_dc and f_carrier != 0.0:
                mtf = mtf / float(np.exp(-2.0 * (np.pi * sigma_m * f_carrier) ** 2))
            h_pix = h_pix * mtf
        return h_pix.float()
        
    def circular_aperture(self, arr, max_pixel_radius=None):
        """
        Sets elements outside a centered circle to zero for a PyTorch tensor.

        Args:
            arr: A 2D square PyTorch tensor.
            max_pixel_radius: The maximum radius of the aperture in pixels. 
                              If None, defaults to the largest circle that fits the tensor.

        Returns:
            A new PyTorch tensor with elements outside the circle set to zero.
        """
        h = arr.shape[0]
        if arr.shape[1] != h:
            raise ValueError("Input tensor must be square.")

        # If no radius is provided, default to the edge of the array
        if max_pixel_radius is None:
            max_pixel_radius = h / 2.0

        center_x = (h - 1) / 2.0
        center_y = (h - 1) / 2.0

        # Create a meshgrid of coordinates (matched to the input tensor's device)
        x = torch.arange(h, device=arr.device)
        y = torch.arange(h, device=arr.device)
        xx, yy = torch.meshgrid(x, y, indexing='ij')

        # Calculate the distance from each point to the center in pixels
        distances = torch.sqrt((xx - center_x)**2 + (yy - center_y)**2)

        # Create a mask where True indicates points inside the valid radius
        mask = distances <= max_pixel_radius

        return mask
    
    def _visualize_step(self,title, tensor):
        arr = tensor.cpu().detach().numpy()
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.title(f"{title} - Phase")
        plt.imshow(np.angle(arr), cmap='twilight')
        plt.colorbar()
        plt.subplot(1, 2, 2)
        plt.title(f"{title} - Magnitude")
        plt.imshow(np.abs(arr), cmap='viridis')
        plt.colorbar()
        plt.tight_layout()
        # save the figure
        dtm = datetime.now().strftime("%Y%m%d-%H%M%S")
        fig_path = os.path.join(self.config.get('training_results_dir', "./"),f"{title}_{dtm}.png")
        plt.savefig(fig_path)
        plt.show(block=False)
        
    @staticmethod
    def _visualize_real(title, tensor):
        arr = tensor.cpu().detach().numpy()
        plt.figure(figsize=(6, 5))
        plt.title(title)
        plt.imshow(arr, cmap='viridis')
        plt.colorbar()
        plt.tight_layout()
        plt.show(block=False)
        
    def check_sampling_limit(self, z_pixels, grid_size, verbose=False):
        """
        Checks if the propagation distance causes aliasing in the transfer function.
        Based on the criteria: z_crit = (N * dx^2) / lambda
        
        Args:
            z_pixels (float): Propagation distance in pixels.
            grid_size (tuple): (ny, nx) of the grid (use the PADDED size!).
            verbose (bool): If True, prints a warning message.
            
        Returns:
            bool: True if safe, False if aliasing is likely.
        """
        ny, nx = grid_size
        
        # Use the smallest dimension for the most conservative limit
        N = min(ny, nx)
        
        # Convert z from pixels to meters for calculation
        z_meters = z_pixels * self.px
        
        # Calculate Critical Distance (Safe Limit)
        # Formula: z_max = (N * dx^2) / lambda
        # This ensures the phase change between frequency pixels is < pi at the Nyquist edge.
        wavelength_medium = self.wavelength / self.refractive_index
        z_crit = (N * (self.px ** 2)) / wavelength_medium
        
        is_safe = z_meters < z_crit
        
        if verbose:
            print(verbose)
            status = "SAFE" if is_safe else "WARNING: ALIASING LIKELY"
            print(f"--- ASM Sampling Check ---")
            print(f"Prop Distance: {z_meters*1e3:.4f} mm")
            print(f"Critical Limit: {z_crit*1e3:.4f} mm")
            print(f"Status: {status}")
            
            if not is_safe:
                print(f"  -> You are at {z_meters / z_crit * 100:.1f}% of the limit.")
                print(f"  -> Suggestion: Use 'Band-Limited ASM' or switch to Fresnel propagation.")
                    
        return is_safe
     
    def angular_spectrum_propagation(self, input_field, z, pad=True, debug=False, r_pinhole = None, return_power_audit=False, apply_pixel_transfer=False):
        """
        ASM propagation.
        Args:
            input_field (torch.Tensor): Complex field (..., H, W).
            z (float): Propagation distance in PIXELS.
        """
        if debug:
            self.debug_asm = False
        #print(f"DEBUG PARAMETER RECEIVED AS: {debug}")
        
        
        # Handle dimensions
        *batch_dims, ny, nx = input_field.shape
        if pad:
            # Pad to double size (2*N) to avoid circular convolution artifacts
            pad_x = nx // 2
            pad_y = ny // 2
            # F.pad expects (left, right, top, bottom)
            padded_field = torch.nn.functional.pad(input_field, (pad_x, pad_x, pad_y, pad_y))
        else:
            padded_field = input_field

        # 1. FFT (Standard layout)
        fft_field = torch.fft.fft2(padded_field)

        # 2. Select correct pre-computed kernels
        # Ensure these are broadcastable against batch_dims if needed
        if pad:
            gamma = self.gamma_padded
            grid_size = (2 * self.N, 2 * self.N)
            #mask = self.evanescent_mask_padded
        else:
            gamma = self.gamma_unpadded
            grid_size = (self.N, self.N)
            #mask = self.evanescent_mask_unpadded

        # 3. Create Transfer Function
        # z is in pixels, convert to meters
        prop_dist = z * self.px 
        
        # H = exp(j * k_medium * gamma * z) * mask
        # Ensure self.k includes refractive index: k = 2*pi*n/lambda_0
        phase = 1j * self.k * gamma * prop_dist
        if r_pinhole is not None:
            grid_y, grid_x = grid_size

            # 1. Generate frequency coordinates directly in standard FFT order
            #    fftfreq returns: [0, 1, ..., N/2-1, -N/2, ..., -1] / (d*N)
            #    This matches the output of fft2 without needing ifftshift later.
            fx = torch.fft.fftfreq(grid_x, d=self.px, device=self.device)
            fy = torch.fft.fftfreq(grid_y, d=self.px, device=self.device)
        
            # 2. Create Meshgrid (unshifted)
            FX, FY = torch.meshgrid(fx, fy, indexing='xy')
            f_max = (r_pinhole * self.focal_length_3) / (self.wavelength * self.focal_length_2 * self.focal_length_4)
            F_radius = torch.sqrt(FX**2 + FY**2)
            H_LP = (F_radius <= f_max).float()
            H = torch.exp(phase) * H_LP
            
        else:
            H = torch.exp(phase) #* mask

        if apply_pixel_transfer and getattr(self, 'pixel_transfer_enabled', False):
            h_pix = getattr(self, 'h_pixel_padded', None)
            if not pad or h_pix is None or tuple(h_pix.shape) != tuple(H.shape[-2:]) or h_pix.device != H.device:
                h_pix = self._build_fourier_pixel_transfer(tuple(H.shape[-2:]), device=H.device)
            H = H * h_pix

        # if debug:
        #     # Visualization logic (using fftshift for human readability)
        #     pass 

        # 4. Apply Transfer Function & Inverse FFT
        U_prime = fft_field * H
        if debug:
            # save the figure
            #if r_pinhole is not None:
            #    self._visualize_step("H_LP", torch.fft.fftshift(H_LP))
            #self._visualize_step("H", torch.fft.fftshift(H))
            self._visualize_step("fft_field", torch.fft.fftshift(fft_field[0][0]))
            #self._visualize_step("U_prime", torch.fft.fftshift(U_prime[0][0]))
        output_padded = torch.fft.ifft2(U_prime)

        # 5. Crop
        if pad:
            cy, cx = output_padded.shape[-2:] # Use last two dims
            start_y = cy // 2 - ny // 2
            start_x = cx // 2 - nx // 2
            # Crop preserving batch dimensions
            output_field = output_padded[..., start_y:start_y+ny, start_x:start_x+nx]
        else:
            output_field = output_padded
            
        # calculate size of padded field for check sampling
        grid_size = (ny * (2 if pad else 1), nx * (2 if pad else 1))
        
        self.check_sampling_limit(z, grid_size, verbose=debug)
        
        if return_power_audit:
            # Scalar sampled-field L2 accounting. Return the exact same field;
            # diagnostic detaches cannot change its differentiable forward path.
            power=lambda field:field.detach().abs().square().sum(dtype=torch.float64)*self.px**2
            audit=dict(input_power=power(input_field),full_output_power=power(output_padded),
                       cropped_output_power=power(output_field),
                       spectral_output_power=power(U_prime)/(padded_field.shape[-2]*padded_field.shape[-1]),
                       z_pixels=float(z),pixel_size_m=float(self.px))
            return output_field,audit
        return output_field
    
        
    # def angular_spectrum_propagation_old(self, input_field, z, debug=False):
    #     """
    #     Angular spectrum propagation for a given output_layer and z pixel distance.

    #     Args:
    #         output_layer (torch.Tensor): The complex field to propagate.
    #         z (float or int): The z pixel distance for propagation.

    #     Returns:
    #         torch.Tensor: The propagated intensity (real-valued).
    #     """
    #     # Step 1: FFT2
    #     fft2_field = torch.fft.fft2(input_field)
    #     if debug:
    #         self._visualize_step("FFT2(output_layer)", fft2_field)
            
            
    #     # Step 2: Propagation kernel
    #     prop_kernel = torch.exp(1j * self.k * self.gamma_unpadded * z * self.px)
        
    #     if debug:
    #      self._visualize_step("Propagation Kernel", prop_kernel)
         
    #      # Step 3: FFTSHIFT
    #     prop_kernel_shift = torch.fft.fftshift(prop_kernel)
    #     if debug:
    #         self._visualize_step("FFTSHIFT(prop_kernel)", prop_kernel_shift)
         
    #     # Step 4: Multiply
    #     mult = fft2_field * prop_kernel_shift
    #     if debug:
    #         self._visualize_step("Multiplied Spectrum", mult)
            
    #     # # Step 5: IFFTSHIFT
    #     # ifftshifted = torch.fft.ifftshift(mult)
    #     # if debug:
    #     #     self._visualize_step("IFFTSHIFT(Multiplied)", ifftshifted)
            
    #     # Step 6: IFFT2
    #     U1 = torch.fft.ifft2(mult)
    #     if debug:
    #         self._visualize_step("IFFT2", U1)
    #         self._visualize_real("Intensity (real(U1 * conj(U1)))", torch.real(U1 * torch.conj(U1)))
        
    #     #U1_old = torch.fft.ifft2(
    #     #        torch.fft.fft2(output_layer)
    #     #        * torch.fft.fftshift(torch.exp(1j * self.k * self.gamma_cust * z * self.px))
    #     #)
        
    #     #if debug:
    #     #    self._visualize_step("U1_old", U1_old)
    #     #    self._visualize_real("Intensity (real(U1_old * conj(U1_old)))", torch.real(U1_old * torch.conj(U1_old)))
    #     #U1 = torch.real(U1 * torch.conj(U1))
    #     return U1
    

    # def angular_spectrum_propagation_padded(self, input_field, z, debug=False):
    #     """
    #     Angular spectrum propagation with 2x zero-padding to prevent aliasing.
    #     """
    #     # Get original dimensions
    #     h, w = input_field.shape[-2:]
        
    #     # Step 0: Zero-pad to double the size (2H, 2W)
    #     # This prevents the circular convolution wrap-around artifacts
    #     pad_h, pad_w = h // 2, w // 2
    #     padded_field = F.pad(input_field, (pad_w, pad_w, pad_h, pad_h), mode='constant', value=0)
        
    #     # Step 1: FFT2 of padded field
    #     fft2_field = torch.fft.fft2(padded_field)
        
    #     # Step 2: Propagation kernel
    #     # Note: Ensure self.gamma_cust and self.px are recalculated/scaled 
    #     # if they depend on the grid size/sampling frequency.
    #     # We assume self.px and self.gamma_cust match the padded dimensions here.
    #     prop_kernel = torch.exp(1j * self.k * self.gamma_padded * z * self.px)
        
    #     # Step 3: FFTSHIFT Kernel
    #     prop_kernel_shift = torch.fft.fftshift(prop_kernel)
        
    #     # Step 4: Multiply
    #     mult = fft2_field * prop_kernel_shift
        
    #     # Step 5: IFFT2
    #     U_padded = torch.fft.ifft2(mult)
        
    #     # Step 6: Crop back to original size
    #     # Removing the padding to return the field in the original dimensions
    #     U1 = U_padded[..., pad_h : pad_h + h, pad_w : pad_w + w]
        
    #     if debug:
    #         self._visualize_step("Padded Field", padded_field)
    #         self._visualize_step("IFFT2 (Padded)", U_padded)
    #         self._visualize_real("Final Intensity", torch.real(U1 * torch.conj(U1)))
            
    #     return U1
    
    def fresnel_propagation(self, input_img, z, debug=False):
        """
        Fresnel propagation for a given input_img and z pixel distance.

        Args:
            input_img (torch.Tensor): The complex field to propagate.
            z (float or int): The z pixel distance for propagation.
            debug (bool, optional): If True, visualizes intermediate steps for debugging. Defaults to False.

        Returns:
            torch.Tensor: The propagated intensity (real-valued).
        """
        
        Q = np.exp(1j * self.k / (2 * z * self.px) * (
                    np.square(self.XX) + np.square(self.YY)))  # Fresnel diffraction equation
        Q = torch.from_numpy(Q).type(torch.cfloat).to(input_img.device)

        if debug:
            # Visualize the phase and magnitude of Q for debugging
            Q_np = Q.cpu().numpy()
            plt.figure(figsize=(12, 5))
            plt.subplot(1, 2, 1)
            plt.title("Phase of Q")
            plt.imshow(np.angle(Q_np), cmap='twilight')
            plt.colorbar()
            plt.subplot(1, 2, 2)
            plt.title("Magnitude of Q")
            plt.imshow(np.abs(Q_np), cmap='viridis')
            plt.colorbar()
            plt.tight_layout()
            plt.show(block=False)
        
        Uo_pad = F.pad(input_img, (0, self.N, 0, self.N), 'constant', 0) # padded to interpolate with fft
        
        if debug:
            # Visualize the phase and magnitude of Uo_pad for debugging
            Uo_pad_np = Uo_pad.cpu().detach().numpy()
            plt.figure(figsize=(12, 5))
            plt.subplot(1, 2, 1)
            plt.title("Phase of Uo_pad")
            plt.imshow(np.angle(Uo_pad_np), cmap='twilight')
            plt.colorbar()
            plt.subplot(1, 2, 2)
            plt.title("Magnitude of Uo_pad")
            plt.imshow(np.abs(Uo_pad_np), cmap='viridis')
            plt.colorbar()
            plt.tight_layout()
            plt.show(block=False)

        U1 = torch.fft.ifft2(torch.fft.fft2(Uo_pad) * torch.fft.fft2(Q)) # light directly incident of the lens
        
        if debug:
            # Visualize the phase and magnitude of U1 for debugging
            U1_np = U1.cpu().detach().numpy()
            plt.figure(figsize=(12, 5))
            plt.subplot(1, 2, 1)
            plt.title("Phase of U1")
            plt.imshow(np.angle(U1_np), cmap='twilight')
            plt.colorbar()
            plt.subplot(1, 2, 2)
            plt.title("Magnitude of U1")
            plt.imshow(np.abs(U1_np), cmap='viridis')
            plt.colorbar()
            plt.tight_layout()
            plt.show(block=False)
        #check if there are two singeltons in U1
        
        U1_cropped = U1[...,-self.N:, -self.N:]
        #U1_intensity = torch.real(U1_cropped * torch.conj(U1_cropped))
        

        return U1_cropped
    
    def get_zernike_phase(grid_size, pixel_size, beam_radius, c5, c13, device="cuda"):
        # 1. Create Coordinate Grid in Torch
        coords = torch.linspace(-grid_size/2, grid_size/2, grid_size, device=device) * pixel_size
        Y, X = torch.meshgrid(coords, coords, indexing='ij')

        # 2. Polar Coordinates
        r = torch.sqrt(X**2 + Y**2)
        theta = torch.atan2(Y, X)
        rho = r / beam_radius
        
        # 3. Define Zernike Functions (Differentiable)
        # Z5: Astigmatism
        z5 = torch.sqrt(torch.tensor(6.0)) * (rho**2) * torch.sin(2 * theta)
        # Z13: Spherical
        z13 = torch.sqrt(torch.tensor(5.0)) * (6 * rho**4 - 6 * rho**2 + 1)
        
        # 4. Wavefront Calculation (in Radians)
        # Applying coefficients (W = c5*z5 + c13*z13) then converting to rads (2*pi)
        phase_rad = (c5 * z5 + c13 * z13) * 2 * torch.pi
        
        # 5. Apply Pupil Mask (rho <= 1)
        pupil_mask = (rho <= 1.0).float()
        return phase_rad * pupil_mask
    
    def against_lens(self, phase_mask):
        Ta = torch.exp(1j * phase_mask) # amplitude transmittance (in our case the slm reflectance)
        Ta = Ta[None, None, :] 
        Ul = self.incident_gaussian * Ta # light directly behind the SLM (or in our case reflected from the SLM)
        Ul_prime = Ul * self.B1 # light after the lens
        output_layer = self.fresnel_propagation(Ul_prime, self.focal_length_1/self.px, debug=False) # light at the back focal plane of the lens
        #Ul_prime_pad = F.pad(Ul_prime, (self.N//2, self.N//2, self.N//2, self.N//2), 'constant', 0) # padded to interpolate with fft
        #Uf = torch.fft.ifftshift(torch.fft.ifft2(torch.fft.fft2(Ul_prime_pad) * torch.fft.fft2(self.Q1))) # light at the back focal plane of the lens   
        #output_layer = Uf[:, :, self.N // 2:3 * self.N // 2, self.N // 2:3 * self.N // 2]
        return output_layer

    def fourier_lens(self, phase_mask):
        Ta = torch.exp(1j * phase_mask) # amplitude transmittance (in our case the slm reflectance)
        Uo = self.incident_gaussian * Ta # light directly behind the SLM (or in our case reflected from the SLM)
        Ul = self.angular_spectrum_propagation(Uo, self.focal_length_1/self.px) # light directly infront of the lens
        Ul_prime = Ul * self.B1 # light after the lens
        Uf = self.angular_spectrum_propagation(Ul_prime, self.focal_length_1/self.px) # light at the back focal plane of the lens
        output_layer = Uf[None, None, :, :] # light at the back focal plane of the lens
        return output_layer

    def lensless(self, phase_mask):
        Ta = torch.exp(1j * phase_mask) # amplitude transmittance (in our case the slm reflectance)
        Ta = Ta[None, None, :]
        Uo = self.incident_gaussian * Ta # light directly behind the SLM (or in our case reflected from the SLM)
        output_layer = self.angular_spectrum_propagation(
            Uo,
            self.lensless_prop_distance/self.px,
            pad=True,
            apply_pixel_transfer=getattr(self, 'pixel_transfer_enabled', False),
        ) # infront of lens
        return output_layer
    
    def sample_4f(self, phase_mask):
        """
        phase_mask: The base phase (e.g., lens or target hologram)
        """
        # 1. Generate the Aberration Correction
        # These coefficients should ideally be class attributes or passed as args
        if self.aberration:
            aberration_phase = self.get_zernike_phase(
                grid_size=phase_mask.shape[-1], 
                pixel_size=self.px, 
                beam_radius=self.laser_beam_FWHM*1e6, # microns
                c5=self.config['c5'], 
                c13=self.config['c13'],
                device=phase_mask.device
            )

            # 2. Combine and convert to complex transmittance
            # Total Phase = Base Phase + Aberration Correction
            total_phase = phase_mask + aberration_phase
        else:
            total_phase = phase_mask
        Ta = torch.exp(1j * total_phase) 
        
        Ta = Ta[None, None, :] # Add Batch/Channel dims if needed

        if self.aperature:
            safe_radius_px = 2 * get_max_aperture_radius_pixels(
                self.wavelength, self.lensless_prop_distance, self.slm_px
            )
            aperture = self.circular_aperture(self.incident_gaussian, max_pixel_radius=safe_radius_px)
        else:
            aperture = torch.ones_like(self.incident_gaussian)

        # 3. Final Field Calculation
        Uo = self.incident_gaussian * Ta * aperture
        if self.config['angular_spectrum_method'] == True:
            r_pinhole = self.config.get("lowpass_pinhole_radius_mm", 0) * 1e-3  # Convert mm to meters) # infront of lens
            apply_pix = getattr(self, 'pixel_transfer_enabled', False)
            if r_pinhole > 0:
                print("Applying low-pass pinhole filter in the Fourier domain.")
                output_layer = self.angular_spectrum_propagation(
                    Uo,
                    self.lensless_prop_distance/self.px,
                    pad=True,
                    debug=self.debug_asm,
                    r_pinhole=r_pinhole,
                    apply_pixel_transfer=apply_pix,
                )
            else:
                output_layer = self.angular_spectrum_propagation(
                    Uo,
                    self.lensless_prop_distance/self.px,
                    pad=True,
                    debug=self.debug_asm,
                    apply_pixel_transfer=apply_pix,
                )
        else:
            output_layer = self.fresnel_propagation(Uo, self.lensless_prop_distance/self.px) # infront of lens
        return output_layer

    
    def fourf(self, phase_mask, pad):
        Ta = torch.exp(1j * phase_mask).to(phase_mask.device) # amplitude transmittance (in our case the slm reflectance)
        Uo = self.incident_gaussian * Ta # light directly behind the SLM (or in our case reflected from the SLM)
        Ul1 = self.angular_spectrum_propagation(Uo, self.focal_length_1/self.px,pad=pad) # light directly infront of the lens
        Ul1_prime = Ul1 * self.B1 # light after the lens
        Ul2 = self.angular_spectrum_propagation(Ul1_prime, (self.focal_length_1+self.focal_length_2)/self.px,pad=pad) # light at the back focal plane of the lens
        #Ul2 = self.angular_spectrum_propagation(Uf1, self.focal_length_2) # light directly infront of the lens
        Ul2_prime = Ul2 * self.B2 # light after the 2nd lens
        Uf2 = self.angular_spectrum_propagation(Ul2_prime, self.focal_length_2/self.px,pad = pad) # light at the back focal plane of the lens
        output_layer = Uf2[None, None, :, :] # light at the back focal plane of the lens
       
        return output_layer
    
    def fourfplus(self, phase_mask):
        Ta = torch.exp(1j * phase_mask).to(phase_mask.device) # amplitude transmittance (in our case the slm reflectance)
        Uo = self.incident_gaussian * Ta # light directly behind the SLM (or in our case reflected from the SLM)
        Ul1 = self.angular_spectrum_propagation(Uo, self.focal_length_1/self.px,pad=True) # light directly infront of the lens
        Ul1_prime = Ul1 * self.B1 # light after the lens
        Ul2 = self.angular_spectrum_propagation(Ul1_prime, (self.focal_length_1+self.focal_length_2)/self.px,pad=True) # light at the back focal plane of the lens
        #Ul2 = self.angular_spectrum_propagation(Uf1, self.focal_length_2) # light directly infront of the lens
        Ul2_prime = Ul2 * self.B2 # light after the 2nd lens
        Uf2 = self.angular_spectrum_propagation(Ul2_prime, (self.focal_length_2+self.extra_prop_distance)/self.px,pad = True) # light at the back focal plane of the lens
        output_layer = Uf2[None, None, :, :] # light at the back focal plane of the lens
       
        return output_layer
    
    def lazy_fourf(self, phase_mask):
        # 1. Interpolate the Phase Angles (Radians)
        # Note: We interpolate the angles directly because it's a "phase mask", 
        # not a complex field yet.
        phase_mask_scaled = F.interpolate(
            phase_mask[None, None, :, :], 
            scale_factor=self.scale_factor, 
            mode='bicubic', 
            align_corners=False,
            recompute_scale_factor=True
            )   
        
        # 2. Convert to Optical Field (Amplitude is 1.0)
        Ta = torch.exp(1j * phase_mask_scaled).to(phase_mask.device) 
        
        # 3. Apply Geometric Correction ONLY
        # We don't need to sum anything. The energy change is purely due to 
        # magnification M. The correction factor is 1/|M|.
        # Assuming you have self.mag or can derive it from scale_factor:
        
        # If scale_factor includes the pixel ratio: scale = M * (px1/px2)
        # We need correction = 1/|M|
        # Let's derive M from scale_factor if you don't store it:
        # |M| = scale_factor * (self.px / self.slm_px)
        
        correction = 1.0 / self.magnification_factor
        
        # 4. Compute Output
        # The correction scales the field amplitude to conserve energy
        U1 = self.incident_gaussian * Ta * correction
        
        U2 = self.angular_spectrum_propagation(U1, self.extra_prop_distance/self.px, pad=True)
        
        # now propagate the light through free space
        
        return U2
    
    def fivef(self, phase_mask):
        Ta = torch.exp(1j * phase_mask) # amplitude transmittance (in our case the slm reflectance)
        Uo = self.incident_gaussian * Ta # light directly behind the SLM (or in our case reflected from the SLM)
        Ul1 = self.angular_spectrum_propagation(Uo, self.focal_length_1/self.px, debug = False) # light directly infront of the lens
        Ul1_prime = Ul1 * self.B1 # light after the lens
        Ul2 = self.angular_spectrum_propagation(Ul1_prime, (self.focal_length_1+self.focal_length_2)/self.px, debug = False) # light at the back focal plane of the lens
        #Ul2 = self.angular_spectrum_propagation(Uf1, self.focal_length_2) # light directly infront of the lens
        Ul2_prime = Ul2 * self.B2 # light after the 2nd lens
        Ul3 = self.angular_spectrum_propagation(Ul2_prime, (self.focal_length_2+self.focal_length_3)/self.px, debug = False) # light at the back focal plane of the lens
        Ul3_prime = Ul3 * self.B3 # light after the 3rd lens
        Uf3 = self.angular_spectrum_propagation(Ul3_prime, self.focal_length_3/self.px, debug = False) # light at the back focal plane of the lens
        output_layer = Uf3[None, None, :, :] # light at the back focal plane of the lens
       
        return output_layer
    
    def ninef(self, phase_mask):
        Ta = torch.exp(1j * phase_mask) # amplitude transmittance (in our case the slm reflectance)
        Uo = self.incident_gaussian * Ta # light directly behind the SLM (or in our case reflected from the SLM)
        Ul1 = self.angular_spectrum_propagation(Uo, self.focal_length_1/self.px, debug = False) # light directly behind the lens
        Ul1_prime = Ul1 * self.B1 # light after the lens
        Ul2 = self.angular_spectrum_propagation(Ul1_prime, (self.focal_length_1+self.focal_length_2)/self.px, debug = False) 
        Ul2_prime = Ul2 * self.B2 # light after the 2nd lens
        Ul3 = self.angular_spectrum_propagation(Ul2_prime, (self.focal_length_2+self.focal_length_3)/self.px, debug = False) 
        Ul3_prime = Ul3 * self.B3 # light after the 3rd lens
        Ul4 = self.angular_spectrum_propagation(Ul3_prime, (self.focal_length_3+self.focal_length_4)/self.px, debug = False) 
        Ul4_prime = Ul4 * self.B4 # light after the 4th ens
        Ul5 = self.angular_spectrum_propagation(Ul4_prime, (self.focal_length_4+self.focal_length_5)/self.px, debug = False) 
        Ul5_prime = Ul5 * self.B5 # light after the 5th lens
        Uf5 = self.angular_spectrum_propagation(Ul5_prime, self.focal_length_5/self.px, debug = False) 
        output_layer = Uf5[None, None, :, :] 
       
        return output_layer
    
    
    def test_fourf(self, input_field):
        Ul1 = self.angular_spectrum_propagation(input_field, self.focal_length_1/self.px, debug = False) # light directly infront of the lens
        Ul1_prime = Ul1 * self.B1 # light after the lens
        Ul2 = self.angular_spectrum_propagation(Ul1_prime, (self.focal_length_1 + self.focal_length_2)/self.px, debug = False) # light at the back focal plane of the lens
        #Ul2 = self.angular_spectrum_propagation(Uf1, self.focal_length_2) # light directly infront of the lens
        Ul2_prime = Ul2 * self.B2 # light after the 2nd lens
        Uf2 = self.angular_spectrum_propagation(Ul2_prime, self.focal_length_2/self.px, debug = False)
        return Uf2
    

    @staticmethod
    def standardize_and_scale(img):
        """
        Standardizes and scales input to a 16-bit range (0-65535).
        - If Torch Tensor: Returns Float Tensor (preserves gradients).
        - If NumPy Array: Returns uint16 Array.
        """
        if isinstance(img, torch.Tensor):
            # --- Torch Logic (Gradients Preserved) ---
            img_min = img.min()
            img_max = img.max()
            
            denom = img_max - img_min
            if denom > 1e-12: # Using a small epsilon for stability
                # Scale to 0-65535 but keep as float
                return (img - img_min) / denom * 65535.0
            
            return torch.zeros_like(img)

        elif isinstance(img, np.ndarray):
            # --- NumPy Logic ---
            img_min = img.min()
            img_max = img.max()
            
            denom = img_max - img_min
            if denom > 1e-12:
                img_scaled = (img - img_min) / denom
                return (img_scaled * 65535).astype(np.uint16)
            
            return np.zeros_like(img, dtype=np.uint16)

        else:
            raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(img)}")
    
    def _compute_core_propagation(self, initial_field: np.ndarray, z_range_px: tuple, y_slice_px: tuple, asm: bool = True):
        """
        CORE PHYSICS: Propagates the field and calculates the 3D intensity volume,
        the 2D cross-section profile, and the 2D column sums. No file I/O.
        """
        z_min_px, z_max_px, z_step = z_range_px
        y_min_px, y_max_px = y_slice_px
        
        num_z_steps = len(range(z_min_px, z_max_px, z_step))
        height, width = initial_field.shape
        
        cross_section_profile = torch.zeros((num_z_steps, y_max_px - y_min_px))
        intensity_at_z = torch.zeros((num_z_steps, height, width))

        # 1. Propagate and calculate intensity
        for i, z_px in enumerate(range(z_min_px, z_max_px, z_step)):
            if z_px == 0:
                z_px = 1.0e-3 # avoid zero division
        
            if asm:
                output_field = self.angular_spectrum_propagation(initial_field, z_px, pad=self.pad_4f)
            else:
                output_field = self.fresnel_propagation(initial_field, z_px)
            
            intensity_at_z[i] = torch.real(output_field * torch.conj(output_field))

            # Extract the central 1D slice along the y-axis
            center_row_idx = height // 2
            center_col_idx = width // 2
            cross_section_profile[i, :] = intensity_at_z[i][center_row_idx, center_col_idx + y_min_px : center_col_idx + y_max_px]
        
        # 2. Standardize intensity (as in original code)
        intensity_at_z = self.standardize_and_scale(intensity_at_z[:])
        
        # 3. Calculate column sums from the standardized intensity
        P_slice = intensity_at_z[:, :, center_col_idx + y_min_px : center_col_idx + y_max_px]
        # Convert to numpy if it's a tensor for standard np operations
            
        column_sums_32 = torch.sum(P_slice, axis=1, dtype=torch.float32)
        
        # Normalize and cast to uint16
        p_min, p_max = column_sums_32.min(), column_sums_32.max()
        normalized = (column_sums_32 - p_min) / (p_max - p_min) if (p_max - p_min) > 0 else column_sums_32
        column_sums_image = (normalized * 65535).float()

        return intensity_at_z, cross_section_profile, column_sums_image

    def _save_outputs_to_disk(self, intensity_at_z, column_sums_image, output_folder, z_range_px):
        """
        CORE I/O: Handles all saving of TIFFs and plotting.
        """
        z_min_px, z_max_px, z_step = z_range_px
        output_beam_sections_dir = os.path.join(output_folder, "beam_sections")
        os.makedirs(output_beam_sections_dir, exist_ok=True)
        
        # --- CONVERSION LOGIC ---
        # Convert Torch Tensors to NumPy uint16 for disk storage
        if isinstance(intensity_at_z, torch.Tensor):
            # Detach from graph, move to CPU, convert to numpy, then scale/cast
            intensity_at_z = intensity_at_z.detach().cpu().numpy().astype(np.uint16)
        
        if isinstance(column_sums_image, torch.Tensor):
            column_sums_image = column_sums_image.detach().cpu().numpy()
        # ------------------------

        # 1. Save individual Z-step intensity images
        for i, z_px in enumerate(range(z_min_px, z_max_px, z_step)):
            z_mm = z_px * self.px * 1.0e3
            save_path = os.path.join(output_beam_sections_dir, f'intensity_{i:04d}_{z_mm:.2f}.tiff')
            
            # Now intensity_at_z[i] is guaranteed to be a NumPy array
            skimage.io.imsave(save_path, intensity_at_z[i], check_contrast=False)
            
        # 2. Visualize and save column sums plot
        column_visual_path = os.path.join(output_folder, 'column_sums_visualization.png')
        plt.figure(figsize=(12, 6))
        plt.imshow(column_sums_image, aspect='auto', cmap='viridis')
        plt.colorbar(label='')
        plt.title('Beam profile collapsed in the dithering axis')
        plt.xlabel('y(mm)')
        plt.ylabel('z(mm)')
        plt.savefig(column_visual_path) 
        plt.close()

    # =====================================================================
    # PUBLIC API FUNCTIONS
    # =====================================================================

    def get_column_sums_array(self, initial_field: np.ndarray, z_range_px: tuple, y_slice_px: tuple, asm: bool = True) -> np.ndarray:
        """
        FAST ROUTE: Calculates and returns ONLY the column_sums_image array.
        Does not plot anything or save any files to disk.
        """
        print("Calculating column sums array (no saving/plotting)...")
        _, _, column_sums_image = self._compute_core_propagation(initial_field, z_range_px, y_slice_px, asm)
        return column_sums_image

    def generate_beam_cross_section(self, initial_field: np.ndarray, output_folder: str, z_range_px: tuple, y_slice_px: tuple, asm: bool = True):
        """
        FULL ROUTE: Calculates arrays, returns them, and saves everything 
        (TIFFs and plots) to the specified output folder.
        """
        print("Generating beam cross-section and saving outputs...")
        intensity_at_z, cross_section_profile, column_sums_image = self._compute_core_propagation(
            initial_field, z_range_px, y_slice_px, asm
        )
        
        self._save_outputs_to_disk(intensity_at_z, column_sums_image, output_folder, z_range_px)
        
        print("Cross-section generation and saving complete.")
        return cross_section_profile, column_sums_image, intensity_at_z

    @staticmethod
    def expand_matrix_kron_torch(matrix, scale_factor):
        """
        Expands a matrix by a given scale factor using the Kronecker product.
        This function works with torch.autograd.
        """
        # Create the block tensor of ones.
        # The dtype must match the input matrix's dtype for autograd to work smoothly.
        block = torch.ones(scale_factor, scale_factor, dtype=matrix.dtype, device=matrix.device)
        
        # Compute the Kronecker product.
        expanded_matrix = torch.kron(matrix, block)
        return expanded_matrix
    
    def upsample_pixel_size(matrix, scale_factor):
        return matrix.repeat_interleave(scale_factor, dim=0).repeat_interleave(scale_factor, dim=1)

    def forward(self, phase_mask, xyz):
        Nbatch, Nemitters = xyz.shape[0], xyz.shape[1]
        if not self.lens_approach == 'lazy_4f':
            if self.phase_mask_upsample_factor > 1:
                phase_mask_upsampled = self.expand_matrix_kron_torch(phase_mask, self.phase_mask_upsample_factor)
            else:
                phase_mask_upsampled = phase_mask
        """    
        if self.lens_approach == 'fresnel':
            mask_param = self.incident_gaussian * torch.exp(1j * phase_mask_upsampled)
            mask_param = mask_param[None, None, :]
            #multiply the mask with the phase function of the lens (B1)
            B1 = self.B1 * mask_param

            # AG - Need to check if the FFT will be faster if padded to 1024
            # pad_to_power_2 = NextPowerOfTwo(B1.shape[0])-B1.shape[0]
            
            E1 = F.pad(B1, (self.N//2, self.N//2, self.N//2, self.N//2), 'constant', 0)
            # Goodman book equation 4-14, convolution method - lens kernel (Q1) and the image after mask and lens function (E2)
            E2 = torch.fft.ifftshift(torch.fft.ifft2(torch.fft.fft2(E1) * torch.fft.fft2(self.Q1)))
            output_layer = E2[:, :, self.N // 2:3 * self.N // 2, self.N // 2:3 * self.N // 2]
        """
        if self.lens_approach == 'against_lens':
            output_layer = self.against_lens(phase_mask_upsampled)
            
        elif self.lens_approach == 'fourier_lens' or self.lens_approach == 'convolution':
            output_layer = self.fourier_lens(phase_mask_upsampled)
            
        elif self.lens_approach == 'lensless':
            output_layer = self.lensless(phase_mask_upsampled)
            # propagate to prop distance  pixels infront of lens
        
        elif self.lens_approach == 'sample_4f':
            output_layer = self.sample_4f(phase_mask_upsampled)
            
        elif self.lens_approach == '5f':
            output_layer = self.fivef(phase_mask_upsampled)
                
        elif self.lens_approach == '4f':
            output_layer = self.fourf(phase_mask_upsampled, self.pad_4f)
            
        elif self.lens_approach == '4f_plus':
            output_layer = self.fourfplus(phase_mask_upsampled)
            
        elif self.lens_approach == 'lazy_4f':
            output_layer = self.lazy_fourf(phase_mask) 
               
        elif self.lens_approach == '9f':
            output_layer = self.ninef(phase_mask_upsampled)
            
        else:
            raise ValueError('lens approach not supported')
            
        self.counter += 1
        
        
        if self.conv3d == False:
            # make a 4D tensor to store the 2D images
            imgs3D = torch.zeros(Nbatch, self.Nimgs, self.image_volume_size_px[0], self.image_volume_size_px[1]).type(torch.FloatTensor).to(phase_mask.device)
        elif self.conv3d == True and self.Nimgs > 1:
            #make a 5D tensor to store the 3D images
            imgs3D = torch.zeros(Nbatch, 1, self.Nimgs, self.image_volume_size_px[0], self.image_volume_size_px[1]).type(torch.FloatTensor).to(phase_mask.device)
        else:
            raise ValueError('Nimgs must be > 1 to use conv3d')
        # find all of the unique x values and compute intensity where x = xyz[i, j, 0].type(torch.LongTensor) - self.image_volume_size_px[0]//2 
        # x = xyz[i, j, 0].type(torch.LongTensor) - self.image_volume_size_px[0]//2
        
        if xyz.shape[-1] not in (3, 4):
            raise ValueError('Emitter rows must be [x,y,z] or [x,y,z,relative_strength]')
        if xyz.shape[-1] == 4 and (not torch.isfinite(xyz[..., 3]).all() or (xyz[..., 3] < 0).any()):
            raise ValueError('Emitter strengths must be finite and nonnegative')
        # One illumination calculation per emitter, shared by all detection planes.
        # The sample and beam remain fixed; only detection defocus changes.
        for i in range(Nbatch):
            for j in range(Nemitters):
                x_ori, y, z = [int(v.item()) for v in xyz[i, j, :3]]
                x = x_ori - self.image_volume_size_px[1] // 2
                U1 = self.angular_spectrum_propagation(output_layer, x, pad=True, debug=False)
                intensity = (U1 * U1.conj()).real[0, 0, :, self.N // 2 - 1 + z].sum()
                strength = xyz[i, j, 3] if xyz.shape[-1] == 4 else 1.
                photons = intensity * self.illumination_scaling_factor * strength
                for l, focal_offset in enumerate(self.z_depth_list):
                    psf = interpolate_defocus_psf(self.gpu_defocused_beads, abs(z - focal_offset))
                    if not self.conv3d:
                        imgs3D[i, l, y-self.psf_keep_radius:y+self.psf_keep_radius+1,
                               x_ori-self.psf_keep_radius:x_ori+self.psf_keep_radius+1] += psf * photons
                    else:
                        imgs3D[i, 0, l, x_ori-self.psf_keep_radius:x_ori+self.psf_keep_radius+1,
                               y-self.psf_keep_radius:y+self.psf_keep_radius+1] += psf * photons
        return imgs3D
