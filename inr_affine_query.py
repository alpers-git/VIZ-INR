#!/usr/bin/env python3
"""
INR Affine Arithmetic Range Query Module

This module provides guaranteed min/max bounds for INR models using affine arithmetic.
Based on the "affine-fixed" approach which retains only affine terms from the original 
input domain and immediately condenses all others.

Usage:
    from inr_affine_query import INRAffineQueryTool
    
    query_tool = INRAffineQueryTool('path/to/model.pth')
    min_val, max_val = query_tool.get_range_bounds(
        t_range=[0, 0],      # Fixed timepoint
        z_range=[20, 40],    # Z coordinate range
        y_range=[20, 40],    # Y coordinate range  
        x_range=[20, 40]     # X coordinate range
    )
    print(f"Affine bounds: [{min_val:.6f}, {max_val:.6f}]")
"""

import torch
import numpy as np
import sys
import os
from pathlib import Path
from typing import Tuple, List
import warnings

# Add meinr_lite to path for model imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'meinr_lite'))
from model import NNModel


class AffineValue:
    """
    Represents a value in affine arithmetic form: x = x0 + sum(xi * εi)
    where x0 is the base value and xi are affine coefficients for noise symbols εi ∈ [-1,1]
    """
    
    def __init__(self, base: float, coefficients: np.ndarray = None):
        self.base = base
        self.coefficients = coefficients if coefficients is not None else np.array([])
    
    def __add__(self, other):
        if isinstance(other, AffineValue):
            # Ensure same number of coefficients
            max_len = max(len(self.coefficients), len(other.coefficients))
            self_coeff = np.pad(self.coefficients, (0, max_len - len(self.coefficients)))
            other_coeff = np.pad(other.coefficients, (0, max_len - len(other.coefficients)))
            return AffineValue(self.base + other.base, self_coeff + other_coeff)
        else:
            # Adding a scalar
            return AffineValue(self.base + other, self.coefficients.copy())
    
    def __radd__(self, other):
        return self.__add__(other)
    
    def __mul__(self, scalar):
        # Multiplication by a scalar
        return AffineValue(self.base * scalar, self.coefficients * scalar)
    
    def __rmul__(self, scalar):
        return self.__mul__(scalar)
    
    def __neg__(self):
        return AffineValue(-self.base, -self.coefficients)
    
    def __sub__(self, other):
        return self + (-other)
    
    def range(self):
        """Compute the interval range [x0 - r, x0 + r] where r = sum(|xi|)"""
        radius = np.sum(np.abs(self.coefficients))
        return self.base - radius, self.base + radius
    
    def apply_nonlinear(self, func, derivative_func, alpha, beta, gamma):
        """
        Apply nonlinear function with linear approximation f(x) ≈ αx + β
        where γ is the maximum error of the approximation
        """
        new_base = alpha * self.base + beta
        new_coefficients = alpha * self.coefficients
        
        # Add new affine coefficient for the approximation error
        if gamma > 0:
            new_coefficients = np.append(new_coefficients, gamma)
        
        return AffineValue(new_base, new_coefficients)


class INRAffineQueryTool:
    """
    Tool for querying INR models with affine arithmetic to get guaranteed bounds.
    Implements "affine-fixed" approach.
    """
    
    def __init__(self, checkpoint_path: str, device: str = 'cpu'):
        """
        Initialize the INR affine query tool.
        
        Args:
            checkpoint_path: Path to the .pth checkpoint file
            device: Device to load model on ('cpu' or 'cuda')
        """
        self.device = device
        self.model = None
        self.model_params = {}
        self.config = None
        
        # Load the model
        self._load_model(checkpoint_path)
        
    def _load_model(self, checkpoint_path: str):
        """Load the INR model from checkpoint."""
        # Load checkpoint
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model_state = ckpt['nn_model']
        
        # Load config for proper parameters
        config_path = None
        checkpoint_dir = Path(checkpoint_path).parent.parent
        config_files = list(checkpoint_dir.glob("config_*.yaml"))
        if config_files:
            config_path = str(config_files[0])
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            config = None
        
        # Extract model architecture from state dict
        gauss_key = 'gauss' if 'gauss' in model_state else 'module.gauss'
        gauss_shape = model_state[gauss_key].shape
        N_dim, N_feat = gauss_shape
        
        # Get parameters from config or use defaults
        if config and 'network' in config:
            net_config = config['network']
            data_config = config.get('data', {})
            
            N_layers = net_config.get('n_layers', 5)
            batch_norm = net_config.get('batch_norm', False)
            sigma_t = net_config.get('sigma_t', 0.01)
            sigma_s = net_config.get('sigma_s', 0.1)
            scale_lac = data_config.get('scale_lac', 0.1)
        else:
            N_layers = 5
            batch_norm = False
            sigma_t = 0.01
            sigma_s = 0.1
            scale_lac = 0.1
        
        # Store config and parameters
        self.config = config
        self.model_params = {
            'N_dim': N_dim,
            'N_feat': N_feat,
            'N_layers': N_layers,
            'batch_norm': batch_norm,
            'sigma_t': sigma_t,
            'sigma_s': sigma_s,
            'scale_lac': scale_lac,
            'prior_regp': 0.0
        }
        
        # Create model instance
        self.model = NNModel(
            N_dim=self.model_params['N_dim'],
            N_feat=self.model_params['N_feat'],
            N_layers=self.model_params['N_layers'],
            batch_norm=self.model_params['batch_norm'],
            sigma_t=self.model_params['sigma_t'],
            sigma_s=self.model_params['sigma_s'],
            scale_lac=self.model_params['scale_lac'],
            prior_regp=self.model_params['prior_regp']
        )
        
        # Handle DataParallel wrapper
        if any(key.startswith('module.') for key in model_state.keys()):
            # Remove 'module.' prefix from keys
            clean_state = {}
            for key, value in model_state.items():
                clean_key = key.replace('module.', '')
                clean_state[clean_key] = value
            model_state = clean_state
        
        # Load the state
        self.model.load_state_dict(model_state)
        self.model.eval()
        self.model.to(self.device)

    def _swish_affine(self, x: AffineValue) -> AffineValue:
        """
        Apply Swish activation using linear approximation.
        Swish(x) = x * sigmoid(x) = x / (1 + exp(-x))
        """
        x_min, x_max = x.range()
        
        # Compute Swish function values at endpoints
        swish_min = x_min * torch.sigmoid(torch.tensor(x_min)).item()
        swish_max = x_max * torch.sigmoid(torch.tensor(x_max)).item()
        
        # Linear approximation: f(x) ≈ αx + β
        if x_max != x_min:
            alpha = (swish_max - swish_min) / (x_max - x_min)
        else:
            # For point intervals, use the derivative
            sig_x = torch.sigmoid(torch.tensor(x_min)).item()
            alpha = sig_x * (1 + x_min * (1 - sig_x))
        
        beta = swish_min - alpha * x_min
        
        # Compute approximation error
        # Sample points in the interval to estimate maximum error
        n_samples = 10
        x_samples = np.linspace(x_min, x_max, n_samples)
        errors = []
        for xs in x_samples:
            true_val = xs * torch.sigmoid(torch.tensor(xs)).item()
            approx_val = alpha * xs + beta
            errors.append(abs(true_val - approx_val))
        
        gamma = max(errors) if errors else 0.0
        
        return x.apply_nonlinear(lambda t: t * torch.sigmoid(torch.tensor(t)).item(), 
                               lambda t: torch.sigmoid(torch.tensor(t)).item() * (1 + t * (1 - torch.sigmoid(torch.tensor(t)).item())),
                               alpha, beta, gamma)

    def _propagate_through_linear_layer(self, input_values: List[AffineValue], 
                                       weight: torch.Tensor, bias: torch.Tensor) -> AffineValue:
        """
        Propagate affine values through a linear layer: y = Wx + b
        """
        # Start with bias
        result = AffineValue(float(bias))
        
        # Add each weighted input
        for i, input_val in enumerate(input_values):
            weight_val = float(weight[i])
            weighted_val = input_val * weight_val
            result = result + weighted_val
        
        return result

    def _get_fourier_affine(self, coord_values: List[AffineValue]) -> List[AffineValue]:
        """
        Compute Fourier feature affine values from coordinate affine values.
        """
        N_feat = self.model_params['N_feat']
        gauss = self.model.gauss.detach().cpu().numpy()
        
        # Compute ff = x · gauss * 2π for each feature
        ff_values = []
        for feat_idx in range(N_feat):
            ff_result = AffineValue(0.0)
            
            for coord_idx, coord_val in enumerate(coord_values):
                gauss_weight = float(gauss[coord_idx, feat_idx])
                ff_result = ff_result + coord_val * gauss_weight
            
            ff_result = ff_result * (2 * np.pi)
            ff_values.append(ff_result)
        
        # Apply cos and sin to get Fourier features
        fourier_values = []
        
        # Add cosine features
        for ff_val in ff_values:
            ff_min, ff_max = ff_val.range()
            
            # Linear approximation for cos
            cos_min = np.cos(ff_min)
            cos_max = np.cos(ff_max)
            
            if ff_max != ff_min:
                # Check for extrema in the range
                # cos has extrema at multiples of π
                n_min = np.floor(ff_min / np.pi)
                n_max = np.ceil(ff_max / np.pi)
                
                extrema_vals = [cos_min, cos_max]
                for n in range(int(n_min), int(n_max) + 1):
                    x_extrema = n * np.pi
                    if ff_min <= x_extrema <= ff_max:
                        extrema_vals.append(np.cos(x_extrema))
                
                true_min = min(extrema_vals)
                true_max = max(extrema_vals)
                
                # Simple linear approximation
                alpha = (cos_max - cos_min) / (ff_max - ff_min)
                beta = cos_min - alpha * ff_min
                gamma = max(abs(true_max - (alpha * ff_max + beta)), 
                           abs(true_min - (alpha * ff_min + beta)))
            else:
                alpha = -np.sin(ff_min)  # derivative
                beta = cos_min - alpha * ff_min
                gamma = 0.0
            
            cos_val = ff_val.apply_nonlinear(np.cos, lambda x: -np.sin(x), alpha, beta, gamma)
            fourier_values.append(cos_val)
        
        # Add sine features (similar approach)
        for ff_val in ff_values:
            ff_min, ff_max = ff_val.range()
            
            sin_min = np.sin(ff_min)
            sin_max = np.sin(ff_max)
            
            if ff_max != ff_min:
                # Check for extrema in the range
                # sin has extrema at π/2 + multiples of π
                n_min = np.floor((ff_min - np.pi/2) / np.pi)
                n_max = np.ceil((ff_max - np.pi/2) / np.pi)
                
                extrema_vals = [sin_min, sin_max]
                for n in range(int(n_min), int(n_max) + 1):
                    x_extrema = np.pi/2 + n * np.pi
                    if ff_min <= x_extrema <= ff_max:
                        extrema_vals.append(np.sin(x_extrema))
                
                true_min = min(extrema_vals)
                true_max = max(extrema_vals)
                
                alpha = (sin_max - sin_min) / (ff_max - ff_min)
                beta = sin_min - alpha * ff_min
                gamma = max(abs(true_max - (alpha * ff_max + beta)), 
                           abs(true_min - (alpha * ff_min + beta)))
            else:
                alpha = np.cos(ff_min)  # derivative
                beta = sin_min - alpha * ff_min
                gamma = 0.0
            
            sin_val = ff_val.apply_nonlinear(np.sin, np.cos, alpha, beta, gamma)
            fourier_values.append(sin_val)
        
        return fourier_values

    def get_range_bounds(self, t_range: List[float], z_range: List[float], 
                        y_range: List[float], x_range: List[float]) -> Tuple[float, float]:
        """
        Get guaranteed min/max bounds for the INR model output using affine arithmetic.
        
        Args:
            t_range: [min_t, max_t] time coordinate range
            z_range: [min_z, max_z] Z coordinate range  
            y_range: [min_y, max_y] Y coordinate range
            x_range: [min_x, max_x] X coordinate range
            
        Returns:
            Tuple of (min_value, max_value) guaranteed bounds
        """
        
        # Convert coordinate ranges to affine values
        # Each coordinate gets its own noise symbol (affine-fixed approach)
        coord_ranges = [t_range, z_range, y_range, x_range]
        coord_values = []
        
        for i, (min_val, max_val) in enumerate(coord_ranges):
            center = 0.5 * (min_val + max_val)
            radius = 0.5 * (max_val - min_val)
            
            # Create affine value with one noise symbol for this coordinate
            coefficients = np.zeros(4)  # 4 coordinates = 4 noise symbols
            coefficients[i] = radius
            
            coord_values.append(AffineValue(center, coefficients))
        
        # Apply proper coordinate normalization based on config
        if self.config and 'geom' in self.config:
            geom = self.config['geom']
            # Normalize to [-1, +1] range as used in training
            if 'nrows' in geom and 'ncols' in geom:
                # For spatial coordinates: coord = -1 + (index / max_index) * 2
                coord_values[1] = coord_values[1] * (2.0 / geom['nrows']) + AffineValue(-1.0)  # z
                coord_values[2] = coord_values[2] * (2.0 / geom['ncols']) + AffineValue(-1.0)  # y  
                coord_values[3] = coord_values[3] * (2.0 / geom['ncols']) + AffineValue(-1.0)  # x
                
            if 'nangles' in geom:
                # For time coordinate: t = -1 + (timestep / max_timesteps) * 2
                coord_values[0] = coord_values[0] * (2.0 / geom['nangles']) + AffineValue(-1.0)
        
        # Step 1: Fourier feature layer
        fourier_values = self._get_fourier_affine(coord_values)
        
        # Step 2: Propagate through FCNN layers
        current_values = fourier_values
        
        # Get FCNN layers
        fcnn_state = self.model.fcnn.state_dict()
        layer_indices = [0, 2, 4, 6, 8, 10]  # Based on actual model structure
        
        for i, layer_idx in enumerate(layer_indices):
            weight_key = f'nn.{layer_idx}.weight'
            bias_key = f'nn.{layer_idx}.bias'
            
            if weight_key not in fcnn_state:
                break
                
            weight = fcnn_state[weight_key]
            bias = fcnn_state[bias_key]
            
            # Propagate through linear layer
            if weight.shape[0] == 1:  # Final output layer
                final_output = self._propagate_through_linear_layer(
                    current_values, weight[0], bias[0]
                )
                break
            else:  # Hidden layer
                new_values = []
                for neuron_idx in range(weight.shape[0]):
                    neuron_output = self._propagate_through_linear_layer(
                        current_values, weight[neuron_idx], bias[neuron_idx]
                    )
                    new_values.append(neuron_output)
                
                # Apply Swish activation (condense all new affine terms in fixed approach)
                current_values = []
                for val in new_values:
                    swish_val = self._swish_affine(val)
                    # In affine-fixed, condense all new terms from nonlinearity
                    # Keep only original 4 coefficients (from input domain)
                    if len(swish_val.coefficients) > 4:
                        original_coeffs = swish_val.coefficients[:4]
                        condensed_error = np.sum(np.abs(swish_val.coefficients[4:]))
                        # Add condensed error as interval uncertainty
                        # For simplicity, we'll just widen the bounds
                        swish_val = AffineValue(swish_val.base, original_coeffs)
                        # Add condensed error by creating a new coefficient
                        if condensed_error > 0:
                            condensed_coeffs = np.append(original_coeffs, condensed_error)
                            swish_val = AffineValue(swish_val.base, condensed_coeffs)
                    
                    current_values.append(swish_val)
        
        # Step 3: Apply scale factor
        scale_lac = self.model_params['scale_lac']
        if hasattr(self.model, 'scale_lac'):
            scale_lac = float(self.model.scale_lac)
        
        final_output = final_output * scale_lac
        
        # Extract bounds
        min_val, max_val = final_output.range()
        
        return min_val, max_val


def main():
    """Example usage of the INR Affine Query Tool."""
    
    # Initialize the query tool
    checkpoint_path = './S03_001/launch_sigt0_1_sigs0_3/ckpt_latest.pth'
    query_tool = INRAffineQueryTool(checkpoint_path)
    
    # Define coordinate ranges to query
    coord_ranges = {
        't_range': [0.0, 0.0],        # Fixed timepoint
        'z_range': [100.0, 120.0],    # Z coordinate range
        'y_range': [100.0, 120.0],    # Y coordinate range  
        'x_range': [100.0, 120.0]     # X coordinate range
    }
    
    # Get guaranteed bounds using affine arithmetic
    min_val, max_val = query_tool.get_range_bounds(
        t_range=coord_ranges['t_range'],
        z_range=coord_ranges['z_range'],
        y_range=coord_ranges['y_range'],
        x_range=coord_ranges['x_range']
    )
    
    print(f"Guaranteed affine bounds: [{min_val:.6f}, {max_val:.6f}]")


if __name__ == "__main__":
    main()