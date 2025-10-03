#!/usr/bin/env python3
"""
INR Interval Arithmetic Range Query Module

This module provides guaranteed min/max bounds for INR models using interval arithmetic.
Load a trained INR model and query coordinate ranges for mathematically guaranteed bounds.

Usage:
    from inr_interval_range import INRIntervalQueryTool
    
    query_tool = INRIntervalQueryTool('path/to/model.pth')
    min_val, max_val = query_tool.get_range_bounds(
        t_range=[0, 0],      # Fixed timepoint
        z_range=[20, 40],    # Z coordinate range
        y_range=[20, 40],    # Y coordinate range  
        x_range=[20, 40]     # X coordinate range
    )
    print(f"Guaranteed bounds: [{min_val:.6f}, {max_val:.6f}]")
"""

import torch
import numpy as np
import sys
import os
from pathlib import Path
from interval import interval, imath
from typing import Tuple, List
import warnings

# Add meinr_lite to path for model imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'meinr_lite'))
from model import NNModel


class INRIntervalQueryTool:
    """
    Tool for querying INR models with interval arithmetic to get guaranteed bounds.
    """
    
    def __init__(self, checkpoint_path: str, device: str = 'cpu'):
        """
        Initialize the INR interval query tool.
        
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

    def _swish_interval(self, x: interval) -> interval:
        """
        Interval arithmetic implementation of Swish activation.
        Swish(x) = x * sigmoid(x) = x * (1 / (1 + exp(-x)))
        """
        neg_x = -x
        exp_neg_x = imath.exp(neg_x)
        one_plus_exp = interval[1, 1] + exp_neg_x
        sigmoid_x = interval[1, 1] / one_plus_exp
        return x * sigmoid_x

    def _propagate_through_linear_layer(self, input_intervals: List[interval], 
                                       weight: torch.Tensor, bias: torch.Tensor) -> interval:
        """
        Propagate intervals through a linear layer: y = Wx + b
        """
        # Start with bias
        result = interval[float(bias), float(bias)]
        
        # Add each weighted input
        for i, input_intv in enumerate(input_intervals):
            weight_val = float(weight[i])
            weighted_intv = weight_val * input_intv
            result = result + weighted_intv
        
        return result

    def _get_fourier_intervals(self, coord_intervals: List[interval]) -> List[interval]:
        """
        Compute Fourier feature intervals from coordinate intervals.
        """
        N_feat = self.model_params['N_feat']
        gauss = self.model.gauss.detach().cpu().numpy()
        
        # Compute ff = x · gauss * 2π for each feature
        ff_intervals = []
        for feat_idx in range(N_feat):
            ff_result = interval[0, 0]
            
            for coord_idx, coord_intv in enumerate(coord_intervals):
                gauss_weight = float(gauss[coord_idx, feat_idx])
                ff_result = ff_result + gauss_weight * coord_intv
            
            ff_result = ff_result * (2 * np.pi)
            ff_intervals.append(ff_result)
        
        # Apply cos and sin to get Fourier features
        fourier_intervals = []
        
        # Add cosine features
        for ff_intv in ff_intervals:
            fourier_intervals.append(imath.cos(ff_intv))
        
        # Add sine features
        for ff_intv in ff_intervals:
            fourier_intervals.append(imath.sin(ff_intv))
        
        return fourier_intervals

    def get_range_bounds(self, t_range: List[float], z_range: List[float], 
                        y_range: List[float], x_range: List[float]) -> Tuple[float, float]:
        """
        Get guaranteed min/max bounds for the INR model output within specified coordinate ranges.
        
        Args:
            t_range: [min_t, max_t] time coordinate range
            z_range: [min_z, max_z] Z coordinate range  
            y_range: [min_y, max_y] Y coordinate range
            x_range: [min_x, max_x] X coordinate range
            
        Returns:
            Tuple of (min_value, max_value) guaranteed bounds
        """
        
        # Convert coordinate ranges to intervals
        coord_intervals = [
            interval[t_range[0], t_range[1]],
            interval[z_range[0], z_range[1]], 
            interval[y_range[0], y_range[1]],
            interval[x_range[0], x_range[1]]
        ]
        
        # Apply proper coordinate normalization based on config
        if self.config and 'geom' in self.config:
            geom = self.config['geom']
            # Normalize to [-1, +1] range as used in training
            if 'nrows' in geom and 'ncols' in geom:
                # For spatial coordinates: coord = -1 + (index / max_index) * 2
                coord_intervals[1] = interval[-1, -1] + coord_intervals[1] / geom['nrows'] * 2  # z
                coord_intervals[2] = interval[-1, -1] + coord_intervals[2] / geom['ncols'] * 2  # y  
                coord_intervals[3] = interval[-1, -1] + coord_intervals[3] / geom['ncols'] * 2  # x
                
            if 'nangles' in geom:
                # For time coordinate: t = -1 + (timestep / max_timesteps) * 2
                coord_intervals[0] = interval[-1, -1] + coord_intervals[0] / geom['nangles'] * 2
        
        # Step 1: Fourier feature layer
        fourier_intervals = self._get_fourier_intervals(coord_intervals)
        
        # Step 2: Propagate through FCNN layers
        current_intervals = fourier_intervals
        
        # Get FCNN layers - they are numbered as 0, 2, 4, 6, 8, 10 (skipping Swish layers)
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
            if weight.shape[0] == 1:  # Final output layer (should be layer 10)
                final_output = self._propagate_through_linear_layer(
                    current_intervals, weight[0], bias[0]
                )
                break
            else:  # Hidden layer
                new_intervals = []
                for neuron_idx in range(weight.shape[0]):
                    neuron_output = self._propagate_through_linear_layer(
                        current_intervals, weight[neuron_idx], bias[neuron_idx]
                    )
                    new_intervals.append(neuron_output)
                
                # Apply Swish activation (except for last layer)
                current_intervals = [self._swish_interval(intv) for intv in new_intervals]
        
        # Step 3: Apply scale factor
        scale_lac = self.model_params['scale_lac']
        if hasattr(self.model, 'scale_lac'):
            scale_lac = float(self.model.scale_lac)
        
        final_output = final_output * scale_lac
        
        # Extract interval bounds using extrema
        extrema = final_output.extrema
        extrema_components = list(extrema.components)
        
        if len(extrema_components) == 2:
            # Extract bounds from the extrema components
            lower_comp = extrema_components[0]
            upper_comp = extrema_components[1]
            
            # Parse the string representation to get scalar values
            lower_str = str(lower_comp)
            upper_str = str(upper_comp)
            
            # Parse bounds from string like 'interval([1.0])'
            min_val = float(lower_str.split('interval([')[1].split('])')[0])
            max_val = float(upper_str.split('interval([')[1].split('])')[0])
        else:
            # Fallback: parse the main interval string
            final_str = str(final_output)
            bounds_str = final_str.split('interval([')[1].split('])')[0]
            if ', ' in bounds_str:
                parts = bounds_str.split(', ')
                min_val = float(parts[0])
                max_val = float(parts[1])
            else:
                # Single value interval
                min_val = max_val = float(bounds_str)
        
        return min_val, max_val


def main():
    """Example usage of the INR Interval Query Tool."""
    
    # Initialize the query tool
    checkpoint_path = './S03_001/launch_sigt0_1_sigs0_3/ckpt_latest.pth'
    query_tool = INRIntervalQueryTool(checkpoint_path)
    
    # Define coordinate ranges to query
    coord_ranges = {
        't_range': [0.0, 0.0],        # Fixed timepoint
        'z_range': [100.0, 120.0],    # Z coordinate range
        'y_range': [100.0, 120.0],    # Y coordinate range  
        'x_range': [100.0, 120.0]     # X coordinate range
    }
    
    # Get guaranteed bounds using interval arithmetic
    min_val, max_val = query_tool.get_range_bounds(
        t_range=coord_ranges['t_range'],
        z_range=coord_ranges['z_range'],
        y_range=coord_ranges['y_range'],
        x_range=coord_ranges['x_range']
    )
    
    print(f"Guaranteed INR bounds: [{min_val:.6f}, {max_val:.6f}]")


if __name__ == "__main__":
    main()