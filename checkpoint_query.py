#!/usr/bin/env python3
"""
Checkpoint Query Tool for VIZ-INR

This script allows you to load pre-trained INR model checkpoints and query them
with specific (t,z,y,x) coordinates to get the reconstructed values.

Usage:
    python checkpoint_query.py --checkpoint path/to/checkpoint.pth --coords t z y x
    python checkpoint_query.py --checkpoint path/to/checkpoint.pth --interactive
"""

import torch
import numpy as np
import argparse
import yaml
import os
from pathlib import Path

# Import the model from the local module
from meinr_lite.model import NNModel


class CheckpointQueryTool:
    """Tool for loading and querying INR checkpoints."""
    
    def __init__(self, checkpoint_path, config_path=None):
        """
        Initialize the query tool with a checkpoint file.
        
        Args:
            checkpoint_path (str): Path to the .pth checkpoint file
            config_path (str, optional): Path to the config YAML file. If None,
                                       will try to find it automatically.
        """
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load checkpoint and initialize model
        self._load_checkpoint()
        self._load_config()
        self._initialize_model()
        
    def _load_checkpoint(self):
        """Load the checkpoint file."""
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")
            
        print(f"Loading checkpoint from: {self.checkpoint_path}")
        self.checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        print(f"Checkpoint loaded successfully. Iteration: {self.checkpoint.get('iteration', 'Unknown')}")
        
    def _load_config(self):
        """Load the configuration file."""
        if self.config_path is None:
            # Try to find config file automatically
            checkpoint_dir = Path(self.checkpoint_path).parent.parent
            config_files = list(checkpoint_dir.glob("config_*.yaml"))
            if config_files:
                self.config_path = str(config_files[0])
            else:
                print("Warning: Could not find config file automatically. Using default parameters.")
                self.config = None
                return
                
        if self.config_path and os.path.exists(self.config_path):
            print(f"Loading config from: {self.config_path}")
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        else:
            print("Warning: Config file not found. Using default parameters.")
            self.config = None
            
    def _initialize_model(self):
        """Initialize the model with the loaded checkpoint."""
        # Extract parameters from config or use defaults
        if self.config and 'network' in self.config:
            net_config = self.config['network']
            data_config = self.config.get('data', {})
            
            n_feat = net_config.get('n_feat', 128)
            n_layers = net_config.get('n_layers', 5)
            batch_norm = net_config.get('batch_norm', False)
            sigma_t = net_config.get('sigma_t', 0.01)
            sigma_s = net_config.get('sigma_s', 0.1)
            scale_lac = data_config.get('scale_lac', 0.1)
        else:
            # Default parameters based on the checkpoint structure
            print("Using default parameters...")
            n_feat = 128
            n_layers = 5
            batch_norm = False
            sigma_t = 0.01
            sigma_s = 0.1
            scale_lac = 0.1
            
        # Assume 4D (t,z,y,x) based on the gauss tensor shape in checkpoint
        n_dim = 4
        prior_regp = 0.0  # Not used for inference
        
        print(f"Initializing model with:")
        print(f"  N_dim: {n_dim}")
        print(f"  N_feat: {n_feat}")
        print(f"  N_layers: {n_layers}")
        print(f"  sigma_t: {sigma_t}")
        print(f"  sigma_s: {sigma_s}")
        print(f"  scale_lac: {scale_lac}")
        
        try:
            # Create model
            self.model = NNModel(
                N_dim=n_dim,
                N_feat=n_feat,
                N_layers=n_layers,
                batch_norm=batch_norm,
                sigma_t=sigma_t,
                sigma_s=sigma_s,
                scale_lac=scale_lac,
                prior_regp=prior_regp
            )
            
            # Load state dict, handling the 'module.' prefix if present
            state_dict = self.checkpoint['nn_model']
            
            # Remove 'module.' prefix if present (from DataParallel training)
            new_state_dict = {}
            for key, value in state_dict.items():
                if key.startswith('module.'):
                    new_key = key[7:]  # Remove 'module.' prefix
                else:
                    new_key = key
                new_state_dict[new_key] = value
                
            self.model.load_state_dict(new_state_dict)
            self.model.to(self.device)
            self.model.eval()
            
            print("Model initialized and weights loaded successfully!")
            
        except Exception as e:
            print(f"Error initializing model: {e}")
            raise
        
    def query_coordinates(self, t, z, y, x, normalize=True):
        """
        Query the model at specific coordinates.
        
        Args:
            t (float): Time coordinate
            z (float): Z coordinate (depth)
            y (float): Y coordinate (height)
            x (float): X coordinate (width)
            normalize (bool): Whether to normalize coordinates to [0,1] range
            
        Returns:
            float: The predicted value at the given coordinates
        """
        # Convert coordinates to tensor
        coords = torch.tensor([[t, z, y, x]], dtype=torch.float32, device=self.device)
        
        if normalize:
            # Normalize coordinates to [-1,+1] range to match training
            # This matches the coordinate system used in recon_lite.py
            if self.config and 'geom' in self.config:
                geom = self.config['geom']
                # Normalize based on geometry if available
                if 'nrows' in geom and 'ncols' in geom:
                    # For spatial coordinates: coord = -1 + (index / max_index) * 2
                    coords[0, 1] = -1 + coords[0, 1] / geom['nrows'] * 2  # z
                    coords[0, 2] = -1 + coords[0, 2] / geom['ncols'] * 2  # y
                    coords[0, 3] = -1 + coords[0, 3] / geom['ncols'] * 2  # x
                    
                if 'nangles' in geom:
                    # For time coordinate: t = -1 + (timestep / max_timesteps) * 2
                    coords[0, 0] = -1 + coords[0, 0] / geom['nangles'] * 2
            else:
                print("Warning: No geometry config found. Assuming coordinates are already normalized.")
        
        # Query the model
        if self.model is None:
            raise RuntimeError("Model not initialized properly")
            
        with torch.no_grad():
            coords = coords.unsqueeze(0)  # Add batch dimension: [1, 1, 4]
            result = self.model(coords)
            value = result.squeeze().cpu().item()
            
        return value
        
    def query_batch_coordinates(self, coordinates, normalize=True):
        """
        Query the model at multiple coordinates simultaneously.
        
        Args:
            coordinates (list): List of [t, z, y, x] coordinate tuples
            normalize (bool): Whether to normalize coordinates to [0,1] range
            
        Returns:
            list: List of predicted values for each coordinate set
        """
        coords_tensor = torch.tensor(coordinates, dtype=torch.float32, device=self.device)
        
        if normalize:
            if self.config and 'geom' in self.config:
                geom = self.config['geom']
                if 'nrows' in geom and 'ncols' in geom:
                    coords_tensor[:, 1] = -1 + coords_tensor[:, 1] / geom['nrows'] * 2  # z
                    coords_tensor[:, 2] = -1 + coords_tensor[:, 2] / geom['ncols'] * 2  # y
                    coords_tensor[:, 3] = -1 + coords_tensor[:, 3] / geom['ncols'] * 2  # x
                    
                if 'nangles' in geom:
                    coords_tensor[:, 0] = -1 + coords_tensor[:, 0] / geom['nangles'] * 2
        
        if self.model is None:
            raise RuntimeError("Model not initialized properly")
            
        with torch.no_grad():
            coords_tensor = coords_tensor.unsqueeze(0)  # Add batch dimension
            results = self.model(coords_tensor)
            values = results.squeeze().cpu().numpy()
            
        return values.tolist() if len(coordinates) > 1 else [values.item()]
        
    def get_model_info(self):
        """Get information about the loaded model."""
        info = {
            'checkpoint_path': self.checkpoint_path,
            'config_path': self.config_path,
            'iteration': self.checkpoint.get('iteration', 'Unknown'),
            'device': str(self.device),
            'model_parameters': sum(p.numel() for p in self.model.parameters()) if self.model else 0,
        }
        
        if self.config:
            if 'network' in self.config:
                info.update({
                    'n_feat': self.config['network'].get('n_feat'),
                    'n_layers': self.config['network'].get('n_layers'),
                    'sigma_t': self.config['network'].get('sigma_t'),
                    'sigma_s': self.config['network'].get('sigma_s'),
                })
            if 'data' in self.config:
                info.update({
                    'scale_lac': self.config['data'].get('scale_lac'),
                })
            if 'geom' in self.config:
                info.update({
                    'geometry': self.config['geom']
                })
                
        return info


def interactive_mode(query_tool):
    """Run interactive mode for querying coordinates."""
    print("\n" + "="*60)
    print("Interactive Query Mode")
    print("="*60)
    print("Enter coordinates as: t z y x")
    print("Type 'info' to see model information")
    print("Type 'quit' or 'exit' to quit")
    print("Type 'help' for more options")
    print("-"*60)
    
    while True:
        try:
            user_input = input("\nEnter coordinates (t z y x) or command: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
                
            elif user_input.lower() == 'info':
                info = query_tool.get_model_info()
                print("\nModel Information:")
                for key, value in info.items():
                    print(f"  {key}: {value}")
                continue
                
            elif user_input.lower() == 'help':
                print("\nCommands:")
                print("  t z y x     - Query coordinates (e.g., '0.5 100 200 150')")
                print("  info        - Show model information")
                print("  help        - Show this help message")
                print("  quit/exit   - Exit the program")
                continue
                
            # Parse coordinates
            coords = list(map(float, user_input.split()))
            if len(coords) != 4:
                print("Error: Please provide exactly 4 coordinates (t z y x)")
                continue
                
            t, z, y, x = coords
            
            # Query the model
            print(f"Querying coordinates: t={t}, z={z}, y={y}, x={x}")
            value = query_tool.query_coordinates(t, z, y, x)
            print(f"Predicted value: {value:.6f}")
            
        except ValueError:
            print("Error: Invalid input. Please provide numeric coordinates.")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Query INR checkpoint files")
    parser.add_argument('--checkpoint', '-c', required=True,
                       help='Path to the checkpoint .pth file')
    parser.add_argument('--config', 
                       help='Path to the config YAML file (optional)')
    parser.add_argument('--coords', nargs=4, type=float, metavar=('t', 'z', 'y', 'x'),
                       help='Coordinates to query: t z y x')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--no-normalize', action='store_true',
                       help='Do not normalize coordinates (assume they are already in [0,1] range)')
    
    args = parser.parse_args()
    
    # Initialize query tool
    try:
        query_tool = CheckpointQueryTool(args.checkpoint, args.config)
    except Exception as e:
        print(f"Error initializing query tool: {e}")
        return
    
    # Show model info
    print("\nModel loaded successfully!")
    if args.coords is None and not args.interactive:
        info = query_tool.get_model_info()
        print("\nModel Information:")
        for key, value in info.items():
            print(f"  {key}: {value}")
    
    # Query specific coordinates
    if args.coords:
        t, z, y, x = args.coords
        print(f"\nQuerying coordinates: t={t}, z={z}, y={y}, x={x}")
        value = query_tool.query_coordinates(t, z, y, x, normalize=not args.no_normalize)
        print(f"Predicted value: {value:.6f}")
    
    # Interactive mode
    if args.interactive:
        interactive_mode(query_tool)


if __name__ == "__main__":
    main()