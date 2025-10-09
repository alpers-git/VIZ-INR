#!/usr/bin/env python3
"""
Checkpoint Query Tool for VIZ-INR

This script allows you to load pre-trained INR model checkpoints and query them
with specific (t,z,y,x) coordinates to get the reconstructed values. It also 
supports ONNX model comparison for validation.

Usage:
    python checkpoint_query.py --checkpoint path/to/checkpoint.pth --coords t z y x
    python checkpoint_query.py --checkpoint path/to/checkpoint.pth --interactive
    python checkpoint_query.py --checkpoint path/to/checkpoint.pth --onnx path/to/model.onnx --compare
    python checkpoint_query.py --checkpoint path/to/checkpoint.pth --onnx path/to/model.onnx --coords t z y x
"""

import torch
import numpy as np
import argparse
import yaml
import os
import sys
from pathlib import Path

# Add the parent directory to path to import meinr_lite
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the model from the local module
from meinr_lite.model import NNModel

# Import ONNX runtime (optional, for comparison functionality)
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: ONNX Runtime not available. ONNX comparison features will be disabled.")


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


class ONNXInferenceEngine:
    """ONNX inference engine for comparing with PyTorch model."""
    
    def __init__(self, onnx_path, config=None):
        """
        Initialize ONNX inference engine.
        
        Args:
            onnx_path (str): Path to the ONNX model file
            config (dict): Configuration dict for normalization (optional)
        """
        if not ONNX_AVAILABLE:
            raise ImportError("ONNX Runtime is not available. Please install onnxruntime.")
        
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model file not found: {onnx_path}")
        
        self.onnx_path = onnx_path
        self.config = config
        
        # Create inference session
        self.session = ort.InferenceSession(onnx_path)
        
        # Get input and output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        print(f"ONNX model loaded: {onnx_path}")
        print(f"Input name: {self.input_name}")
        print(f"Output name: {self.output_name}")
    
    def _normalize_coordinates(self, coords_array, normalize=True):
        """
        Apply the same normalization as the PyTorch model.
        
        Args:
            coords_array (np.ndarray): Coordinate array with shape (..., 4)
            normalize (bool): Whether to apply normalization
            
        Returns:
            np.ndarray: Normalized coordinates
        """
        if not normalize or self.config is None:
            return coords_array
            
        coords_normalized = coords_array.copy()
        
        if 'geom' in self.config:
            geom = self.config['geom']
            # Normalize based on geometry if available
            if 'nrows' in geom and 'ncols' in geom:
                # For spatial coordinates: coord = -1 + (index / max_index) * 2
                coords_normalized[..., 1] = -1 + coords_normalized[..., 1] / geom['nrows'] * 2  # z
                coords_normalized[..., 2] = -1 + coords_normalized[..., 2] / geom['ncols'] * 2  # y
                coords_normalized[..., 3] = -1 + coords_normalized[..., 3] / geom['ncols'] * 2  # x
                
            if 'nangles' in geom:
                # For time coordinate: t = -1 + (timestep / max_timesteps) * 2
                coords_normalized[..., 0] = -1 + coords_normalized[..., 0] / geom['nangles'] * 2
                
        return coords_normalized
    
    def query_coordinates(self, t, z, y, x, normalize=True):
        """
        Query the ONNX model at specific coordinates.
        
        Args:
            t, z, y, x (float): Coordinates
            normalize (bool): Whether to apply coordinate normalization
            
        Returns:
            float: Predicted value
        """
        # Prepare input (batch_size=1, seq_len=1, coord_dim=4)
        coords = np.array([[[t, z, y, x]]], dtype=np.float32)
        
        # Apply normalization if needed
        coords = self._normalize_coordinates(coords, normalize)
        
        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: coords})
        
        # Extract result
        result = outputs[0][0, 0, 0]  # Remove batch and sequence dimensions
        
        return float(result)
    
    def query_batch_coordinates(self, coordinates, normalize=True):
        """
        Query the ONNX model at multiple coordinates simultaneously.
        
        Args:
            coordinates (list): List of [t, z, y, x] coordinate tuples
            normalize (bool): Whether to apply coordinate normalization
            
        Returns:
            list: List of predicted values for each coordinate set
        """
        # Prepare batch input
        coords_array = np.array(coordinates, dtype=np.float32)
        coords_batch = coords_array.reshape(1, len(coordinates), 4)  # (1, batch_size, 4)
        
        # Apply normalization if needed
        coords_batch = self._normalize_coordinates(coords_batch, normalize)
        
        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: coords_batch})
        
        # Extract results
        results = outputs[0][0, :, 0]  # Remove outer dimensions
        
        return results.tolist()


def compare_models(pytorch_tool, onnx_engine, test_coordinates, tolerance=1e-5):
    """
    Compare outputs between PyTorch and ONNX models.
    
    Args:
        pytorch_tool: CheckpointQueryTool instance
        onnx_engine: ONNXInferenceEngine instance
        test_coordinates: List of [t, z, y, x] coordinates to test
        tolerance: Acceptable difference threshold
        
    Returns:
        tuple: (all_passed, max_difference, results_list)
    """
    print(f"\nComparing PyTorch and ONNX models...")
    print(f"Test coordinates: {len(test_coordinates)}")
    print(f"Tolerance: {tolerance}")
    print("-" * 70)
    
    all_passed = True
    max_diff = 0.0
    results = []
    
    for i, coords in enumerate(test_coordinates):
        t, z, y, x = coords
        
        # Get PyTorch prediction
        pytorch_value = pytorch_tool.query_coordinates(t, z, y, x, normalize=False)
        
        # Get ONNX prediction
        onnx_value = onnx_engine.query_coordinates(t, z, y, x, normalize=False)
        
        # Calculate difference
        diff = abs(pytorch_value - onnx_value)
        max_diff = max(max_diff, diff)
        
        # Check if within tolerance
        passed = diff <= tolerance
        if not passed:
            all_passed = False
        
        status = "PASS" if passed else "FAIL"
        result_info = {
            'coordinates': coords,
            'pytorch_value': pytorch_value,
            'onnx_value': onnx_value,
            'difference': diff,
            'passed': passed
        }
        results.append(result_info)
        
        print(f"Test {i+1:2d}: ({t:6.3f}, {z:6.1f}, {y:6.1f}, {x:6.1f}) -> "
              f"PyTorch: {pytorch_value:10.7f}, ONNX: {onnx_value:10.7f}, "
              f"Diff: {diff:10.8f} [{status}]")
    
    print("-" * 70)
    print(f"Maximum difference: {max_diff:.10f}")
    print(f"Overall result: {'PASS' if all_passed else 'FAIL'}")
    
    return all_passed, max_diff, results


def interactive_mode(query_tool, onnx_engine=None):
    """Run interactive mode for querying coordinates."""
    print("\n" + "="*60)
    print("Interactive Query Mode")
    print("="*60)
    print("Enter coordinates as: t z y x")
    print("Type 'info' to see model information")
    if onnx_engine:
        print("Type 'compare' to compare PyTorch and ONNX models")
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
                if onnx_engine:
                    print("  compare     - Compare PyTorch and ONNX models on test coordinates")
                    print("  onnx t z y x- Query ONNX model with coordinates")
                print("  help        - Show this help message")
                print("  quit/exit   - Exit the program")
                continue
                
            elif user_input.lower() == 'compare' and onnx_engine:
                print("\nRunning model comparison...")
                # Generate some test coordinates
                test_coords = [
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [-1.0, -1.0, -1.0, -1.0],
                    [0.5, -0.5, 0.0, 0.25],
                    [-0.25, 0.75, -0.5, 0.8]
                ]
                compare_models(query_tool, onnx_engine, test_coords, tolerance=1e-6)
                continue
                
            elif user_input.lower().startswith('onnx ') and onnx_engine:
                try:
                    coords_str = user_input[5:].strip()  # Remove 'onnx ' prefix
                    coords = list(map(float, coords_str.split()))
                    if len(coords) != 4:
                        print("Error: Please provide exactly 4 coordinates after 'onnx' (t z y x)")
                        continue
                    
                    t, z, y, x = coords
                    print(f"Querying ONNX model at coordinates: t={t}, z={z}, y={y}, x={x}")
                    onnx_value = onnx_engine.query_coordinates(t, z, y, x)
                    pytorch_value = query_tool.query_coordinates(t, z, y, x)
                    diff = abs(pytorch_value - onnx_value)
                    
                    print(f"PyTorch value: {pytorch_value:.8f}")
                    print(f"ONNX value:    {onnx_value:.8f}")
                    print(f"Difference:    {diff:.8f}")
                    continue
                except ValueError:
                    print("Error: Invalid coordinates for ONNX query.")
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
    parser.add_argument('--onnx', 
                       help='Path to the ONNX model file for comparison')
    parser.add_argument('--coords', nargs=4, type=float, metavar=('t', 'z', 'y', 'x'),
                       help='Coordinates to query: t z y x')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--no-normalize', action='store_true',
                       help='Do not normalize coordinates (assume they are already in [0,1] range)')
    parser.add_argument('--compare', action='store_true',
                       help='Compare PyTorch and ONNX models (requires --onnx)')
    parser.add_argument('--tolerance', type=float, default=1e-6,
                       help='Tolerance for model comparison (default: 1e-6)')
    
    args = parser.parse_args()
    
    # Initialize query tool
    try:
        query_tool = CheckpointQueryTool(args.checkpoint, args.config)
    except Exception as e:
        print(f"Error initializing query tool: {e}")
        return
    
    # Initialize ONNX engine if specified
    onnx_engine = None
    if args.onnx:
        if not ONNX_AVAILABLE:
            print("Error: ONNX Runtime is not available. Please install onnxruntime.")
            return
        try:
            onnx_engine = ONNXInferenceEngine(args.onnx, query_tool.config)
        except Exception as e:
            print(f"Error loading ONNX model: {e}")
            return
    
    # Show model info
    print("\nModel loaded successfully!")
    if args.coords is None and not args.interactive and not args.compare:
        info = query_tool.get_model_info()
        print("\nModel Information:")
        for key, value in info.items():
            print(f"  {key}: {value}")
    
    # Query specific coordinates
    if args.coords:
        t, z, y, x = args.coords
        print(f"\nQuerying coordinates: t={t}, z={z}, y={y}, x={x}")
        pytorch_value = query_tool.query_coordinates(t, z, y, x, normalize=not args.no_normalize)
        print(f"PyTorch predicted value: {pytorch_value:.8f}")
        
        # Also query ONNX if available
        if onnx_engine:
            onnx_value = onnx_engine.query_coordinates(t, z, y, x, normalize=not args.no_normalize)
            diff = abs(pytorch_value - onnx_value)
            print(f"ONNX predicted value:    {onnx_value:.8f}")
            print(f"Difference:              {diff:.8f}")
    
    # Model comparison
    if args.compare:
        if not onnx_engine:
            print("Error: --compare requires --onnx argument")
            return
        
        print(f"\nRunning model comparison with tolerance: {args.tolerance}")
        test_coords = [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0, -1.0],
            [0.5, -0.5, 0.0, 0.25],
            [-0.25, 0.75, -0.5, 0.8],
            [0.1, 0.2, 0.3, 0.4],
            [-0.1, -0.2, -0.3, -0.4],
        ]
        
        passed, max_diff, results = compare_models(query_tool, onnx_engine, test_coords, args.tolerance)
        
        if passed:
            print(f"\n✅ Model comparison PASSED!")
            print(f"Maximum difference: {max_diff:.10f} (within tolerance: {args.tolerance})")
        else:
            print(f"\n❌ Model comparison FAILED!")
            print(f"Maximum difference: {max_diff:.10f} (exceeds tolerance: {args.tolerance})")
    
    # Interactive mode
    if args.interactive:
        interactive_mode(query_tool, onnx_engine)


if __name__ == "__main__":
    main()