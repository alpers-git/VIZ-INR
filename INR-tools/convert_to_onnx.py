#!/usr/bin/env python3
"""
Convert VIZ-INR PyTorch models to ONNX format

This script converts trained INR models from PyTorch (.pth) to ONNX format for
deployment and interoperability with other frameworks.

Usage:
    python convert_to_onnx.py --checkpoint path/to/checkpoint.pth --output model.onnx
    python convert_to_onnx.py --checkpoint path/to/checkpoint.pth --output model.onnx --config config.yaml
"""

import os
import sys
import argparse
import torch
import onnx
import numpy as np
from pathlib import Path

# Add the parent directory to path to import meinr_lite
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meinr_lite.model import NNModel
from checkpoint_query import CheckpointQueryTool


class ONNXConverter:
    """Tool for converting INR checkpoints to ONNX format."""
    
    def __init__(self, checkpoint_path, config_path=None):
        """
        Initialize the converter.
        
        Args:
            checkpoint_path (str): Path to the .pth checkpoint file
            config_path (str, optional): Path to the config YAML file
        """
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        
        # Load the model using the existing query tool
        print("Loading PyTorch model...")
        self.query_tool = CheckpointQueryTool(checkpoint_path, config_path)
        self.model = self.query_tool.model
        self.device = self.query_tool.device
        self.config = self.query_tool.config
        
    def convert_to_onnx(self, output_path, input_shape=(1, 1, 4), opset_version=11):
        """
        Convert the PyTorch model to ONNX format.
        
        Args:
            output_path (str): Path to save the ONNX model
            input_shape (tuple): Shape of input tensor (batch_size, seq_len, coord_dim)
            opset_version (int): ONNX opset version to use
        """
        print(f"Converting model to ONNX format...")
        print(f"Input shape: {input_shape}")
        print(f"Output path: {output_path}")
        
        # Create dummy input tensor
        dummy_input = torch.randn(input_shape, dtype=torch.float32, device=self.device)
        
        # Set model to evaluation mode
        self.model.eval()
        
        # Export the model
        try:
            torch.onnx.export(
                self.model,                      # model being run
                dummy_input,                     # model input (or a tuple for multiple inputs)
                output_path,                     # where to save the model
                export_params=True,              # store the trained parameter weights inside the model file
                opset_version=opset_version,     # the ONNX version to export the model to
                do_constant_folding=True,        # whether to execute constant folding for optimization
                input_names=['coordinates'],     # the model's input names
                output_names=['values'],         # the model's output names
                dynamic_axes={
                    'coordinates': {0: 'batch_size', 1: 'sequence_length'},  # variable length axes
                    'values': {0: 'batch_size', 1: 'sequence_length'}
                }
            )
            
            print(f"Model successfully exported to {output_path}")
            
            # Verify the exported model
            self._verify_onnx_model(output_path)
            
        except Exception as e:
            print(f"Error during ONNX export: {e}")
            raise
    
    def _verify_onnx_model(self, onnx_path):
        """Verify that the exported ONNX model is valid."""
        try:
            # Load and check the ONNX model
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            print("ONNX model verification successful!")
            
            # Print model info
            print(f"ONNX model info:")
            print(f"  IR version: {onnx_model.ir_version}")
            print(f"  Producer name: {onnx_model.producer_name}")
            print(f"  Producer version: {onnx_model.producer_version}")
            print(f"  Graph name: {onnx_model.graph.name}")
            print(f"  Number of nodes: {len(onnx_model.graph.node)}")
            
        except Exception as e:
            print(f"ONNX model verification failed: {e}")
            raise


class ONNXInferenceEngine:
    """ONNX inference engine for comparing with PyTorch model."""
    
    def __init__(self, onnx_path, config=None):
        """
        Initialize ONNX inference engine.
        
        Args:
            onnx_path (str): Path to the ONNX model file
            config (dict): Configuration dict for normalization (optional)
        """
        import onnxruntime as ort
        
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
        # Prepare input
        coords = np.array([[[t, z, y, x]]], dtype=np.float32)
        
        # Apply normalization if needed
        coords = self._normalize_coordinates(coords, normalize)
        
        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: coords})
        
        # Extract result
        result = outputs[0][0, 0, 0]  # Remove batch and sequence dimensions
        
        return float(result)


def compare_models(pytorch_tool, onnx_engine, test_coordinates, tolerance=1e-5):
    """
    Compare outputs between PyTorch and ONNX models.
    
    Args:
        pytorch_tool: CheckpointQueryTool instance
        onnx_engine: ONNXInferenceEngine instance
        test_coordinates: List of [t, z, y, x] coordinates to test
        tolerance: Acceptable difference threshold
        
    Returns:
        bool: True if all comparisons are within tolerance
    """
    print(f"\nComparing PyTorch and ONNX models...")
    print(f"Test coordinates: {len(test_coordinates)}")
    print(f"Tolerance: {tolerance}")
    print("-" * 60)
    
    all_passed = True
    max_diff = 0.0
    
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
        print(f"Test {i+1:2d}: ({t:6.3f}, {z:6.1f}, {y:6.1f}, {x:6.1f}) -> "
              f"PyTorch: {pytorch_value:8.6f}, ONNX: {onnx_value:8.6f}, "
              f"Diff: {diff:8.6f} [{status}]")
    
    print("-" * 60)
    print(f"Maximum difference: {max_diff:.8f}")
    print(f"Overall result: {'PASS' if all_passed else 'FAIL'}")
    
    return all_passed


def main():
    parser = argparse.ArgumentParser(description="Convert INR PyTorch model to ONNX")
    parser.add_argument('--checkpoint', '-c', required=True,
                       help='Path to the checkpoint .pth file')
    parser.add_argument('--config',
                       help='Path to the config YAML file (optional)')
    parser.add_argument('--output', '-o', required=True,
                       help='Output ONNX file path (e.g., model.onnx)')
    parser.add_argument('--opset-version', type=int, default=11,
                       help='ONNX opset version (default: 11)')
    parser.add_argument('--verify', action='store_true',
                       help='Verify conversion by comparing outputs')
    parser.add_argument('--test-points', type=int, default=10,
                       help='Number of random test points for verification (default: 10)')
    parser.add_argument('--tolerance', type=float, default=1e-5,
                       help='Tolerance for output comparison (default: 1e-5)')
    
    args = parser.parse_args()
    
    try:
        # Initialize converter
        converter = ONNXConverter(args.checkpoint, args.config)
        
        # Convert to ONNX
        converter.convert_to_onnx(args.output, opset_version=args.opset_version)
        
        # Verify conversion if requested
        if args.verify:
            print(f"\n{'='*60}")
            print("VERIFICATION: Comparing PyTorch vs ONNX outputs")
            print(f"{'='*60}")
            
            # Load ONNX model for comparison
            onnx_engine = ONNXInferenceEngine(args.output, converter.config)
            
            # Generate test coordinates
            # Use normalized coordinates in [-1, 1] range as expected by the model
            np.random.seed(42)  # For reproducible results
            test_coords = []
            for _ in range(args.test_points):
                t = np.random.uniform(-1, 1)
                z = np.random.uniform(-1, 1)
                y = np.random.uniform(-1, 1)
                x = np.random.uniform(-1, 1)
                test_coords.append([t, z, y, x])
            
            # Compare models
            success = compare_models(
                converter.query_tool, 
                onnx_engine, 
                test_coords, 
                tolerance=args.tolerance
            )
            
            if success:
                print(f"\n✅ Conversion verified successfully!")
                print(f"ONNX model produces outputs within tolerance of PyTorch model.")
            else:
                print(f"\n❌ Verification failed!")
                print(f"ONNX model outputs differ significantly from PyTorch model.")
                return 1
        
        print(f"\n🎉 Conversion completed successfully!")
        print(f"PyTorch model: {args.checkpoint}")
        print(f"ONNX model: {args.output}")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())