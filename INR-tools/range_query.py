#!/usr/bin/env python3
"""
Raw File Range Analyzer for VIZ-INR

This script analyzes raw volume files and finds min/max values within specified coordinate ranges.
It takes a raw file, its corresponding info file, an INR checkpoint, and coordinate ranges as input.

Usage:
    python range_query.py --raw GT_t0.raw --info GT_t0.info --checkpoint S03_001/launch_sigt0_1_sigs0_1/ckpt_latest.pth --coords 250 400 250 400 250 400
"""

import numpy as np
import argparse
import torch

# Import the checkpoint query tool
from checkpoint_query import CheckpointQueryTool
from utils.raw_volume import RawVolume
from inr_interval_query import INRIntervalQueryTool
from inr_affine_query import INRAffineQueryTool

#a function that takes the rawvolume and the coordinate ranges and returns the min and max values in that range
def get_scalar_range(raw_volume, x_min, x_max, y_min, y_max, z_min, z_max):
    """
    Get the min and max scalar values in the specified coordinate range from the raw volume.

    Args:
        raw_volume (RawVolume): The raw volume object.
        x_min, x_max (int): The X coordinate range.
        y_min, y_max (int): The Y coordinate range.
        z_min, z_max (int): The Z coordinate range.
    Returns:
        dict: Dictionary with min/max values and their coordinates.
    """
    subvolume = raw_volume.get_subvolume(z_range=(z_min, z_max), y_range=(y_min, y_max), x_range=(x_min, x_max))
    min_val = np.min(subvolume)
    max_val = np.max(subvolume)
    
    # Find coordinates of min and max values within the subvolume
    min_idx = np.unravel_index(subvolume.argmin(), subvolume.shape)
    max_idx = np.unravel_index(subvolume.argmax(), subvolume.shape)
    
    # Convert to absolute coordinates (add the offset from the subvolume)
    min_coords = (z_min + min_idx[0], y_min + min_idx[1], x_min + min_idx[2])
    max_coords = (z_min + max_idx[0], y_min + max_idx[1], x_min + max_idx[2])
    
    return {
        'min': min_val, 
        'max': max_val,
        'min_coords': min_coords,  # (z, y, x)
        'max_coords': max_coords   # (z, y, x)
    }
    


def main():
    parser = argparse.ArgumentParser(description="Analyze min/max values in raw volume files within coordinate ranges")
    parser.add_argument('--raw', required=True,
                       help='Path to the raw volume file')
    parser.add_argument('--info', required=True,
                       help='Path to the corresponding .info file')
    parser.add_argument('--model', required=True,
                       help='Path to the INR checkpoint .pth file')
    parser.add_argument('--range', nargs=6, type=int, metavar=('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max'),
                       required=True, help='Coordinate range: x_min x_max y_min y_max z_min z_max')
    
    args = parser.parse_args()
    
    # Extract coordinate ranges
    x_min, x_max, y_min, y_max, z_min, z_max = args.range
    
    try:
        # Initialize analyzer
        gt_volume = RawVolume(args.raw, args.info)
        print(f"Loaded volume with shape: {gt_volume.shape} and data type: {gt_volume.dtype}")

        
        # Analyze the specified coordinate range
        # print(f"\nAnalyzing coordinate range: X[{x_min},{x_max}], Y[{y_min},{y_max}], Z[{z_min},{z_max}]")
        results = get_scalar_range(gt_volume, x_min, x_max, y_min, y_max, z_min, z_max)

        # Print results
        print("=========== RAW VOLUME ===========")
        print(f"\nMin/Max values in X[{x_min},{x_max}], Y[{y_min},{y_max}], Z[{z_min},{z_max}] range:")
        print(f"Values: [{results['min']:.6f}, {results['max']:.6f}]")
        print(f"Min value at (Z,Y,X): {results['min_coords']}")
        print(f"Max value at (Z,Y,X): {results['max_coords']}")

        # Load INR model and query the points of extreme values
        print("\n=========== INR MODEL ===========")
        inr_tool = CheckpointQueryTool(args.model)
        
        # Query the INR at the min and max coordinate locations
        # Coordinates are in (z, y, x) format, INR expects (t, z, y, x)
        min_z, min_y, min_x = results['min_coords']
        max_z, max_y, max_x = results['max_coords']
        
        # Query at timestep 0 for both min and max locations
        inr_min_val = inr_tool.query_coordinates(0, min_z, min_y, min_x, normalize=True)
        inr_max_val = inr_tool.query_coordinates(0, max_z, max_y, max_x, normalize=True)
        
        # print(f"INR value at min location: {inr_min_val:.6f}")
        # print(f"INR value at max location: {inr_max_val:.6f}")

        # Get guaranteed interval arithmetic bounds for the coordinate range
        # print("\n=========== INR INTERVAL BOUNDS ===========")
        interval_tool = INRIntervalQueryTool(args.model)
        inr_min_bound, inr_max_bound = interval_tool.get_range_bounds(
            t_range=[0.0, 0.0],           # Fixed timepoint
            z_range=[float(z_min), float(z_max)],
            y_range=[float(y_min), float(y_max)],
            x_range=[float(x_min), float(x_max)]
        )
        
        print(f"INR Interval arithmetic bounds: [{inr_min_bound:.6f}, {inr_max_bound:.6f}]")
        print(f"Interval width: {inr_max_bound - inr_min_bound:.6f}")

        affine_tool = INRAffineQueryTool(args.model)
        affine_min_bound, affine_max_bound = affine_tool.get_range_bounds(
            t_range=[0.0, 0.0],           # Fixed timepoint
            z_range=[float(z_min), float(z_max)],
            y_range=[float(y_min), float(y_max)],
            x_range=[float(x_min), float(x_max)]
        )
        
        print(f"INR Affine arithmetic bounds: [{affine_min_bound:.6f}, {affine_max_bound:.6f}]")
        print(f"Affine width: {affine_max_bound - affine_min_bound:.6f}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())