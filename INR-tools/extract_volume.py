#!/usr/bin/env python3
"""
Volume Extractor for VIZ-INR Checkpoints

This script extracts a 3D volume at a specific time step from a trained INR model
and saves it as a .raw file for visualization or further processing.

Usage:
    python extract_volume.py --checkpoint path/to/checkpoint.pth --timestep 90 --output volume_t90.raw
    python extract_volume.py --checkpoint path/to/checkpoint.pth --timestep 90 --output volume_t90.raw --resolution 256 256 256
"""

import torch
import numpy as np
import argparse
import yaml
import os
from pathlib import Path
from tqdm import tqdm
import time

# Import the model and query tool
from meinr_lite.model import NNModel
from checkpoint_query import CheckpointQueryTool


class VolumeExtractor:
    """Tool for extracting 3D volumes from INR checkpoints."""
    
    def __init__(self, checkpoint_path, config_path=None):
        """
        Initialize the volume extractor.
        
        Args:
            checkpoint_path (str): Path to the .pth checkpoint file
            config_path (str, optional): Path to the config YAML file
        """
        self.query_tool = CheckpointQueryTool(checkpoint_path, config_path)
        self.config = self.query_tool.config
        
        # Get default volume dimensions from config
        if self.config and 'geom' in self.config:
            geom = self.config['geom']
            self.default_nz = geom.get('nrows', 512)
            self.default_ny = geom.get('ncols', 512) 
            self.default_nx = geom.get('ncols', 512)
            self.max_timesteps = geom.get('nangles', 181)
        else:
            # Fallback defaults
            self.default_nz = 512
            self.default_ny = 512
            self.default_nx = 512
            self.max_timesteps = 181
            
        print(f"Default volume dimensions: {self.default_nz} x {self.default_ny} x {self.default_nx}")
        print(f"Available timesteps: 0 to {self.max_timesteps - 1}")
        print(f"Training coordinate space: z=[0,{self.default_nz-1}], y=[0,{self.default_ny-1}], x=[0,{self.default_nx-1}]")
        
    def extract_volume_slice_by_slice(self, timestep, nz=None, ny=None, nx=None, 
                                     batch_size=1000, dtype=np.float32, progress=True):
        """
        Extract a 3D volume at a specific timestep using slice-by-slice approach.
        
        Args:
            timestep (int): Time step to extract (0 to max_timesteps-1)
            nz (int): Number of z slices (depth)
            ny (int): Number of y pixels (height)  
            nx (int): Number of x pixels (width)
            batch_size (int): Number of coordinates to query in each batch
            dtype: NumPy data type for the output volume
            progress (bool): Show progress bar
            
        Returns:
            np.ndarray: 3D volume array of shape (nz, ny, nx)
        """
        # Use default dimensions if not specified
        if nz is None: nz = self.default_nz
        if ny is None: ny = self.default_ny  
        if nx is None: nx = self.default_nx
        
        if timestep < 0 or timestep >= self.max_timesteps:
            raise ValueError(f"Timestep {timestep} out of range [0, {self.max_timesteps-1}]")
        
        print(f"Extracting volume at timestep {timestep}")
        print(f"Volume dimensions: {nz} x {ny} x {nx}")
        print(f"Using batch size: {batch_size}")
        
        # Initialize volume array
        volume = np.zeros((nz, ny, nx), dtype=dtype)
        
        # Generate coordinate mappings for the full space
        z_coords = np.linspace(0, self.default_nz - 1, nz) if nz > 1 else [0]
        y_coords = np.linspace(0, self.default_ny - 1, ny) if ny > 1 else [0] 
        x_coords = np.linspace(0, self.default_nx - 1, nx) if nx > 1 else [0]
        
        # Process slice by slice to manage memory efficiently
        with tqdm(total=nz, desc="Extracting slices", disable=not progress) as pbar_z:
            for z_idx in range(nz):
                z_coord = z_coords[z_idx]
                
                # Create coordinate batch for this z slice
                coords_batch = []
                output_indices = []  # Track where each result goes
                
                for y_idx in range(ny):
                    y_coord = y_coords[y_idx]
                    
                    for x_idx in range(nx):
                        x_coord = x_coords[x_idx]
                        
                        coords_batch.append([timestep, z_coord, y_coord, x_coord])
                        output_indices.append((z_idx, y_idx, x_idx))
                        
                        # Process batch when it reaches batch_size or at the end
                        if len(coords_batch) >= batch_size or (y_idx == ny-1 and x_idx == nx-1):
                            # Query the model for this batch
                            values = self.query_tool.query_batch_coordinates(coords_batch, normalize=True)
                            
                            # Place values back into the volume
                            for i, value in enumerate(values):
                                out_z, out_y, out_x = output_indices[i]
                                volume[out_z, out_y, out_x] = value
                            
                            # Clear batch for next iteration
                            coords_batch = []
                            output_indices = []
                
                pbar_z.update(1)
        
        return volume
    
    def extract_volume_vectorized(self, timestep, nz=None, ny=None, nx=None, 
                                 chunk_size=100000, dtype=np.float32, progress=True):
        """
        Extract a 3D volume using vectorized coordinate generation (more memory efficient).
        
        Args:
            timestep (int): Time step to extract
            nz, ny, nx (int): Volume dimensions
            chunk_size (int): Number of coordinates to process at once
            dtype: NumPy data type for output
            progress (bool): Show progress bar
            
        Returns:
            np.ndarray: 3D volume array of shape (nz, ny, nx)
        """
        # Use default dimensions if not specified
        if nz is None: nz = self.default_nz
        if ny is None: ny = self.default_ny
        if nx is None: nx = self.default_nx
        
        if timestep < 0 or timestep >= self.max_timesteps:
            raise ValueError(f"Timestep {timestep} out of range [0, {self.max_timesteps-1}]")
        
        print(f"Extracting volume at timestep {timestep} (vectorized)")
        print(f"Volume dimensions: {nz} x {ny} x {nx}")
        print(f"Coordinate mapping:")
        print(f"  z: [0, {nz-1}] → [0, {self.default_nz-1}] (training space)")
        print(f"  y: [0, {ny-1}] → [0, {self.default_ny-1}] (training space)")  
        print(f"  x: [0, {nx-1}] → [0, {self.default_nx-1}] (training space)")
        print(f"Using chunk size: {chunk_size}")
        
        # Generate all coordinates
        print("Generating coordinates...")
        
        # Create coordinate arrays that span the full trained coordinate space
        # regardless of the sampling resolution
        z_indices = np.linspace(0, self.default_nz - 1, nz)
        y_indices = np.linspace(0, self.default_ny - 1, ny)
        x_indices = np.linspace(0, self.default_nx - 1, nx)
        
        z_coords, y_coords, x_coords = np.meshgrid(
            z_indices, y_indices, x_indices, indexing='ij'
        )
        
        # Flatten coordinate arrays
        z_flat = z_coords.flatten()
        y_flat = y_coords.flatten()  
        x_flat = x_coords.flatten()
        t_flat = np.full_like(z_flat, timestep)
        
        total_voxels = len(z_flat)
        print(f"Total voxels to process: {total_voxels:,}")
        
        # Initialize output array
        volume_flat = np.zeros(total_voxels, dtype=dtype)
        
        # Process in chunks
        num_chunks = (total_voxels + chunk_size - 1) // chunk_size
        
        with tqdm(total=num_chunks, desc="Processing chunks", disable=not progress) as pbar:
            for i in range(0, total_voxels, chunk_size):
                end_idx = min(i + chunk_size, total_voxels)
                
                # Create coordinate batch for this chunk
                coords_chunk = np.column_stack([
                    t_flat[i:end_idx],
                    z_flat[i:end_idx], 
                    y_flat[i:end_idx],
                    x_flat[i:end_idx]
                ])
                
                # Query the model
                values = self.query_tool.query_batch_coordinates(coords_chunk.tolist(), normalize=True)
                
                # Store results
                volume_flat[i:end_idx] = values
                
                pbar.update(1)
        
        # Reshape back to 3D volume
        volume = volume_flat.reshape(nz, ny, nx)
        
        return volume
    
    def save_volume_raw(self, volume, output_path, dtype=np.float32):
        """
        Save volume as a .raw file.
        
        Args:
            volume (np.ndarray): 3D volume array
            output_path (str): Path to save the .raw file
            dtype: Data type for the output file
        """
        # Convert to specified dtype if needed
        if volume.dtype != dtype:
            volume = volume.astype(dtype)
        
        # Save as raw binary file
        with open(output_path, 'wb') as f:
            volume.tobytes('C')  # C-order (row-major)
            f.write(volume.tobytes())
        
        print(f"Volume saved to: {output_path}")
        print(f"Dimensions: {volume.shape}")
        print(f"Data type: {volume.dtype}")
        print(f"Value range: [{volume.min():.6f}, {volume.max():.6f}]")
        print(f"File size: {os.path.getsize(output_path) / (1024**2):.2f} MB")
    
    def save_volume_info(self, volume, output_path, timestep, additional_info=None):
        """
        Save volume metadata as a text file.
        
        Args:
            volume (np.ndarray): The volume array
            output_path (str): Path for the info file (will add .info extension)
            timestep (int): The timestep that was extracted
            additional_info (dict): Additional information to include
        """
        info_path = str(output_path).replace('.raw', '.info')
        
        with open(info_path, 'w') as f:
            f.write(f"Volume Information\n")
            f.write(f"==================\n\n")
            f.write(f"Checkpoint: {self.query_tool.checkpoint_path}\n")
            f.write(f"Config: {self.query_tool.config_path}\n")
            f.write(f"Timestep: {timestep}\n")
            f.write(f"Dimensions (Z,Y,X): {volume.shape}\n")
            f.write(f"Data type: {volume.dtype}\n")
            f.write(f"Value range: [{volume.min():.6f}, {volume.max():.6f}]\n")
            f.write(f"Mean value: {volume.mean():.6f}\n")
            f.write(f"Std deviation: {volume.std():.6f}\n")
            f.write(f"File size: {os.path.getsize(output_path) / (1024**2):.2f} MB\n")
            f.write(f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            if additional_info:
                f.write(f"\nAdditional Information:\n")
                for key, value in additional_info.items():
                    f.write(f"{key}: {value}\n")
                    
            # Model information
            model_info = self.query_tool.get_model_info()
            f.write(f"\nModel Information:\n")
            for key, value in model_info.items():
                if key != 'geometry':  # Skip detailed geometry
                    f.write(f"{key}: {value}\n")
        
        print(f"Volume info saved to: {info_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract 3D volume from INR checkpoint")
    parser.add_argument('--checkpoint', '-c', required=True,
                       help='Path to the checkpoint .pth file')
    parser.add_argument('--config',
                       help='Path to the config YAML file (optional)')
    parser.add_argument('--timestep', '-t', type=int, required=True,
                       help='Timestep to extract (e.g., 90)')
    parser.add_argument('--output', '-o', required=True,
                       help='Output .raw file path (e.g., volume_t90.raw)')
    parser.add_argument('--resolution', nargs=3, type=int, metavar=('NZ', 'NY', 'NX'),
                       help='Volume resolution (default: from config). Will be mapped to full coordinate space. '\
                            'E.g., --resolution 256 256 256 samples the full volume at half resolution.')
    parser.add_argument('--method', choices=['slice', 'vectorized'], default='vectorized',
                       help='Extraction method (default: vectorized)')
    parser.add_argument('--batch-size', type=int, default=10000,
                       help='Batch size for coordinate queries (default: 10000)')
    parser.add_argument('--chunk-size', type=int, default=100000,
                       help='Chunk size for vectorized method (default: 100000)')
    parser.add_argument('--dtype', choices=['float32', 'float64', 'uint8', 'uint16'], 
                       default='float32', help='Output data type (default: float32)')
    parser.add_argument('--no-progress', action='store_true',
                       help='Disable progress bars')
    parser.add_argument('--save-info', action='store_true',
                       help='Save volume metadata to .info file')
    
    args = parser.parse_args()
    
    # Convert dtype string to numpy dtype
    dtype_map = {
        'float32': np.float32,
        'float64': np.float64,
        'uint8': np.uint8,
        'uint16': np.uint16
    }
    output_dtype = dtype_map[args.dtype]
    
    try:
        # Initialize volume extractor
        print("Initializing volume extractor...")
        extractor = VolumeExtractor(args.checkpoint, args.config)
        
        # Get volume dimensions
        if args.resolution:
            nz, ny, nx = args.resolution
        else:
            nz = ny = nx = None  # Use defaults from config
        
        # Extract volume
        start_time = time.time()
        
        if args.method == 'slice':
            volume = extractor.extract_volume_slice_by_slice(
                timestep=args.timestep,
                nz=nz, ny=ny, nx=nx,
                batch_size=args.batch_size,
                dtype=output_dtype,
                progress=not args.no_progress
            )
        else:  # vectorized
            volume = extractor.extract_volume_vectorized(
                timestep=args.timestep,
                nz=nz, ny=ny, nx=nx,
                chunk_size=args.chunk_size,
                dtype=output_dtype,
                progress=not args.no_progress
            )
        
        extraction_time = time.time() - start_time
        print(f"\nExtraction completed in {extraction_time:.2f} seconds")
        
        # Save volume
        print("\nSaving volume...")
        extractor.save_volume_raw(volume, args.output, dtype=output_dtype)
        
        # Save metadata if requested
        if args.save_info:
            additional_info = {
                'extraction_method': args.method,
                'extraction_time_seconds': f"{extraction_time:.2f}",
                'batch_size': args.batch_size if args.method == 'slice' else args.chunk_size,
            }
            extractor.save_volume_info(volume, args.output, args.timestep, additional_info)
        
        print(f"\nVolume extraction completed successfully!")
        print(f"Output file: {args.output}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())