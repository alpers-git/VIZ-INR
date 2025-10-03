
"""
Simple Raw Volume File Loader

A clean, focused library for loading and accessing raw volume files with their
corresponding .info metadata files.

Usage:
    from utils import RawVolume
    
    # Load volume (auto-detects .info file)
    volume = RawVolume('data.raw')
    
    # Access volume data
    data = volume.volume  # Full 3D array
    print(volume.shape)   # (Z, Y, X) dimensions
    
    # Get subvolumes
    subvol = volume.get_subvolume(z_range=(10, 20), y_range=(50, 100))
    
    # Direct numpy-style indexing
    slice_data = volume[10]        # Z slice
    region = volume[10:20, :, 50:100]  # 3D region
"""

import os
import re
import numpy as np
from pathlib import Path

class RawInfoFile:
    """Class to parse and store information from .info files."""
    
    def __init__(self, info_path):
        """
        Initialize by parsing the info file.
        
        Args:
            info_path (str): Path to the .info file
        """
        self.info_path = info_path
        self.dimensions = None
        self.data_type = None
        self.value_range = None
        
        self._parse_info_file()
    
    def _parse_info_file(self):
        """Parse the .info file to extract metadata."""
        if not os.path.exists(self.info_path):
            raise FileNotFoundError(f"Info file not found: {self.info_path}")
        
        with open(self.info_path, 'r') as f:
            content = f.read()
        
        # Parse dimensions (Z,Y,X): (512, 512, 512)
        dim_match = re.search(r'Dimensions \(Z,Y,X\): \((\d+), (\d+), (\d+)\)', content)
        if dim_match:
            self.dimensions = (int(dim_match.group(1)), int(dim_match.group(2)), int(dim_match.group(3)))
        
        # Parse data type
        dtype_match = re.search(r'Data type: (\w+)', content)
        if dtype_match:
            self.data_type = dtype_match.group(1)
        
        # Parse value range: [-0.111705, 0.207458]
        range_match = re.search(r'Value range: \[([-+]?\d*\.?\d+), ([-+]?\d*\.?\d+)\]', content)
        if range_match:
            self.value_range = (float(range_match.group(1)), float(range_match.group(2)))
    
    def get_numpy_dtype(self):
        """Convert string data type to numpy dtype."""
        dtype_map = {
            'float32': np.float32,
            'float64': np.float64,
            'uint8': np.uint8,
            'uint16': np.uint16,
            'int8': np.int8,
            'int16': np.int16,
            'int32': np.int32,
            'int64': np.int64
        }
        if self.data_type is None:
            return np.float32
        return dtype_map.get(self.data_type, np.float32)


class RawVolume:
    """Simple raw volume file loader."""
    
    def __init__(self, raw_path, info_path=None):
        """
        Initialize the volume loader.
        
        Args:
            raw_path (str): Path to the .raw file
            info_path (str, optional): Path to the .info file. If None, inferred from raw_path
        """
        self.raw_path = raw_path
        
        # Auto-determine info path if not provided
        if info_path is None:
            self.info_path = str(Path(raw_path).with_suffix('.info'))
        else:
            self.info_path = info_path
        
        # Validate file existence
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"Raw file not found: {raw_path}")
        if not os.path.exists(self.info_path):
            raise FileNotFoundError(f"Info file not found: {self.info_path}")
        
        # Parse info file
        self.info = RawInfoFile(self.info_path)
        self._volume = None
    
    @property
    def volume(self):
        """Get the volume data, loading it if necessary."""
        if self._volume is None:
            self._volume = self._load_volume()
        return self._volume
    
    @property
    def shape(self):
        """Get the volume shape (Z, Y, X)."""
        return self.info.dimensions
    
    @property
    def dtype(self):
        """Get the volume data type."""
        return self.info.get_numpy_dtype()
    
    def _load_volume(self):
        """Load the raw volume file into memory."""
        if not self.info.dimensions:
            raise ValueError("Could not determine volume dimensions from info file")
        
        dtype = self.info.get_numpy_dtype()
        nz, ny, nx = self.info.dimensions
        total_elements = nz * ny * nx
        
        # Load the raw file
        volume_flat = np.fromfile(self.raw_path, dtype=dtype)
        
        if len(volume_flat) != total_elements:
            raise ValueError(f"File size mismatch: expected {total_elements} elements, got {len(volume_flat)}")
        
        # Reshape to 3D volume (Z, Y, X)
        volume = volume_flat.reshape(nz, ny, nx)
        return volume
    
    def get_slice(self, z_index):
        """Get a single Z slice."""
        return self.volume[z_index]
    
    def get_subvolume(self, z_range=None, y_range=None, x_range=None):
        """
        Get a subvolume within specified ranges.
        
        Args:
            z_range (tuple, optional): (z_min, z_max) inclusive
            y_range (tuple, optional): (y_min, y_max) inclusive  
            x_range (tuple, optional): (x_min, x_max) inclusive
            
        Returns:
            np.ndarray: Subvolume array
        """
        z_slice = slice(None) if z_range is None else slice(z_range[0], z_range[1] + 1)
        y_slice = slice(None) if y_range is None else slice(y_range[0], y_range[1] + 1)
        x_slice = slice(None) if x_range is None else slice(x_range[0], x_range[1] + 1)
        
        return self.volume[z_slice, y_slice, x_slice]
    
    def __getitem__(self, key):
        """Enable direct indexing of the volume."""
        return self.volume[key]
    
    def __repr__(self):
        return f"RawVolume(shape={self.shape}, dtype={self.dtype}, path='{self.raw_path}')"