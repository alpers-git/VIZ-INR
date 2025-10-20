#!/usr/bin/env python3
"""
Export PyTorch model weights to a simple binary format for C++ loading.
"""
import torch
import struct
import argparse
import numpy as np

def export_weights_binary(checkpoint_path, output_path):
    """Export model weights to binary format."""
    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = ckpt['nn_model']
    
    # Extract Gaussian features
    gauss = state_dict['module.gauss'].numpy()  # Shape: (4, 128)
    
    # Extract all linear layers (weight and bias)
    layers = []
    layer_idx = 0
    while True:
        weight_key = f'module.fcnn.nn.{layer_idx}.weight'
        bias_key = f'module.fcnn.nn.{layer_idx}.bias'
        
        if weight_key not in state_dict:
            break
            
        weight = state_dict[weight_key].numpy()  # Shape: (out_features, in_features)
        bias = state_dict[bias_key].numpy()  # Shape: (out_features,)
        
        layers.append({
            'weight': weight,
            'bias': bias
        })
        
        # Skip Swish activation (layer_idx + 1) and BatchNorm if present
        layer_idx += 2
    
    print(f"Loaded {len(layers)} layers")
    print(f"Gaussian features shape: {gauss.shape}")
    
    for i, layer in enumerate(layers):
        print(f"Layer {i}: weight {layer['weight'].shape}, bias {layer['bias'].shape}")
    
    # Write to binary file
    with open(output_path, 'wb') as f:
        # Write header
        # Format: num_layers (int32), gauss_rows (int32), gauss_cols (int32)
        f.write(struct.pack('iii', len(layers), gauss.shape[0], gauss.shape[1]))
        
        # Write Gaussian features (row-major order)
        gauss_flat = gauss.flatten(order='C')  # C-style (row-major)
        f.write(gauss_flat.astype(np.float32).tobytes())
        
        # Write each layer
        for layer in layers:
            weight = layer['weight']
            bias = layer['bias']
            
            # Write dimensions: out_features, in_features
            f.write(struct.pack('ii', weight.shape[0], weight.shape[1]))
            
            # Write weight matrix (row-major order)
            weight_flat = weight.flatten(order='C')
            f.write(weight_flat.astype(np.float32).tobytes())
            
            # Write bias vector
            f.write(bias.astype(np.float32).tobytes())
    
    print(f"\nWeights exported to: {output_path}")
    return gauss, layers

def test_inference(checkpoint_path, coords):
    """Test inference with the checkpoint to verify."""
    import sys
    sys.path.append('meinr_lite')
    from model import NNModel
    
    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = ckpt['nn_model']
    
    # Create model (from config_parallel_S04_018.yaml)
    model = NNModel(
        N_dim=4,
        N_feat=128,
        N_layers=5,
        batch_norm=False,
        sigma_t=0.01,
        sigma_s=0.3,
        scale_lac=0.1,
        prior_regp=0.0
    )
    
    # Remove 'module.' prefix from state dict keys (from DataParallel)
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('module.', '')
        new_state_dict[new_key] = v
    
    model.load_state_dict(new_state_dict)
    model.eval()
    
    # Test inference
    with torch.no_grad():
        # Normalize coordinates to [-1, 1]
        t, z, y, x = coords
        nangles, nrows, ncols = 181, 512, 512
        
        norm_t = -1.0 + (t / nangles) * 2.0
        norm_z = -1.0 + (z / nrows) * 2.0
        norm_y = -1.0 + (y / ncols) * 2.0
        norm_x = -1.0 + (x / ncols) * 2.0
        
        input_tensor = torch.tensor([[norm_t, norm_z, norm_y, norm_x]], dtype=torch.float32)
        input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension
        
        output = model(input_tensor)
        print(f"\nTest inference at coords t={t}, z={z}, y={y}, x={x}")
        print(f"Normalized coords: t={norm_t:.6f}, z={norm_z:.6f}, y={norm_y:.6f}, x={norm_x:.6f}")
        print(f"PyTorch predicted value: {output.item():.8f}")
    
    return output.item()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export PyTorch weights to binary format')
    parser.add_argument('-c', '--checkpoint', required=True, help='Path to PyTorch checkpoint (.pth)')
    parser.add_argument('-o', '--output', required=True, help='Output binary file path')
    parser.add_argument('--test', nargs=4, type=float, metavar=('T', 'Z', 'Y', 'X'),
                        help='Test coordinates for inference validation')
    
    args = parser.parse_args()
    
    # Export weights
    gauss, layers = export_weights_binary(args.checkpoint, args.output)
    
    # Test if requested
    if args.test:
        test_inference(args.checkpoint, args.test)
