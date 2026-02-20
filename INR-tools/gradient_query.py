#!/usr/bin/env python3
import sys
import os
from checkpoint_query import CheckpointQueryTool
import torch


def query_gradient(query_tool, t, z, y, x):
    """
    Compute the gradient of model output with respect to input coordinates (t, z, y, x).
    
    Args:
        query_tool: CheckpointQueryTool instance with loaded model
        t, z, y, x: Coordinates to query
        
    Returns:
        dict: Dictionary containing {'dt': grad_t, 'dz': grad_z, 'dy': grad_y, 'dx': grad_x}
    """

    query_tool.model.eval()
    # Create coordinate tensor with requires_grad=True to track gradients
    coords = [t, z, y, x]

    # Normalize coordinates the same way as in query_coordinates
    if query_tool.config and 'geom' in query_tool.config:
        geom = query_tool.config['geom']
        if 'nrows' in geom and 'ncols' in geom:
            coords[1] = -1 + coords[1] / geom['nrows'] * 2  # z
            coords[2] = -1 + coords[2] / geom['ncols'] * 2  # y
            coords[3] = -1 + coords[3] / geom['ncols'] * 2  # x
        if 'nangles' in geom:
            coords[0] = -1 + coords[0] / geom['nangles'] * 2  # t
    
    coords_leaf  = torch.tensor([coords], dtype=torch.float32, requires_grad=True)
    coords_in = coords_leaf.unsqueeze(0)  # Add batch dimension
    output = query_tool.model(coords_in)
    
    # Compute gradients
    output.backward()
    
    # Extract gradients
    gradients = coords_leaf.grad[0, :]  # Remove batch and sequence dimensions
    
    # Return gradients as dictionary
    return {
        'dt': float(gradients[0].item()),
        'dz': float(gradients[1].item()),
        'dy': float(gradients[2].item()),
        'dx': float(gradients[3].item())
    }

def query_gradient_finite_difference(query_tool, t, z, y, x, epsilon=1e-6):
    """
    Verify gradient using numerical approximation (finite differences).
    Compares analytical gradients from backward() with numerical gradients from forward passes.
    
    Args:
        query_tool: CheckpointQueryTool instance with loaded model
        t, z, y, x: Coordinates to verify
        epsilon: Small perturbation value for finite differences
    Returns:
        dict: Contains numerical gradients
    """
    query_tool.model.eval()
    # Compute numerical gradients using finite differences: (f(x+h) - f(x-h)) / (2h)
    numerical = {}

    # ∂f/∂t - perturb time coordinate
    f_t_plus = query_tool.query_coordinates(t + epsilon, z, y, x)
    f_t_minus = query_tool.query_coordinates(t - epsilon, z, y, x)
    numerical['dt'] = (f_t_plus - f_t_minus) / (2 * epsilon)
    
    # ∂f/∂z - perturb z coordinate
    f_z_plus = query_tool.query_coordinates(t, z + epsilon, y, x)
    f_z_minus = query_tool.query_coordinates(t, z - epsilon, y, x)
    numerical['dz'] = (f_z_plus - f_z_minus) / (2 * epsilon)
    
    # ∂f/∂y - perturb y coordinate
    f_y_plus = query_tool.query_coordinates(t, z, y + epsilon, x)
    f_y_minus = query_tool.query_coordinates(t, z, y - epsilon, x)
    numerical['dy'] = (f_y_plus - f_y_minus) / (2 * epsilon)
    
    # ∂f/∂x - perturb x coordinate
    f_x_plus = query_tool.query_coordinates(t, z, y, x + epsilon)
    f_x_minus = query_tool.query_coordinates(t, z, y, x - epsilon)
    numerical['dx'] = (f_x_plus - f_x_minus) / (2 * epsilon)
    
    return {
        'dt': numerical['dt'],
        'dz': numerical['dz'],
        'dy': numerical['dy'],
        'dx': numerical['dx']
    }
 
            
if __name__ == "__main__":
    # Path to checkpoint
    checkpoint_path = "../S03_001/launch_sigt0_1_sigs0_1/ckpt_latest.pth"
    # Load model
    print(f"Loading checkpoint: {checkpoint_path}")
    query_tool = CheckpointQueryTool(checkpoint_path)

    
    import time
    time_start = time.time()
    for i in range(10000):
        t = torch.rand(1).item() * 180  # Random time between 0 and 180
        z = torch.rand(1).item() * 512  # Random z between 0 and 512
        y = torch.rand(1).item() * 512  # Random y between 0 and 512
        x = torch.rand(1).item() * 512  # Random x between 0 and 512
        query_gradient(query_tool, t, z, y, x)
    time_end = time.time()

    print(f"Queried gradients for 10000 random coordinates in {time_end - time_start:.4f} seconds")

    time_start = time.time()
    for i in range(10000):
        t = torch.rand(1).item() * 180  # Random time between 0 and 180
        z = torch.rand(1).item() * 512  # Random z between 0 and 512
        y = torch.rand(1).item() * 512  # Random y between 0 and 512
        x = torch.rand(1).item() * 512  # Random x between 0 and 512
        grad_numerical = query_gradient_finite_difference(query_tool, t, z, y, x)
    time_end = time.time()

    print(f"Queried numerical gradients for 10000 random coordinates in {time_end - time_start:.4f} seconds")