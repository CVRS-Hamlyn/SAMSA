import torch


def pearson_correlation_torch(reference_spectra, spectra):
    """
    Compute Pearson correlation coefficient using PyTorch.
    
    Args:
        reference_spectra (torch.Tensor): Reference spectra (C, dim)
        spectra (torch.Tensor): Comparison spectra (N, dim)
    
    Returns:
        torch.Tensor: Correlation coefficients (C, N)
    """
    # Center the data by subtracting means
    ref_mean = torch.mean(reference_spectra, dim=1, keepdim=True)
    ref_centered = reference_spectra - ref_mean
    
    spectra_mean = torch.mean(spectra, dim=1, keepdim=True)
    spectra_centered = spectra - spectra_mean
    
    # Calculate numerator using matrix multiplication
    numerator = torch.mm(ref_centered, spectra_centered.t())
    
    # Calculate denominators
    ref_std = torch.sqrt(torch.sum(ref_centered ** 2, dim=1))
    spectra_std = torch.sqrt(torch.sum(spectra_centered ** 2, dim=1))
    
    # Compute correlation coefficients with broadcasting
    denominator = torch.outer(ref_std, spectra_std)
    r_values = numerator / denominator
    
    # Handle numerical instabilities
    r_values = torch.clamp(r_values, -1.0, 1.0)
    
    return r_values


def spectral_angle_torch(reference_spectra, spectra):
    """
    Compute mean spectral angle using PyTorch.
    
    Args:
        reference_spectra (torch.Tensor): Reference spectra (C, dim)
        spectra (torch.Tensor): Comparison spectra (N, dim)
    
    Returns:
        torch.Tensor: Mean spectral angles (N,)
    """
    # Normalize vectors
    ref_norm = reference_spectra / torch.norm(reference_spectra, dim=1)[:, None]
    spectra_norm = spectra / torch.norm(spectra, dim=1)[:, None]
    
    # Compute dot product for all pairs (C, N)
    dot_products = torch.mm(ref_norm, spectra_norm.t())
    
    # Compute arccos and mean across reference spectra
    angles = torch.arccos(torch.clamp(dot_products, -1, 1))
    return angles

# Example usage
if __name__ == "__main__":

    # PyTorch example
    ref_torch = torch.rand(2, 100)
    spectra_torch = torch.rand(10, 100)
    torch_angles = spectral_angle_torch(ref_torch, spectra_torch)
    print(torch_angles.shape)
    pcc_angles = pearson_correlation_torch(ref_torch, spectra_torch)
    print(pcc_angles.shape)