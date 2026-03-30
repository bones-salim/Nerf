import torch

def get_rays(H, W, focal, c2w):
    """
    Generate rays for a given camera configuration.

    Args:
    H: Image height.
    W: Image width.
    focal: Focal length.
    c2w: Camera-to-world transformation matrix (4x4).

    Returns:
    rays_o: Ray origins (H*W, 3).
    rays_d: Ray directions (H*W, 3).
    """
    device=c2w.device
    focal=torch.from_numpy(focal).to(device)
    i,j=torch.meshgrid(
        torch.arange(W,dtype=torch.float32 ,device=device), 
        torch.arange(H,dtype=torch.float32 ,device=device), 
        indexing='xy')
    dirs=torch.stack(
        [(i-W*0.5)/focal,-(j-H*0.5)/focal,-torch.ones_like(i,device=device)],-1
    )
    rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], -1)
    rays_d=rays_d.view(-1,3)
    rays_o=c2w[:3,-1].expand(rays_d.shape)
    return rays_o, rays_d

def render_rays(network_fn,rays_o,rays_d,near,far,N_samples,device,rand=False,embed_fn=None,chunk=1024*4):
    def batchify(fn,chunk):
        return lambda inputs: torch.cat([fn(inputs[i:i+chunk]) for i in range(0, inputs.shape[0], chunk)], 0)
    z_vals = torch.linspace(near, far, steps=N_samples, device=device)
    if rand:
        z_vals += torch.rand(*z_vals.shape[:-1], N_samples, device=rays_o.device) * (far - near) / N_samples
    
    pts = rays_o[...,None,:] + rays_d[...,None,:] * z_vals[...,:,None]
        # Normalize view directions
    view_dirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
    view_dirs = view_dirs[..., None, :].expand(pts.shape)

    input_pts = torch.cat((pts, view_dirs), dim=-1)
    raw = batchify(network_fn, chunk)(input_pts)
    sigma_a = raw[...,0]  # Shape: [batch, N_samples]
    rgb = raw[...,1:]    # Shape: [batch, N_samples, 3]
    
    dists = z_vals[..., 1:] - z_vals[..., :-1]  # Shape: [batch, N_samples-1]
    dists = torch.cat([dists, torch.tensor([1e10], device=device)], -1)
        # No need to manually expand dists as broadcasting will handle it
    
    alpha = 1. - torch.exp(-sigma_a * dists)  # Shape: [batch, N_samples]
    alpha = alpha.unsqueeze(-1)  # Shape: [batch, N_samples, 1]

    # Computing transmittance
    ones_shape = (alpha.shape[0], 1, 1)
    T = torch.cumprod(
        torch.cat([
            torch.ones(ones_shape, device=device),
            1. - alpha + 1e-10
        ], dim=1),
        dim=1
    )[:, :-1]  # Shape: [batch, N_samples, 1]
    weights = alpha * T  # Shape: [batch, N_samples, 1]
    rgb_map = torch.sum(weights * rgb, dim=1)  # Sum along sample dimension
    depth_map = torch.sum(weights.squeeze(-1) * z_vals, dim=-1)  # Shape: [batch]
    acc_map = torch.sum(weights.squeeze(-1), dim=-1)  # Shape: [batch]

    return rgb_map, depth_map, acc_map
    
#### TRAINING LOOP

