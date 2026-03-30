import numpy as np
import torch
import matplotlib.pyplot as plt 
from ray_maker import get_rays,render_rays

from nerf_encoder import NeRF

data=np.load("tiny_nerf_data.npz")
device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
poses=data["poses"]
theta=-np.pi/3
phi=np.pi/4
radius=3.0

######################### makes pherical coordinates into c2w matrix
def spherical_to_c2w(theta, phi, r):
    # --- Rotation around Y (theta)
    R_theta = np.array([
        [ np.cos(theta), 0, np.sin(theta)],
        [ 0,             1, 0            ],
        [-np.sin(theta), 0, np.cos(theta)]
    ])

    # --- Rotation around X (phi)
    R_phi = np.array([
        [1, 0,              0             ],
        [0, np.cos(phi),   -np.sin(phi)],
        [0, np.sin(phi),    np.cos(phi)]
    ])

    # --- Combined rotation
    R = R_theta @ R_phi

    # --- Camera position (start at z = r, rotate it)
    cam_pos = R @ np.array([0, 0, r])

    # --- Build c2w
    c2w = np.eye(4)
    c2w[0,0],c2w[0,1]=0,1
    c2w[1,1],c2w[1,0]=0,1


    c2w[:3, :3] = R@c2w[:3, :3]
    c2w[:3, 3] = cam_pos

    return c2w

def plot_camera(c2w, axis_len=0.2):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # --- World origin
    origin = np.array([0, 0, 0])
    ax.scatter(*origin, s=100)
    ax.text(*origin, "World")

    # --- Camera position
    cam_pos = c2w[:3, 3]
    ax.scatter(*cam_pos, s=100)
    ax.text(*cam_pos, "Camera")

    # --- Camera axes
    right = c2w[:3, 0]
    up = c2w[:3, 1]
    forward = c2w[:3, 2]

    # Draw axes as arrows
    ax.quiver(*cam_pos, *right, length=axis_len*3,color='r')
    ax.quiver(*[0,0,0],*[1,0,0], length=axis_len,color='r', linestyle='dashed')
    ax.quiver(*cam_pos, *up, length=axis_len*3,color='g')
    ax.quiver(*[0,0,0],*[0,1,0], length=axis_len,color='g', linestyle='dashed')
    ax.quiver(*cam_pos, *forward, length=axis_len*3,color='b')
    ax.quiver(*[0,0,0],*[0,0,1], length=axis_len,color='b', linestyle='dashed')

    # --- Draw line of sight
    ax.plot(
        [cam_pos[0], origin[0]],
        [cam_pos[1], origin[1]],
        [cam_pos[2], origin[2]]
    )

    # --- Formatting
    ax.set_xlim([-1.5, 1.5])
    ax.set_ylim([-1.5, 1.5])
    ax.set_zlim([-1.5, 1.5])

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    plt.show()


c2w=spherical_to_c2w(theta,phi , radius)


data=np.load("tiny_nerf_data.npz")
images=data["images"]
focal=data["focal"]
H,W=images.shape[1:3]
c2w_torch=torch.from_numpy(c2w).float().to(device)
rays_o,rays_d=get_rays(H,W,focal,c2w_torch) 



model=NeRF().to(device)
#load parameters
model.load_state_dict(torch.load("model.pth",map_location=device))
model.eval()

with torch.no_grad():
    rays_o=rays_o.to(device)
    rays_d=rays_d.to(device)
    rgb,depth,acc=render_rays(model,rays_o,rays_d,near=2.0,far=6.0,
                              N_samples=64,device=device,rand=False)
    rgb=rgb.reshape(H,W,3).cpu().numpy()
    plt.imshow(rgb)
    plt.title("Rendered Image from Novel View")
    plt.axis('off')
    plt.show()
