
#IMPORTS
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt 
from nerf_encoder import NeRF
import time
import tqdm 
from ray_maker import get_rays, render_rays
#Device
device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

#Training Loop
def train(images,poses,H,W,focal,testpose,testimg,device,prev_model=False):
    print("Training...")
    print("training using",device)

    model=NeRF().to(device)
    if prev_model:
        model.load_state_dict(torch.load("model.pth"))

    criterion = nn.MSELoss(reduction='mean')
    optimizer=torch.optim.Adam(model.parameters(),lr=5e-4)
    scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.99)
    n_iter=5000
    n_samples=64
    i_plot=50
    psnrs=[]
    iternums=[]
    t=time.time()
    images_tensor=torch.from_numpy(images).float().to(device)
    poses_tensor=torch.from_numpy(poses).float().to(device)
    for i in tqdm.tqdm(range(n_iter)):
        
        img_i=np.random.randint(images.shape[0])
        target=images_tensor[img_i]
        pose=poses_tensor[img_i]
        rays_o,rays_d=get_rays(H,W,focal,pose)
        rays_o=rays_o.to(device)
        optimizer.zero_grad()
        rgb,depth,acc=render_rays(model,rays_o,rays_d,near=2.0,far=6.0,
                                  N_samples=n_samples
                                  ,device=device,rand=True)
        rgb=rgb.reshape(H,W,3)
        loss=criterion(rgb,target)
        loss.backward()
        optimizer.step()
        if i % i_plot == 0:
            print(f"iteration {i} loss: {loss.item():.4f},Time:{(time.time()-t)/i_plot:.2f} second per iteration")
            t=time.time()
            with torch.no_grad():
                rays_o,rays_d=get_rays(H,W,focal,testpose)              
                rgb,depth,acc=render_rays(model,rays_o,rays_d,
                                          near=2.,far=6.,N_samples=n_samples,device=device)
                rgb=rgb.reshape(H,W,3)
                loss=criterion(rgb,testimg.to(device))
                psnr=-10*torch.log10(loss)
                psnrs.append(psnr.item())
                iternums.append(i)
                plt.figure(figsize=(10,5))
                plt.subplot(121)
                plt.imshow(rgb.cpu().detach())
                plt.title(f"iteration {i} PSNR: {psnr.item():.2f}")
                plt.subplot(122)
                plt.plot(iternums,psnrs)
                plt.title("PSNR over iterations")
                plt.xlabel("Iteration")
                plt.ylabel("PSNR (dB)")
                plt.savefig(f"iteration_{i}_second_training_loop.png")
    return model



##########Loading data##########"

data=np.load("tiny_nerf_data.npz")

images=data["images"]
poses=data["poses"]
focal=data["focal"]
H,W=images.shape[1:3]

print(images.shape,poses.shape,focal,H,W)
testimg, testpose = images[101], poses[101]
images=images[:100,...,:3]


images = images[:100,...,:3]
poses = poses[:100]

testimg =  torch.from_numpy(testimg).float().to(device)
testpose = torch.from_numpy(testpose).float().to(device)    

model = train(images,poses,H,W,focal,testpose,testimg,device,prev_model=True)

torch.save(model.state_dict(), "model.pth")