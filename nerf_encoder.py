import numpy as np
import torch
import torch.nn as nn

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
   device=torch.device('cpu')

def encoding(x, L=10):
  res = [x]
  for i in range(L):
    for fn in [torch.sin, torch.cos]:
      res.append(fn(2 ** i * torch.pi * x))
  return torch.cat(res,dim=-1)

class NeRF(nn.Module):
    def __init__(self,pos_enc_dim=63,view_enc_dim=27,hidden_dim=256):
        super().__init__()
        self.pos_enc_dim = pos_enc_dim
        self.view_enc_dim = view_enc_dim
        self.linear_1 = nn.Linear(pos_enc_dim, hidden_dim)
        self.pre_skip_linear = nn.Sequential()
        for _ in range(4):
           self.pre_skip_linear.append(nn.Linear(hidden_dim,hidden_dim))
           self.pre_skip_linear.append(nn.ReLU())
        self.linear_skip = nn.Sequential(nn.Linear(hidden_dim+pos_enc_dim,hidden_dim),nn.ReLU())
        self.post_skip_linear = nn.Sequential()
        for _ in range(2):
            self.post_skip_linear.append(nn.Linear(hidden_dim,hidden_dim))
            self.post_skip_linear.append(nn.ReLU())
                                         
        self.density_linear = nn.Sequential(nn.Linear(hidden_dim,1),nn.ReLU())
        self.linear_2=nn.Linear(hidden_dim,hidden_dim)
        self.color_linear_1=nn.Sequential(nn.Linear(hidden_dim+view_enc_dim,hidden_dim//2)
                                         ,nn.ReLU())
        self.color_linear_2=nn.Sequential(nn.Linear(hidden_dim//2,3),
                                         nn.Sigmoid())
    def forward(self,input):
        positions=input[:,:,:3]
        view_dir=input[:,:,3:]
        
        pos_enc=encoding(positions,L=10)
        view_enc=encoding(view_dir,L=4)

        x=self.linear_1(pos_enc)
        x=self.pre_skip_linear(x)
        #Skip connection
        x=torch.cat([x,pos_enc],dim=-1)

        x=self.linear_skip(x)

        x=self.post_skip_linear(x)
     

        #Density
        sigma=self.density_linear(x)

        x=self.linear_2(x)

        #view connection

        x=torch.cat([x,view_enc],dim=-1)
        x=self.color_linear_1(x)

        #color prediction
        rgb=self.color_linear_2(x)
        return torch.cat([rgb,sigma],dim=-1)

        



           
    