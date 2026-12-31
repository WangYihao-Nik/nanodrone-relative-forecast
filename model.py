"""Frame-relative, multi-horizon regression for recorded NanoDrone data.
Offline 50-step evaluation only. All sequences belong to the public benchmark.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
import torch
from torch import nn

def data(ds,stride=3):
    x,y=[],[]
    for u,o in ds:
        ts=np.arange(0,len(u)-50,stride)[:,None]
        x.append(u[ts+np.arange(50)])
        y.append(o[ts+np.arange(51)])
    return np.concatenate(x),np.concatenate(y)
def basis(u,y):
    r=R.from_quat(y[:,6:10])
    xa=r.inv().apply(y[:,3:6])
    omega=y[:,10:]
    grav=r.inv().as_matrix()[:,:,2]
    return np.column_stack((xa,omega,grav[:,:2]*4.,(grav[:,2]-1)*12)),r
def truth(y,h,r):
    z=y[:,0];t=y[:,h]
    return np.column_stack((r.inv().apply(t[:,:3]-z[:,:3]-z[:,3:6]*h*.01),r.inv().apply(t[:,3:6]-z[:,3:6]),(r.inv()*R.from_quat(t[:,6:10])).as_rotvec(),t[:,10:]))
def transform(w):
    m=np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,-1,1],[1,-1,1,-1]])*.25
    return np.matmul(w,m.T)
def create_inputs(u,y0):
    x,r=basis(u,y0)
    v=transform((u/1750.)**2-1.)*np.array([5.,20.,20.,20.])
    w=np.diff(v,axis=1,prepend=v[:,:1])
    h=np.arange(1,51,dtype=float)
    timed=np.concatenate([v,w,np.cumsum(v,axis=1)/h[None,:,None],(v[:,:,0:1]*.4)*v],axis=-1)
    return torch.tensor(x,dtype=torch.float),torch.tensor(timed,dtype=torch.float),r
def encode(u,y):
    x,q,r=create_inputs(u,y[:,0])
    target=np.stack([truth(y,h,r)for h in range(1,51)],1)
    t=np.arange(1,51)[None,:,None]/100.
    target[:,:,:3]/=t
    target[:,:,6:9]/=t
    return x,q,torch.tensor(target,dtype=torch.float)
def weights():
    t=torch.arange(1.,51.)[None,:,None]*.02
    return torch.cat((torch.ones(3)*.23,torch.ones(3)*.55,torch.ones(3)*.55,torch.ones(3)*.65))[None,None,:]*(.3+.7*t.sqrt())
class Net(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.s=nn.Sequential(nn.Linear(9,w),nn.Tanh())
        self.core=nn.GRU(16+10,w,batch_first=True)
        self.out=nn.Sequential(nn.Linear(w+9+16+1,w),nn.SiLU(),nn.Linear(w,12))
        self.register_buffer('t',torch.arange(1,51).float()[None,:,None]*.02)
    def forward(self,x,q):
        u=torch.cat((x[:,None,:].expand(-1,50,-1),q,self.t.expand(len(x),-1,-1)),2)
        a,h=self.core(u,self.s(x)[None])
        return self.out(torch.cat((u,a),2))
class Net(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.s=nn.Sequential(nn.Linear(9,w),nn.Tanh())
        self.core=nn.GRU(16+10,w,batch_first=True)
        self.out=nn.Sequential(nn.Linear(w+9+16+1,w),nn.SiLU(),nn.Linear(w,12))
        self.register_buffer('t',torch.arange(1,51).float()[None,:,None]*.02)
    def forward(self,x,q):
        u=torch.cat((x[:,None,:].expand(-1,50,-1),q,self.t.expand(len(x),-1,-1)),2)
        a,h=self.core(u,self.s(x)[None])
        return self.out(torch.cat((u,a),2))
def metric(t,z):
    e=t-z
    h=torch.arange(1.,51.)[None,:]*.01
    a=e.reshape(len(e),50,4,3).norm(dim=3)
    a[:,:,[0,2]]*=h[:,:,None]
    return a.mean(0).sum(0).numpy()
def trainN(train,w=48,steps=1500,batch=128,seed=193,rate=.006,shrink=.0):
    torch.manual_seed(seed)
    net=Net(w)
    opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=.03)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,rate,total_steps=steps,pct_start=.1)
    x,q,t=train;wt=weights()
    
    for j in range(1,steps+1):
        ii=torch.randint(0,len(x),(batch,))
        a=x[ii];b=q[ii]
        sg=torch.randint(0,2,(batch,2))*2.-1.
        c=torch.ones(batch,1)
        s=torch.column_stack((sg,c))
        d=torch.column_stack((sg[:,1],sg[:,0],sg[:,0]*sg[:,1]))
        dx=torch.cat([s,d,s],1)
        dy=torch.cat([s,s,d,d],1)
        a=a*dx
        b=b*torch.cat((c,d),1).repeat(1,4)[:,None,:]
        target=t[ii]*dy[:,None,:]
        if shrink:
            c=torch.randn((batch,1,4))*shrink
            c[:,:,0]*=.1; c[:,:,3]*=1.4
            b=b.clone();b[:,:,:4]+=c;b[:,:,8:12]+=c
        p=net(a,b)
        e=(p-target)/wt
        loss=(e*e+.025).sqrt().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sch.step()
    return net.eval()


def train_model(train):
    torch.set_num_threads(1)
    xp, yp = data([(traj.u, traj.y) for traj in train], stride=3)
    corpus=encode(xp,yp)
    del xp,yp
    return [trainN(corpus, w=48,steps=1900,shrink=bias,seed=seed)
            for seed,bias in [(193, .12),(1154, .055)]]


@torch.inference_mode()
def forecast(networks, initial, motor_inputs):
    # initial contains one state per window and motor_inputs only its 50 motor samples.
    x,q,r=create_inputs(motor_inputs,initial)
    out=[]
    for i in range(0,len(x),192):
        a,b=x[i:i+192],q[i:i+192]
        out.append(torch.stack([net(a,b) for net in networks]).mean(0))
    raw=torch.cat(out).numpy().astype(float)
    result=[]
    for h in range(1,51):
        dt=h*.01
        v=raw[:,h-1]
        p=initial[:,:3]+dt*(initial[:,3:6]+r.apply(v[:,:3]))
        speed=initial[:,3:6]+r.apply(v[:,3:6])
        orientation=(r*R.from_rotvec(v[:,6:9]*dt)).as_quat()
        result.append(np.column_stack((p,speed,orientation,v[:,9:12])))
    return np.stack(result,1)
