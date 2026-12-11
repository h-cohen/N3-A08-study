import numpy as np, torch
torch.set_num_threads(1)
D=64
def make_phi(seed=123):
    g=torch.Generator().manual_seed(seed)
    W1=torch.randn(D,2,generator=g)*2.5; b1=torch.randn(D,generator=g)*0.5
    W2=torch.randn(D,D,generator=g)/np.sqrt(D)*1.5
    return lambda s: torch.tanh(torch.tanh(s@W1.T+b1)@W2.T)
PHI=make_phi()
BOX={'A':(-1.,0.),'B':(0.,1.)}
def step(s,a,reg):
    a=a.clamp(-1,1)
    if reg=='A':
        f=0.06*torch.stack([torch.sin(3*s[:,1]),torch.cos(3*s[:,0])],1); u=a
    else:
        f=-0.06*torch.stack([torch.sin(3*s[:,1]),torch.cos(3*s[:,0])],1); u=torch.stack([-a[:,1],a[:,0]],1)
    s2=s+0.12*u+f
    lo,hi=BOX[reg]
    return torch.stack([s2[:,0].clamp(lo,hi),s2[:,1].clamp(-1,1)],1)
def sample_states(n,reg,g):
    lo,hi=BOX[reg]
    return torch.stack([torch.rand(n,generator=g)*(hi-lo)+lo, torch.rand(n,generator=g)*2-1],1)
def data(n,reg,g):
    s=sample_states(n,reg,g); a=torch.rand(n,2,generator=g)*2-1
    return PHI(s),a,PHI(step(s,a,reg))
class WM(torch.nn.Module):
    def __init__(s,h=256):
        super().__init__(); s.net=torch.nn.Sequential(torch.nn.Linear(D+2,h),torch.nn.SiLU(),torch.nn.Linear(h,h),torch.nn.SiLU(),torch.nn.Linear(h,D))
    def forward(s,z,a): return z+s.net(torch.cat([z,a],-1))
H=8;NC=64
def cands(seed,n=NC):
    g=torch.Generator().manual_seed(int(seed)); return torch.rand(n,H,2,generator=g)*2-1
def rollout_cost(wm,z0,zg,A):  # z0,zg:(B,D); A:(B,N,H,2) -> (B,N)
    B,N=A.shape[:2]; z=z0[:,None].expand(B,N,D).reshape(B*N,D)
    Af=A.reshape(B*N,H,2)
    for t in range(H): z=wm(z,Af[:,t])
    return ((z.reshape(B,N,D)-zg[:,None])**2).sum(-1)
def true_final(s0,A,reg):
    s=s0
    for t in range(H): s=step(s,A[:,t],reg)
    return s
@torch.no_grad()
def plan_eval(wm,reg,n=200,seed=999):
    g=torch.Generator().manual_seed(seed)
    s0=sample_states(n,reg,g); sg=sample_states(n,reg,g)
    A=torch.stack([cands(seed*1000+i) for i in range(n)])
    c=rollout_cost(wm,PHI(s0),PHI(sg),A); best=A[torch.arange(n),c.argmin(1)]
    sf=true_final(s0,best,reg); d=(sf-sg).norm(dim=1)
    # oracle: best candidate under true dynamics
    allf=torch.stack([true_final(s0,A[:,k],reg) for k in range(NC)],1)
    dor=(allf-sg[:,None]).norm(dim=2).min(1).values
    return d.mean().item(), (d<0.15).float().mean().item(), dor.mean().item()
def train(wm,batches,steps,extra=None,lr=1e-3,g=None,bs=256):
    opt=torch.optim.Adam(wm.parameters(),lr=lr)
    for it in range(steps):
        loss=0
        for (Z,A_,Z2) in batches:
            i=torch.randint(0,len(Z),(bs,),generator=g); loss=loss+((wm(Z[i],A_[i])-Z2[i])**2).sum(-1).mean()
        if extra is not None: loss=loss+extra(wm,it)
        opt.zero_grad(); loss.backward(); opt.step()
    return wm
