# Pilot 3b: locality-sensitive sparse features (RBF top-k over latent centres x [1,a]) + exact closed-form FTL
#   compare: FTL (never forgets), global decay, feature-local release (audit-triggered), oracle retrain
import copy,json,sys,torch
from env import *
from audit import step_changed,_step
from wmedit import evaluate
NC_=2048;TOPK=16;BW=None
class LocalWM(torch.nn.Module):
    def __init__(s,centres,bw):
        super().__init__(); s.C=centres; s.bw=bw; s.F=len(centres)*3
        s.G=torch.zeros(s.F,s.F); s.y=torch.zeros(s.F,D); s.W=torch.zeros(s.F,D)
    def feats(s,z,a):
        d2=torch.cdist(z,s.C)**2; v,i=(-d2).topk(TOPK,dim=-1); w=torch.softmax(v/s.bw,dim=-1)
        base=torch.zeros(z.shape[0],len(s.C)); base.scatter_(1,i,w)
        return torch.cat([base,base*a[:,:1],base*a[:,1:2]],1)
    def add(s,Z,A,Z2):
        for j in range(0,len(Z),4096):
            P=s.feats(Z[j:j+4096],A[j:j+4096]); s.G+=P.T@P; s.y+=P.T@(Z2[j:j+4096]-Z[j:j+4096])
    def solve(s,alpha=1e-3): s.W=torch.linalg.solve(s.G+alpha*torch.eye(s.F),s.y)
    def forward(s,z,a):
        return torch.cat([z[j:j+8192]+s.feats(z[j:j+8192],a[j:j+8192])@s.W for j in range(0,len(z),8192)])
@torch.no_grad()
def run(seed,ks=(8,32,128,512)):
    g=torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    dA=data(20000,'A',g); dB=data(20000,'B',g)
    cz=torch.cat([dA[0],dB[0]])[torch.randperm(40000,generator=g)[:NC_]]
    bw=(torch.cdist(cz[:500],cz).topk(TOPK+1,largest=False).values[:,1:]**2).mean().item()
    m0=LocalWM(cz,bw); m0.add(*dA); m0.add(*dB); m0.solve()
    res=dict(seed=seed,before=evaluate(m0,seed))
    hz=data(4000,'A',g); tau=torch.quantile(((m0(hz[0],hz[1])-hz[2])**2).sum(-1),0.95).item()
    s=sample_states(max(ks),'A',g); s[:,1]=s[:,1].abs(); a=torch.rand(max(ks),2,generator=g)*2-1
    Z,A_,Z2=PHI(s),a,PHI(step_changed(s,a,'A'))
    for k in ks:
        z,aa,z2=Z[:k],A_[:k],Z2[:k]; out={}
        m=copy.deepcopy(m0); m.add(z,aa,z2); m.solve(); out['ftl']=evaluate(m,seed)
        for w in (0.1,0.01):
            m=copy.deepcopy(m0); m.G*=w; m.y*=w; m.add(z,aa,z2); m.solve(); out[f'global_decay_{w}']=evaluate(m,seed)
        flag=((m0(z,aa)-z2)**2).sum(-1)>tau
        act=(m0.feats(z[flag],aa[flag])>1e-3).any(0) if flag.any() else torch.zeros(m0.F,dtype=torch.bool)
        # release all three action-blocks of a centre if any block is active
        actc=act.reshape(3,-1).any(0).repeat(3)
        m=copy.deepcopy(m0); keep=(~actc).float(); m.G*=keep[:,None]*keep[None,:]; m.y*=keep[:,None]
        m.add(z,aa,z2); m.solve(); out['release']=evaluate(m,seed)
        out['n_flag']=int(flag.sum()); out['released_centres']=int(actc[:NC_].sum())
        res[f'k{k}']=out
    # oracle: model refit on the changed world's data
    sA=sample_states(20000,'A',g); aA=torch.rand(20000,2,generator=g)*2-1
    m=LocalWM(cz,bw); m.add(PHI(sA),aA,PHI(step_changed(sA,aA,'A'))); m.add(*dB); m.solve(); res['oracle']=evaluate(m,seed)
    return res
if __name__=='__main__': print(json.dumps(run(int(sys.argv[1]))),flush=True)
