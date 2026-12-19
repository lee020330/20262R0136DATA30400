# --- reproducibility: fixed random seeds (header added for the submission; rest of the file unchanged) ---
import random as _seed_random
import numpy as _seed_numpy
_seed_random.seed(42)
_seed_numpy.random.seed(42)
try:
    import torch as _seed_torch
    _seed_torch.manual_seed(42)
    _seed_torch.cuda.manual_seed_all(42)
except ImportError:
    pass
# -----------------------------------------------------------------------------
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=4); p.add_argument('--batch',type=int,default=64); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
out=Path(__file__).resolve().parent/'outputs'; src=out/'multi_review_attention_v16'; save=out/('attention_v16_smoke' if a.smoke else 'attention_ranker_v16'); save.mkdir(exist_ok=True)
assert torch.cuda.is_available(); device='cuda'; torch.manual_seed(42); rng=np.random.default_rng(42)
def load(name): return np.load(src/name,allow_pickle=False)
P=F.normalize(torch.as_tensor(np.load(out/'supervised_retriever_rebuilt/product_embeddings.npy'),device=device,dtype=torch.float32),dim=-1)
assert P.shape==(50000,384)
def data(s):
 r=F.normalize(torch.as_tensor(load(s+'_review_embeddings.npy'),device=device,dtype=torch.float32),dim=-1)
 m=torch.as_tensor(load(s+'_review_mask.npy'),device=device,dtype=torch.bool)
 g=load(s+'_gold.npy'); assert m.any(1).all(); assert len(g)==len(r); return r,m,g
R,M,G=data('train'); V,VM,VG=data('val'); assert not np.intersect1d(G,VG).size
with np.load(out/'hybrid_retrieval_v15/pool_top100.npz') as d:
 ids=d['ids']; mask=d['mask']; tune=d['tune_indices']; hold=d['holdout_indices']; assert np.array_equal(VG,d['gold'])
with np.load(out/'multi_review_evidence_v6/validation_results.npz') as d:
 base=d['predictions']; assert np.array_equal(VG,d['gold'])
assert np.all((ids[mask]>=0)&(ids[mask]<len(P)))
assert all(set(b).issubset(set(c[m])) for b,c,m in zip(base,ids,mask))
# Mine using both average and strongest review similarity, exclude labelled positive.
N=64 if a.smoke else len(G); R=R[:N]; M=M[:N]; G=G[:N]
neg=[]
for start in range(0,N,64):
 r=R[start:start+64]; m=M[start:start+64]; g=torch.as_tensor(G[start:start+64],device=device)
 sim=r@P.T; mean=(sim*m[:,:,None]).sum(1)/m.sum(1,keepdim=True); mx=sim.masked_fill(~m[:,:,None],-1e4).amax(1)
 score=.65*mean+.35*mx; score.scatter_(1,g[:,None],-1e4); neg.append(score.topk(100,dim=1).indices.cpu().numpy())
 if start%2048==0: print('Mining',start,N,flush=True)
neg=np.concatenate(neg); np.save(save/'hard_negatives.npy',neg)
class Ranker(nn.Module):
 def __init__(self):
  super().__init__(); self.q=nn.Linear(384,64); self.p=nn.Linear(384,64); self.att=nn.Sequential(nn.Linear(130,48),nn.GELU(),nn.Linear(48,1)); self.head=nn.Sequential(nn.Linear(5,32),nn.GELU(),nn.Linear(32,1))
 def forward(self,r,m,p):
  s=torch.einsum('brd,bcd->bcr',r,p); q=self.q(r)[:,None].expand(-1,p.size(1),-1,-1); k=self.p(p)[:,:,None].expand(-1,-1,r.size(1),-1)
  logits=self.att(torch.cat([q,k,s[...,None],(s*s)[...,None]],-1)).squeeze(-1); valid=m[:,None,:]; w=logits.masked_fill(~valid,-1e4).softmax(-1)
  mean=(s*valid).sum(-1)/valid.sum(-1); mx=s.masked_fill(~valid,-1e4).amax(-1); mn=s.masked_fill(~valid,1e4).amin(-1); weighted=(w*s).sum(-1); std=(((s-mean[...,None])**2*valid).sum(-1)/valid.sum(-1)+1e-8).sqrt()
  return 10*weighted+self.head(torch.stack([mean,mx,mn,weighted,std],-1)).squeeze(-1)
model=Ranker().to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
def recall(pred,ix): return float((pred[ix]==VG[ix,None]).any(1).mean())
def report(name,pred):
 h=(pred==VG[:,None]).any(1); b=(base==VG[:,None]).any(1); print(f'{name}: full={h.mean():.4f} tune={h[tune].mean():.4f} holdout={h[hold].mean():.4f} gain={(h&~b).sum()} loss={(~h&b).sum()}',flush=True)
@torch.no_grad()
def evaluate():
 model.eval(); chunks=[]
 for start in range(0,len(V),a.batch):
  ii=ids[start:start+a.batch]; mm=mask[start:start+a.batch]; s=model(V[start:start+a.batch],VM[start:start+a.batch],P[torch.as_tensor(np.maximum(ii,0),device=device)]).cpu().numpy(); chunks.append(np.where(mm,s,-np.inf))
 return np.concatenate(chunks)
def predict(s): return np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable')[:,:10],axis=1)
# Preserve baseline as an explicit option. Use rank percentiles rather than raw logit scales.
base_s=np.zeros(ids.shape,np.float32)
for i,b in enumerate(base):
 for j,pid in enumerate(b): base_s[i,ids[i]==pid]=1-j/10
best=recall(base,tune); best_pred=base.copy(); best_cfg={'alpha':0}; report('V6',base)
for ep in range(1,(1 if a.smoke else a.epochs)+1):
 model.train(); losses=[]
 for start in range(0,N,a.batch):
  if start==0: order=rng.permutation(N)
  ix=order[start:start+a.batch]; chosen=np.stack([np.r_[row[:8],rng.choice(row[8:],24,replace=False)] for row in neg[ix]])
  candidates=np.column_stack([G[ix],chosen]); x=torch.as_tensor(ix,device=device); c=torch.as_tensor(candidates,device=device)
  opt.zero_grad(set_to_none=True); logits=model(R[x],M[x],P[c]); loss=F.cross_entropy(logits,torch.zeros(len(ix),device=device,dtype=torch.long)); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(loss.item())
 print('Epoch',ep,'loss',np.mean(losses),flush=True)
 if a.smoke: print('SMOKE FINISHED'); break
 s=evaluate(); np.save(save/f'scores_epoch{ep}.npy',s); torch.save(model.state_dict(),save/f'model_epoch{ep}.pt'); report('Attention standalone',predict(s))
 rank=np.argsort(np.argsort(-s,axis=1,kind='stable'),axis=1); norm=np.where(mask,1-rank/np.maximum(mask.sum(1,keepdims=True),1),-np.inf)
 for alpha in [.1,.2,.3,.4,.5,.65,.8,1.]:
  pred=predict(np.where(mask,(1-alpha)*base_s+alpha*norm,-np.inf)); score=recall(pred,tune)
  if score>best: best=score; best_pred=pred.copy(); best_cfg={'epoch':ep,'alpha':alpha}
if not a.smoke:
 print('BEST CONFIG',best_cfg); report('V16 FINAL',best_pred); np.savez_compressed(save/'validation_results.npz',gold=VG,predictions=best_pred,baseline_predictions=base,tune_indices=tune,holdout_indices=hold); print('FINISHED',save)
