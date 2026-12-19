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
import argparse, csv, json, gc, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ap=argparse.ArgumentParser()
ap.add_argument('--smoke',action='store_true')
ap.add_argument('--extended',action='store_true')
a=ap.parse_args()
root=Path(__file__).resolve().parent; O=root/'outputs'; D=O/'supervised_retriever_rebuilt'; INIT=O/'retriever_sweep_v39/best_query_encoder'
S=O/('retriever_long_v56_smoke' if a.smoke else 'retriever_long_v56'); S.mkdir(parents=True,exist_ok=True)
assert torch.cuda.is_available()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
rows=read(root/'data/train_gold.json'); pids=read(O/'product_ids.json'); split=read(O/'data_split.json')
mp={str(p):i for i,p in enumerate(pids)}; gold=np.array([mp[str(r['item_id'])] for r in rows]); tr=np.array(split['train_indices']); va=np.array(split['val_indices'])
assert not np.intersect1d(gold[tr],gold[va]).size
with np.load(O/'multi_review_evidence_v6/validation_results.npz') as z:
    assert np.array_equal(gold[va],z['gold']); tune=z['tune_indices']; hold=z['holdout_indices']
assert not np.intersect1d(tune,hold).size
vt=va[tune[:16] if a.smoke else tune]
P=F.normalize(torch.from_numpy(np.load(O/'retriever_fields_v53/best_product_embeddings.npy')).float().cuda(),dim=-1); assert len(P)==len(pids)
assert read(O/'retriever_fields_v53/results.json')['selected']=='long'
tok=AutoTokenizer.from_pretrained(D,local_files_only=True)
def fresh():
    torch.manual_seed(42); return AutoModel.from_pretrained(INIT,local_files_only=True).cuda()
def text(r): return ' '.join(' '.join(str(x[k]) for k in ('title','summary','text','reviewText','review_text','body') if x.get(k)) for x in r['reviews'])[:3500]
def enc(model,ix,review=None):
    t=tok([(text(rows[int(i)]) if review is None else str(rows[int(i)]['reviews'][review].get('text',''))) for i in ix],padding=True,truncation=True,max_length=320 if review is None else 128,return_tensors='pt'); t={k:v.cuda() for k,v in t.items()}
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()): h=model(**t).last_hidden_state
    m=t['attention_mask'].unsqueeze(-1); return F.normalize((h.float()*m).sum(1)/m.sum(1).clamp_min(1),dim=-1)
@torch.no_grad()
def search(model,ix,bs=32,anchors=False):
    model.eval(); out=[]; emb=[]
    for i in range(0,len(ix),bs):
        q=enc(model,ix[i:i+bs]); out.append((q@P.T).topk(300,dim=1).indices.cpu().numpy())
        if anchors: emb.append(q.cpu().numpy())
    return np.concatenate(out), np.concatenate(emb) if anchors else None
def metrics(pred,ix):
    hits=pred==gold[ix,None]; return {f'R{k}':float(hits[:,:k].any(1).mean()) for k in (1,10,50,100,300)}
# groups, batch, lr, temperature, anchor weight
configs=[(3000,32,1e-6,.05,2.,'ce'),(6000,32,2e-6,.05,2.,'ce'),(12000,32,2e-6,.05,2.,'ce')]
if a.smoke: configs=[(64,16,2e-6,.05,2.,'ce')]
# Reuse exactly the V37 sampling algorithm for the 1000-example reference run.
# Other sizes are sampled independently as in V37, but are identical across settings of the same size.
model=fresh(); base,_=search(model,vt,16); bm=metrics(base,vt); print('V53 BASELINE',bm,flush=True)
if not a.smoke:
    assert abs(bm['R10']-.556)<=.002, 'V53 baseline mismatch; stop before training'

pools={}
for n in sorted({c[0] for c in configs}):
    rng=np.random.default_rng(42); chosen=rng.choice(tr,min(n,len(tr)),replace=False)
    mined,anchor=search(model,chosen,16,True); neg=[]
    for row,p in zip(mined,gold[chosen]):
        row=row[row!=p]; neg.append(np.r_[row[:4],rng.choice(row[4:30],4,replace=False),rng.choice(row[30:100],4,replace=False)])
    pools[n]=(chosen,np.asarray(neg),anchor); print('Mining ready',n,flush=True)
del model; torch.cuda.empty_cache()
fields=['objective','groups','batch','lr','temperature','anchor','R1','R10','R50','R100','R300','gain','loss','seconds','status']
# Preserve baseline as fallback. Require no drop in R100 or R300 for promotion.
best=(bm['R10'],bm['R100'],bm['R300']); best_info={'model':'V53','metrics':bm}; bh=(base[:,:10]==gold[vt,None]).any(1)
with (S/'results.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for n,bs,lr,temp,aw,mode in configs:
        start=time.perf_counter(); info=dict(objective=mode,groups=n,batch=bs,lr=lr,temperature=temp,anchor=aw); model=opt=None
        try:
            model=fresh(); model.gradient_checkpointing_enable(); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01); model.train(); chosen,neg,anchor=pools[n]
            for j in range(0,len(chosen),bs):
                ix=chosen[j:j+bs]; g=gold[ix]; q=enc(model,ix); pos=P[torch.as_tensor(g,device='cuda')]; hard=P[torch.as_tensor(neg[j:j+len(ix)],device='cuda')]
                logits=torch.cat([q@pos.T,torch.einsum('bd,bkd->bk',q,hard)],dim=1)/temp
                target=torch.arange(len(ix),device='cuda')
                positive=logits.gather(1,target[:,None]).squeeze(1)
                negative=logits.masked_fill(F.one_hot(target,num_classes=logits.shape[1]).bool(),-torch.inf)
                if mode=='ce': loss=F.cross_entropy(logits,target)
                elif mode=='triplet': loss=F.relu(negative.max(1).values-positive+1.).mean()
                elif mode=='margin': loss=F.softplus(negative-positive[:,None]+1.).sum(1).div(logits.shape[1]-1).mean()
                else:
                    boundary=negative.topk(10,dim=1).values[:,-1]
                    loss=.5*F.cross_entropy(logits,target)+.5*F.softplus(boundary-positive+1.).mean()
                if aw: loss=loss+aw*(1-(q*torch.as_tensor(anchor[j:j+len(ix)],device='cuda')).sum(-1)).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            pred,_=search(model,vt,16); m=metrics(pred,vt); h=(pred[:,:10]==gold[vt,None]).any(1)
            info.update(m,gain=int((h&~bh).sum()),loss=int((bh&~h).sum()),status='ok'); key=(m['R10'],m['R100'],m['R300'])
            if m['R10']>best[0] and m['R100']>=bm['R100']-.005 and m['R300']>=bm['R300']-.005:
                best=key; best_info=dict(info,model='V56'); model.save_pretrained(S/'best_query_encoder'); tok.save_pretrained(S/'best_query_encoder'); np.savez_compressed(S/'best_tune.npz',before=base,after=pred,indices=vt,gold=gold[vt]); (S/'best.json').write_text(json.dumps(best_info,indent=2)); print('NEW BEST',flush=True)
        except torch.cuda.OutOfMemoryError:
            info['status']='OOM'
        finally:
            del model,opt; gc.collect(); torch.cuda.empty_cache()
        info['seconds']=round(time.perf_counter()-start,2); w.writerow(info); f.flush(); print('TRIAL',info,flush=True)
(S/'best.json').write_text(json.dumps(best_info,indent=2)); print('V56 BEST',json.dumps(best_info),flush=True); print('Product embeddings unchanged.',flush=True)
print('FINISHED; holdout not used',flush=True)
