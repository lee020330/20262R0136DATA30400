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
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ap=argparse.ArgumentParser()
ap.add_argument('--smoke',action='store_true')
ap.add_argument('--groups',type=int,default=3000)
ap.add_argument('--batch',type=int,default=8)
ap.add_argument('--run-name',required=True)
a=ap.parse_args()
root=Path(__file__).resolve().parent; O=root/'outputs'; D=O/'supervised_retriever_rebuilt'
S=O/('retriever_dual_v71_smoke' if a.smoke else 'retriever_dual_v71')/datetime.now().strftime('%Y%m%d%H%M%S%f'); S.mkdir(parents=True,exist_ok=False)
print('Output:',S,flush=True)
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
tok=AutoTokenizer.from_pretrained(D,local_files_only=True)
def fresh():
    torch.manual_seed(42); return AutoModel.from_pretrained(D,local_files_only=True).cuda()
def reviews(r):
    return [' '.join(str(x[k]) for k in ('title','summary','text','reviewText','review_text','body') if x.get(k)) for x in r['reviews']]

def prepare(r,mode,n):
    rr=reviews(r); joined=' '.join(rr)
    if mode!='balanced':
        return tok(joined[:3500] if mode=='baseline' else joined,truncation=True,max_length=n)
    parts=[tok.encode(t,add_special_tokens=False,truncation=True,max_length=n) for t in rr]
    budget=n-tok.num_special_tokens_to_add(pair=False)
    if not parts: return tok('',max_length=n,truncation=True)
    # Round-robin allocation redistributes unused budget from short reviews.
    sizes=[0]*len(parts)
    while budget:
        active=False
        for j,p in enumerate(parts):
            if sizes[j]<len(p) and budget:
                sizes[j]+=1; budget-=1; active=True
        if not active: break
    ids=[t for p,k in zip(parts,sizes) for t in p[:k]]
    return tok.prepare_for_model(ids,add_special_tokens=True,return_attention_mask=True,return_token_type_ids=True)

def enc(model,ix,review=None):
    t=tok.pad([prepare(rows[int(i)],'balanced',512) for i in ix],padding=True,return_tensors='pt')
    assert t['input_ids'].shape[1]<=512<=model.config.max_position_embeddings
    t={k:v.cuda() for k,v in t.items()}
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

from tqdm.auto import tqdm
run=O/'retriever_balanced_v66'/a.run_name
assert read(run/'best.json')['model']=='V66'
V56=run/'best_query_encoder'
assert V56.is_dir()
def loadq():
    torch.manual_seed(42)
    return AutoModel.from_pretrained(V56,local_files_only=True).cuda()
def textify(v):
    if v is None: return ''
    if isinstance(v,list): return ' '.join(map(textify,v))
    if isinstance(v,dict): return ' '.join(map(textify,v.values()))
    return str(v)
cat={str(x['item_id']):x for x in read(root/'data/catalog.json')}
assert set(cat)==set(map(str,pids))
pt=[]
for pid in pids:
    x=cat[str(pid)]
    pt.append(textify(x.get('title',''))+'. '+textify(x.get('store',''))+'. '+textify(x.get('features',''))+'. '+textify(x.get('description','')))
def encp(model,ix):
    t=tok([pt[int(i)] for i in ix],padding=True,truncation=True,max_length=320,return_tensors='pt')
    t={k:v.cuda() for k,v in t.items()}
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()): h=model(**t).last_hidden_state
    m=t['attention_mask'].unsqueeze(-1)
    return F.normalize((h.float()*m).sum(1)/m.sum(1).clamp_min(1),dim=-1)
@torch.no_grad()
def evalpair(qmodel,pmodel):
    qmodel.eval(); pmodel.eval(); parts=[]
    for j in tqdm(range(0,len(pt),64),desc='Rebuild product index'):
        parts.append(encp(pmodel,range(j,min(j+64,len(pt)))))
    pp=torch.cat(parts); out=[]
    for j in range(0,len(vt),16): out.append((enc(qmodel,vt[j:j+16])@pp.T).topk(300,dim=1).indices.cpu().numpy())
    return np.concatenate(out),pp
qmodel=loadq(); base,_=search(qmodel,vt,16); bm=metrics(base,vt); print('V66 BASE',bm,flush=True)
if not a.smoke: assert abs(bm['R10']-.611)<=.002, 'V66 baseline mismatch'
assert read(O/'retriever_fields_v53/results.json')['selected']=='long'
rng=np.random.default_rng(42); chosen=rng.choice(tr,min(32 if a.smoke else a.groups,len(tr)),replace=False)
mined,anchors=search(qmodel,chosen,16,True); neg=[]
for row,g in zip(mined,gold[chosen]):
    row=row[row!=g]; neg.append(np.r_[row[:2],rng.choice(row[2:30],2,replace=False)])
neg=np.asarray(neg); del qmodel; torch.cuda.empty_cache()
best=(bm['R10'],bm['R100'],bm['R300']); report={'model':'V66','metrics':bm}
for qlr,plr in ([(2e-6,5e-7)] if a.smoke else [(1e-6,5e-7),(2e-6,1e-6)]):
    qmodel=loadq(); pmodel=fresh(); opt=torch.optim.AdamW([{'params':qmodel.parameters(),'lr':qlr},{'params':pmodel.parameters(),'lr':plr}],weight_decay=.01)
    qmodel.gradient_checkpointing_enable(); pmodel.gradient_checkpointing_enable(); qmodel.train(); pmodel.train(); losses=[]
    for j in tqdm(range(0,len(chosen),a.batch),desc='Dual encoder training'):
        ix=chosen[j:j+a.batch]; n=len(ix); g=gold[ix]; hn=neg[j:j+n]; allids=np.r_[g,hn.ravel()]; unique,inv=np.unique(allids,return_inverse=True)
        q=enc(qmodel,ix); v=encp(pmodel,unique); vv=v[torch.as_tensor(inv,device='cuda')]; pos=vv[:n]; hard=vv[n:].reshape(n,4,-1)
        logits=torch.cat([q@pos.T,torch.einsum('bd,bkd->bk',q,hard)],1)/.05
        loss=F.cross_entropy(logits,torch.arange(n,device='cuda'))+2*(1-(q*torch.as_tensor(anchors[j:j+n],device='cuda')).sum(-1)).mean()+2*(1-(v*P[torch.as_tensor(unique,device='cuda')]).sum(-1)).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(list(qmodel.parameters())+list(pmodel.parameters()),1.); opt.step(); losses.append(float(loss.detach()))
    print('TRAIN LOSS',np.mean(losses),flush=True)
    if not a.smoke:
        pred,pp=evalpair(qmodel,pmodel); m=metrics(pred,vt); print('V71 TRIAL',qlr,plr,m,flush=True)
        key=(m['R10'],m['R100'],m['R300'])
        if key>best and m['R100']>=bm['R100']-.005 and m['R300']>=bm['R300']-.005 and m['R10']>=bm['R10']+.005:
            best=key; report={'model':'V71','query_lr':qlr,'product_lr':plr,'metrics':m}; qmodel.save_pretrained(S/'query_encoder'); pmodel.save_pretrained(S/'product_encoder'); tok.save_pretrained(S/'query_encoder'); tok.save_pretrained(S/'product_encoder'); np.save(S/'product_embeddings.npy',pp.cpu().numpy()); np.savez_compressed(S/'tune_predictions.npz',before=base,after=pred,indices=vt,gold=gold[vt]); print('NEW BEST',flush=True)
        del pp
    del qmodel,pmodel,opt; gc.collect(); torch.cuda.empty_cache()
(S/'best.json').write_text(json.dumps(report,indent=2)); print('V71 BEST',report,flush=True); print('FINISHED',flush=True)
