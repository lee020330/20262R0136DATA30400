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
ap.add_argument('--eval-queries',type=int,default=1000)
a=ap.parse_args()
root=Path(__file__).resolve().parent; O=root/'outputs'; D=O/'supervised_retriever_rebuilt'
S=O/('multivector_bert_v101_smoke' if a.smoke else 'multivector_bert_v101')/datetime.now().strftime('%Y%m%d%H%M%S%f'); S.mkdir(parents=True,exist_ok=False)
print('Output:',S,flush=True)
assert torch.cuda.is_available()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
rows=read(root/'data/train_gold.json'); pids=read(O/'product_ids.json'); split=read(O/'data_split.json')
mp={str(p):i for i,p in enumerate(pids)}; gold=np.array([mp[str(r['item_id'])] for r in rows]); tr=np.array(split['train_indices']); va=np.array(split['val_indices'])
assert not np.intersect1d(gold[tr],gold[va]).size
with np.load(O/'multi_review_evidence_v6/validation_results.npz') as z:
    assert np.array_equal(gold[va],z['gold']); tune=z['tune_indices']; hold=z['holdout_indices']
assert not np.intersect1d(tune,hold).size
vt=va[tune[:8 if a.smoke else a.eval_queries]]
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
run=O/'retriever_balanced_v66'/'20261127231121179859'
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


from itertools import product

run71 = O/'retriever_dual_v71'/a.run_name

assert run71.is_dir()
assert read(run71/'best.json')['model']=='V71'

P = F.normalize(
    torch.from_numpy(
        np.load(run71/'product_embeddings.npy')
    ).float().cuda(),
    dim=-1
)

assert len(P)==len(pids)==50000

qmodel = AutoModel.from_pretrained(
    run71/'query_encoder',
    local_files_only=True
).cuda()

qmodel.eval()

assert not np.intersect1d(vt,va[hold]).size

with np.load(run71/'tune_predictions.npz') as z:
    lookup = {
        int(v):j
        for j,v in enumerate(z['indices'])
    }

    order = [lookup[int(v)] for v in vt]

    assert np.array_equal(
        z['gold'][order],
        gold[vt]
    )

    reference = z['after'][order].copy()

base, _ = search(qmodel,vt,16)

agreement = float(
    (base[:,:10]==reference[:,:10]).mean()
)

print("V71 TOP10 AGREEMENT",agreement)

assert agreement>=.995

def met(pred):
    hit = pred==gold[vt,None]

    return {
        f'R{k}':float(
            hit[:,:k].any(1).mean()
        )
        for k in (1,5,10,20,50,100,300)
        if k<=pred.shape[1]
    }

baseline = met(base)

base_hit = (
    base[:,:10]==gold[vt,None]
).any(1)

print("V71 BASELINE",baseline)
print("QUERIES",len(vt))
print("PRODUCTS",len(P))
print("TUNE ONLY")
print("NO TRAINING")

@torch.inference_mode()
def review_vectors(i):

    rr = [
        r for r in reviews(rows[int(i)])
        if r.strip()
    ][:5] or ['']

    batch = tok(
        rr,
        padding=True,
        truncation=True,
        max_length=320,
        return_tensors='pt'
    )

    batch = {
        k:v.cuda()
        for k,v in batch.items()
    }

    with torch.autocast(
        'cuda',
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):
        h = qmodel(**batch).last_hidden_state

    m = batch['attention_mask'].unsqueeze(-1)

    emb = (
        (h.float()*m).sum(1)
        /m.sum(1).clamp_min(1)
    )

    return F.normalize(emb,dim=-1)

def normalize(x):
    return (
        (x-x.mean())
        /x.std(unbiased=False).clamp_min(1e-6)
    )

configs = [
    ("baseline",0.0,False)
]

for mode in (
    "mean",
    "max",
    "top2",
    "meanmax"
):
    for weight in (
        .1,.25,.5,.75,1.
    ):
        for norm in (False,True):
            configs.append(
                (mode,weight,norm)
            )

preds = np.full(
    (len(configs),len(vt),300),
    -1,
    dtype=np.int32
)

started = time.time()

with torch.inference_mode():

    for start in tqdm(
        range(0,len(vt),a.batch),
        desc="V101 full catalog retrieval"
    ):

        subset = vt[start:start+a.batch]

        joint = enc(qmodel,subset)@P.T

        for local,i in enumerate(subset):

            j = start+local

            b = joint[local]

            rv = review_vectors(int(i))

            sim = rv@P.T

            mean = sim.mean(0)
            maximum = sim.max(0).values

            top2 = sim.topk(
                min(2,len(rv)),
                dim=0
            ).values.mean(0)

            signals = {
                "mean":mean,
                "max":maximum,
                "top2":top2,
                "meanmax":.5*mean+.5*maximum
            }

            bn = normalize(b)

            normalized = {
                k:normalize(v)
                for k,v in signals.items()
            }

            for k,(mode,w,norm) in enumerate(
                configs
            ):

                if mode=="baseline":
                    score = b

                elif norm:
                    score = (
                        (1-w)*bn
                        +w*normalized[mode]
                    )

                else:
                    score = (
                        (1-w)*b
                        +w*signals[mode]
                    )

                preds[k,j] = (
                    score.topk(300)
                    .indices.cpu().numpy()
                )

records = []
best = None

for k,(mode,w,norm) in enumerate(configs):

    pred = preds[k]

    h = (
        pred[:,:10]==gold[vt,None]
    ).any(1)

    result = {
        "mode":mode,
        "weight":w,
        "normalize":norm,
        **met(pred),
        "gain":int((h&~base_hit).sum()),
        "loss":int((~h&base_hit).sum())
    }

    records.append(result)

    key = (
        result['R10'],
        result['R100'],
        result['R300']
    )

    if best is None or key>best[0]:

        best = (
            key,
            result.copy(),
            pred.copy()
        )

        print("NEW BEST",result,flush=True)

print("\n===== V101 TOP 15 =====")

for r in sorted(
    records,
    key=lambda x:(
        -x["R10"],
        -x["R100"],
        -x["R300"]
    )
)[:15]:
    print(r)

_,info,pred = best

np.savez_compressed(
    S/"best_tune.npz",
    indices=vt,
    gold=gold[vt],
    before=base,
    after=pred
)

np.savez_compressed(
    S/"all_predictions.npz",
    indices=vt,
    gold=gold[vt],
    predictions=preds
)

(S/"configs.json").write_text(
    json.dumps(configs,indent=2),
    encoding="utf-8"
)

(S/"best.json").write_text(
    json.dumps(info,indent=2),
    encoding="utf-8"
)

(S/"trials.json").write_text(
    json.dumps(records,indent=2),
    encoding="utf-8"
)

print("V71 BASELINE",baseline)
print("TOTAL TRIALS",len(records))
print("V101 BEST",info)
print("ELAPSED",time.time()-started)
print("OUTPUT",S)
print("V101 FINISHED - TUNE ONLY")
