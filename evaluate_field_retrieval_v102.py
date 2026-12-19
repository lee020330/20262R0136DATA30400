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
S=O/('field_retrieval_v102_smoke' if a.smoke else 'field_retrieval_v102')/datetime.now().strftime('%Y%m%d%H%M%S%f'); S.mkdir(parents=True,exist_ok=False)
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




run71 = O/'retriever_dual_v71'/a.run_name

assert read(run71/'best.json')['model']=='V71'

P = F.normalize(
    torch.from_numpy(
        np.load(run71/'product_embeddings.npy')
    ).float().cuda(),
    dim=-1
)

qmodel = AutoModel.from_pretrained(
    run71/'query_encoder',
    local_files_only=True
).cuda().eval()

pmodel = AutoModel.from_pretrained(
    run71/'product_encoder',
    local_files_only=True
).cuda().eval()

tok = AutoTokenizer.from_pretrained(
    run71/'query_encoder',
    local_files_only=True
)

assert not np.intersect1d(vt,va[hold]).size
assert len(P)==len(pids)==50000

def met(pred):
    hit = pred==gold[vt,None]

    return {
        f'R{k}':float(
            hit[:,:k].any(1).mean()
        )
        for k in (1,5,10,20,50,100,300)
    }

base,_ = search(qmodel,vt,16)

with np.load(run71/'tune_predictions.npz') as z:
    lookup = {
        int(v):j
        for j,v in enumerate(z['indices'])
    }

    order = [lookup[int(v)] for v in vt]

    assert np.array_equal(
        z['gold'][order],gold[vt]
    )

    reference = z['after'][order]

agreement = float(
    (base[:,:10]==reference[:,:10]).mean()
)

print("V71 TOP10 AGREEMENT",agreement)
assert agreement>=.995

baseline = met(base)

base_hit = (
    base[:,:10]==gold[vt,None]
).any(1)

print("V71 BASE",baseline)
print("QUERIES",len(vt))
print("PRODUCTS",len(P))
print("NO TRAINING")
print("TUNE ONLY")

cache = O/'field_retrieval_v102_cache'/a.run_name
cache.mkdir(parents=True,exist_ok=True)

fields = {
    'title':96,
    'features':256,
    'description':320,
    'store':48
}

@torch.inference_mode()
def encode_products(texts,length):

    t = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=length,
        return_tensors='pt'
    )

    t = {
        k:v.cuda()
        for k,v in t.items()
    }

    with torch.autocast(
        'cuda',
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):
        h = pmodel(**t).last_hidden_state

    m = t['attention_mask'].unsqueeze(-1)

    x = (
        (h.float()*m).sum(1)
        /m.sum(1).clamp_min(1)
    )

    return F.normalize(x,dim=-1)

field_embeddings = {}
availability = {}

for field,length in fields.items():

    texts = [
        textify(cat[str(pid)].get(field,''))
        for pid in pids
    ]

    valid = np.array([
        bool(t.strip())
        for t in texts
    ])

    availability[field] = torch.from_numpy(
        valid
    ).cuda()

    path = cache/f'{field}_{length}.npy'

    if path.exists():

        emb = np.load(path)

        assert emb.shape==(
            len(P),P.shape[1]
        )

        assert np.isfinite(emb).all()

        print("CACHE FOUND",field)

    else:

        chunks = []

        for j in tqdm(
            range(0,len(texts),64),
            desc=f'Encoding {field}'
        ):

            x = encode_products(
                texts[j:j+64],length
            )

            chunks.append(
                x.cpu().numpy().astype(
                    np.float16
                )
            )

        emb = np.concatenate(chunks)

        np.save(path,emb)

        print("CACHE SAVED",field)

    field_embeddings[field] = F.normalize(
        torch.from_numpy(emb).float().cuda(),
        dim=-1
    )

    del emb

    print(
        "FIELD AVAILABLE",
        field,
        int(valid.sum()),
        "/",
        len(valid)
    )

del pmodel
gc.collect()
torch.cuda.empty_cache()

def norm(x):
    return (
        (x-x.mean())
        /x.std(unbiased=False).clamp_min(1e-6)
    )

configs = [('baseline',0.,False)]

for signal in (
    'title',
    'features',
    'description',
    'store',
    'equal',
    'title_strong',
    'title_features',
    'no_description',
    'field_max'
):
    for w in (.1,.25,.5,.75,1.):
        for normalize in (False,True):
            configs.append(
                (signal,w,normalize)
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
        desc="V102 field retrieval"
    ):

        subset = vt[start:start+a.batch]

        q = enc(qmodel,subset)

        joint = q@P.T

        sims = {
            f:q@v.T
            for f,v in field_embeddings.items()
        }

        for local,i in enumerate(subset):

            j = start+local
            b = joint[local]

            raw = {
                f:sims[f][local]
                for f in fields
            }

            # Missing fields fall back to
            # the original joint score.

            sig = {
                f:torch.where(
                    availability[f],
                    raw[f],
                    b
                )
                for f in fields
            }

            def group(weights):

                total = torch.zeros_like(b)
                count = torch.zeros_like(b)

                for f,w in weights.items():

                    avail = availability[f].float()

                    total += w*raw[f]*avail
                    count += w*avail

                return torch.where(
                    count>0,
                    total/count.clamp_min(1e-6),
                    b
                )

            sig['equal'] = group({
                'title':1.,
                'features':1.,
                'description':1.,
                'store':1.
            })

            sig['title_strong'] = group({
                'title':.6,
                'features':.25,
                'description':.1,
                'store':.05
            })

            sig['title_features'] = group({
                'title':.5,
                'features':.5
            })

            sig['no_description'] = group({
                'title':.6,
                'features':.3,
                'store':.1
            })

            mx = torch.stack([
                torch.where(
                    availability[f],
                    raw[f],
                    -torch.inf
                )
                for f in fields
            ]).max(0).values

            sig['field_max'] = torch.where(
                torch.isfinite(mx),mx,b
            )

            bn = norm(b)

            zn = {
                f:norm(v)
                for f,v in sig.items()
            }

            for k,(mode,w,n) in enumerate(
                configs
            ):

                if mode=='baseline':
                    score = b

                elif n:
                    score = (1-w)*bn+w*zn[mode]

                else:
                    score = (1-w)*b+w*sig[mode]

                preds[k,j] = (
                    score.topk(300)
                    .indices.cpu().numpy()
                )

records = []
best = None

for k,(mode,w,n) in enumerate(configs):

    pred = preds[k]

    hit = (
        pred[:,:10]==gold[vt,None]
    ).any(1)

    result = {
        'mode':mode,
        'weight':w,
        'normalize':n,
        **met(pred),
        'gain':int((hit&~base_hit).sum()),
        'loss':int((~hit&base_hit).sum())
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

_,info,pred = best

np.savez_compressed(
    S/'best_tune.npz',
    indices=vt,
    gold=gold[vt],
    before=base,
    after=pred
)

np.savez_compressed(
    S/'all_predictions.npz',
    indices=vt,
    gold=gold[vt],
    predictions=preds
)

(S/'configs.json').write_text(
    json.dumps(configs,indent=2),
    encoding='utf-8'
)

(S/'best.json').write_text(
    json.dumps(info,indent=2),
    encoding='utf-8'
)

(S/'trials.json').write_text(
    json.dumps(records,indent=2),
    encoding='utf-8'
)

print("\n===== V102 TOP 15 =====")

for r in sorted(
    records,
    key=lambda x:(
        -x['R10'],
        -x['R100'],
        -x['R300']
    )
)[:15]:
    print(r)

print("V71 BASELINE",baseline)
print("TOTAL TRIALS",len(records))
print("V102 BEST",info)
print("ELAPSED",time.time()-started)
print("OUTPUT",S)
print("V102 FINISHED - TUNE ONLY")
