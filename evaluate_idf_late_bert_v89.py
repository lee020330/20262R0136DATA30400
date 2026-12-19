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
ap.add_argument('--groups',type=int,default=6000)
ap.add_argument('--temperature',type=float,default=0.05)
ap.add_argument('--anchor',type=float,default=2.0)
ap.add_argument('--query-lr',type=float,default=1e-6)
ap.add_argument('--product-lr',type=float,default=5e-7)
ap.add_argument('--batch',type=int,default=8)
ap.add_argument('--run-name',required=True)
ap.add_argument('--eval-queries',type=int,default=100)
ap.add_argument('--topk',type=int,default=100)
a=ap.parse_args()
assert a.batch>0 and a.groups>0
assert a.temperature>0 and a.anchor>=0
root=Path(__file__).resolve().parent; O=root/'outputs'; D=O/'supervised_retriever_rebuilt'
S=O/('idf_late_bert_v89_smoke' if a.smoke else 'idf_late_bert_v89')/datetime.now().strftime('%Y%m%d%H%M%S%f'); S.mkdir(parents=True,exist_ok=False)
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
run71=O/'retriever_dual_v71'/a.run_name
assert read(run71/'best.json')['model']=='V71'
P=F.normalize(
    torch.from_numpy(
        np.load(run71/'product_embeddings.npy')
    ).float().cuda(),
    dim=-1
)
assert len(P)==len(pids)
assert torch.isfinite(P).all()
tok=AutoTokenizer.from_pretrained(
    run71/'query_encoder',
    local_files_only=True
)
def fresh():
    torch.manual_seed(42)
    return AutoModel.from_pretrained(
        run71/'product_encoder',
        local_files_only=True
    ).cuda()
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

def loadq():
    torch.manual_seed(42)
    return AutoModel.from_pretrained(
        run71/'query_encoder',
        local_files_only=True
    ).cuda()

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


assert 10 <= a.topk <= 300
assert a.eval_queries > 0

qmodel = loadq()
pmodel = fresh()

qmodel.eval()
pmodel.eval()

limit = min(
    8 if a.smoke else a.eval_queries,
    len(tune)
)

vt = va[tune[:limit]]

with np.load(run71/'tune_predictions.npz') as z:
    lookup = {
        int(v): j
        for j,v in enumerate(z['indices'])
    }

    order = [lookup[int(v)] for v in vt]

    assert np.array_equal(
        z['gold'][order],gold[vt]
    )

    base = z['after'][order].copy()

ids = base[:,:a.topk].copy()

assert ((ids>=0)&(ids<len(pids))).all()

print('V71 BASE',metrics(base,vt),flush=True)
print('QUERIES',len(vt),flush=True)
print('CANDIDATES',a.topk,flush=True)

print('BUILDING TOKEN IDF',flush=True)

df = np.zeros(len(tok),dtype=np.int64)

for start in tqdm(
    range(0,len(pt),256),
    desc='Catalog token DF'
):
    batch = tok(
        pt[start:start+256],
        add_special_tokens=False,
        truncation=True,
        max_length=318,
        padding=False
    )['input_ids']

    for row in batch:
        unique = np.unique(
            np.asarray(row,dtype=np.int64)
        )
        df[unique] += 1

idf_np = (
    np.log(
        (len(pt)+1)/(df+1)
    )+1
).astype(np.float32)

idf = torch.from_numpy(
    idf_np
).cuda()

print(
    'IDF RANGE',
    float(idf_np.min()),
    float(idf_np.max()),
    flush=True
)

special_ids = [
    x for x in (
        tok.cls_token_id,
        tok.sep_token_id,
        tok.pad_token_id
    ) if x is not None
]

def token_mask(t):
    valid = t['attention_mask'].bool()

    for sid in special_ids:
        valid = valid & (t['input_ids'] != sid)

    empty = ~valid.any(dim=1)

    if empty.any():
        valid[empty,0] = True

    return valid

@torch.inference_mode()
def token_query(i):
    t = tok.pad(
        [prepare(rows[int(i)],'balanced',512)],
        padding=True,
        return_tensors='pt'
    )

    t = {k:v.cuda() for k,v in t.items()}

    with torch.autocast(
        'cuda',
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):
        h = qmodel(**t).last_hidden_state

    valid = token_mask(t)[0]

    return F.normalize(
        h[0,valid].float(),
        dim=-1
    )

@torch.inference_mode()
def token_product(ix):
    t = tok(
        [pt[int(i)] for i in ix],
        padding=True,
        truncation=True,
        max_length=320,
        return_tensors='pt'
    )

    t = {k:v.cuda() for k,v in t.items()}

    with torch.autocast(
        'cuda',
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):
        h = pmodel(**t).last_hidden_state

    return (
        F.normalize(h.float(),dim=-1),
        token_mask(t),
        t['input_ids']
    )

@torch.inference_mode()
def late_score(q, candidates):
    results = []
    peaks = []
    reverse = []
    weighted05 = []
    weighted10 = []
    weighted20 = []
    weightedclip = []

    for start in range(
        0,len(candidates),a.batch
    ):
        cc = candidates[start:start+a.batch]

        p,pm,token_ids = token_product(cc)

        sim = torch.matmul(p,q.T)

        sim = sim.masked_fill(
            ~pm[:,:,None],
            float('-inf')
        )

        qmax = sim.max(dim=1).values

        meanmax = qmax.mean(dim=1)

        peak = qmax.max(dim=1).values

        pmax = sim.max(dim=2).values

        pmax = pmax.masked_fill(
            ~pm,0.0
        )

        reverse_mean = (
            pmax.sum(dim=1)
            /pm.sum(dim=1).clamp_min(1)
        )

        token_weights = idf[token_ids]

        def weighted_score(w):
            w = w.masked_fill(~pm,0.0)
            return (
                (pmax*w).sum(dim=1)
                /w.sum(dim=1).clamp_min(1e-6)
            )

        weighted05.append(
            weighted_score(
                token_weights.sqrt()
            ).cpu().numpy()
        )

        weighted10.append(
            weighted_score(
                token_weights
            ).cpu().numpy()
        )

        weighted20.append(
            weighted_score(
                token_weights.square()
            ).cpu().numpy()
        )

        weightedclip.append(
            weighted_score(
                token_weights.clamp(max=6.0)
            ).cpu().numpy()
        )

        results.append(
            meanmax.cpu().numpy()
        )

        peaks.append(
            peak.cpu().numpy()
        )

        reverse.append(
            reverse_mean.cpu().numpy()
        )

    return (
        np.concatenate(results),
        np.concatenate(peaks),
        np.concatenate(reverse),
        np.concatenate(weighted05),
        np.concatenate(weighted10),
        np.concatenate(weighted20),
        np.concatenate(weightedclip)
    )

meanmax = np.zeros(ids.shape,np.float32)
peak = np.zeros(ids.shape,np.float32)
reverse = np.zeros(ids.shape,np.float32)
idf05 = np.zeros(ids.shape,np.float32)
idf10 = np.zeros(ids.shape,np.float32)
idf20 = np.zeros(ids.shape,np.float32)
idfclip = np.zeros(ids.shape,np.float32)

started = time.time()

for j,i in enumerate(
    tqdm(vt,desc='V89 Late Interaction')
):
    q = token_query(i)

    m,p,r,w05,w10,w20,wc = late_score(q,ids[j])

    meanmax[j] = m
    peak[j] = p
    reverse[j] = r
    idf05[j] = w05
    idf10[j] = w10
    idf20[j] = w20
    idfclip[j] = wc

assert np.isfinite(meanmax).all()
assert np.isfinite(peak).all()
assert np.isfinite(reverse).all()

for x in (idf05,idf10,idf20,idfclip):
    assert np.isfinite(x).all()

np.save(S/'token_idf.npy',idf_np)

np.savez_compressed(
    S/'late_scores.npz',
    indices=vt,
    gold=gold[vt],
    ids=ids,
    meanmax=meanmax,
    peak=peak,
    reverse=reverse,
    idf05=idf05,
    idf10=idf10,
    idf20=idf20,
    idfclip=idfclip
)

def ranking(score):
    order = np.argsort(
        -score,axis=1,kind='stable'
    )

    return np.take_along_axis(
        ids,order,axis=1
    )

def ranks(score):
    return np.argsort(
        np.argsort(
            -score,axis=1,kind='stable'
        ),
        axis=1
    )+1

def zscore(x):
    return (
        x-x.mean(axis=1,keepdims=True)
    )/np.maximum(
        x.std(axis=1,keepdims=True),
        1e-6
    )

def getmetrics(pred):
    return {
        f'R{k}':float(
            (pred[:,:k]==gold[vt,None])
            .any(1).mean()
        )
        for k in (1,5,10,20,50,100)
        if k<=pred.shape[1]
    }

base_hit = (
    base[:,:10]==gold[vt,None]
).any(1)

base_rank = np.broadcast_to(
    np.arange(1,ids.shape[1]+1),
    ids.shape
)

records = []
best = None

def trial(score,config):
    global best

    pred = ranking(score)
    m = getmetrics(pred)

    hit = (
        pred[:,:10]==gold[vt,None]
    ).any(1)

    info = {
        **config,
        **m,
        'gain':int((hit&~base_hit).sum()),
        'loss':int((~hit&base_hit).sum())
    }

    records.append(info)

    key = (m['R10'],m['R5'],m['R1'])

    if best is None or key>best[0]:
        best = (
            key,info.copy(),
            pred.copy(),score.copy()
        )
        print('NEW BEST',info,flush=True)

trial(
    -base_rank.astype(np.float32),
    {'method':'V71'}
)

print(
    'MAXSIM ONLY',
    getmetrics(ranking(meanmax)),
    flush=True
)

print(
    'REVERSE ONLY',
    getmetrics(ranking(reverse)),
    flush=True
)

print(
    'PEAK ONLY',
    getmetrics(ranking(peak)),
    flush=True
)

reverse_rank = ranks(reverse)

fixed_v88 = (
    1/(30+base_rank)
    +0.5/(30+reverse_rank)
)

fixed_pred = ranking(fixed_v88)

print(
    'V88 FIXED REPRODUCTION',
    getmetrics(fixed_pred),
    flush=True
)

if len(vt)==1000 and a.topk==100:
    assert abs(
        getmetrics(fixed_pred)['R10']-0.626
    )<=1e-6, 'V88 reproduction mismatch'

trial(
    fixed_v88,
    {
        'method':'V88_fixed',
        'k':30,
        'weight':0.5
    }
)

signals = {
    'idf_sqrt':idf05,
    'idf_linear':idf10,
    'idf_square':idf20,
    'idf_clipped':idfclip,
    'reverse_idf25':(
        .75*reverse+.25*idf10
    ),
    'reverse_idf50':(
        .5*reverse+.5*idf10
    ),
    'reverse_idf75':(
        .25*reverse+.75*idf10
    ),
    'maxsim':meanmax,
    'reverse':reverse,
    'symmetric_25':(
        .75*meanmax+.25*reverse
    ),
    'symmetric_50':(
        .5*meanmax+.5*reverse
    ),
    'peak_10':(
        zscore(meanmax)+.1*zscore(peak)
    )
}

for name,signal in signals.items():

    trial(
        signal,
        {'method':'single','signal':name}
    )

    rr = ranks(signal)

    for k in (10,30,60):
        for w in (
            .05,.1,.25,.5,1.,2.
        ):
            score = (
                1/(k+base_rank)
                +w/(k+rr)
            )

            trial(
                score,
                {
                    'method':'rrf',
                    'signal':name,
                    'k':k,
                    'weight':w
                }
            )

v88_hit = (
    fixed_pred[:,:10]==gold[vt,None]
).any(1)

for name,signal in signals.items():

    if not name.startswith(
        ('idf_','reverse_idf')
    ):
        continue

    sr = ranks(signal)

    for weight in (.05,.1,.25,.5,1.0):

        score = (
            fixed_v88
            +weight/(30+sr)
        )

        trial(
            score,
            {
                'method':'idf_residual',
                'signal':name,
                'k':30,
                'weight':weight
            }
        )

_,info,pred,score = best

final_hit = (
    pred[:,:10]==gold[vt,None]
).any(1)

print(
    'V89 VS V88',
    'gain',int((final_hit&~v88_hit).sum()),
    'loss',int((~final_hit&v88_hit).sum()),
    flush=True
)

np.savez_compressed(
    S/'best_tune.npz',
    indices=vt,
    gold=gold[vt],
    ids=ids,
    mask=ids>=0,
    scores=score,
    predictions=pred
)

(S/'best.json').write_text(
    json.dumps(info,indent=2),
    encoding='utf-8'
)

(S/'trials.json').write_text(
    json.dumps(records,indent=2),
    encoding='utf-8'
)

print('V71 BASE',getmetrics(base))
print('V89 TOP 10')

for r in sorted(
    records,
    key=lambda x:(
        -x['R10'],
        -x['R5'],
        -x['R1']
    )
)[:10]:
    print(r)

print('V89 BEST',info)
print('TOTAL TRIALS',len(records))
print('ELAPSED',time.time()-started)
print('OUTPUT',S)
print('V89 FINISHED - TUNE ONLY')
