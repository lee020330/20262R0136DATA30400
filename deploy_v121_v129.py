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
"""Deploy the existing V121 models; no training and no external requests.
--check: CPU feature/ranker replay and cache accounting.
--smoke: replay plus GPU cache probes and first 16 test queries; no submission.
--run: resume all test queries after a successful smoke; write two named CSVs.
Original feature formulas are embedded from the supplied V121D1/D2 source.
Original project scripts are never imported or executed.
"""
import argparse
import csv
import hashlib
import html
import json
import os
import re
import sys
import time
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm import tqdm


def require(ok, message):
    if not ok:
        raise ValueError(message)


def norm(x):
    return (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-6)


def ranks(x):
    return np.asarray([rankdata(-r, method="average") for r in x], np.float32)


def ranking(ids, scores):
    return np.take_along_axis(ids, np.argsort(-scores, axis=1, kind="stable"), axis=1)


def legacy_features(ids, ce, retrieval, sources):
    N,K=ids.shape
    require(K == 100, "V121 requires exactly 100 candidates per query")
    def ranks(x):

        return np.asarray([
            rankdata(-r,method="average")
            for r in x
        ],np.float32)

    def norm(x):

        return (
            x-x.mean(1,keepdims=True)
        )/np.maximum(
            x.std(1,keepdims=True),1e-6
        )

    def source_ranks(rows):

        result=np.full(
            ids.shape,301,np.float32
        )

        for i in range(N):

            lookup={
                int(p):j+1
                for j,p in enumerate(rows[i])
                if p>=0
            }

            result[i]=[
                lookup.get(int(p),301)
                for p in ids[i]
            ]

        return result

    pos=np.broadcast_to(
        np.arange(1,K+1),
        ids.shape
    ).astype(np.float32)

    cr=ranks(ce)

    features=[]
    names=[]

    def add(name,x):

        x=np.broadcast_to(
            x,ids.shape
        ).astype(np.float32)

        assert np.isfinite(x).all()

        features.append(x)
        names.append(name)

    add("ce_raw",ce)
    add("ce_z",norm(ce))
    add("ce_margin_best",ce-ce.max(1,keepdims=True))
    add("ce_rank",cr/K)
    add("ce_rr",1/(1+cr))
    add("retrieval_raw",retrieval)
    add("retrieval_z",norm(retrieval))
    add("retrieval_rank",pos/K)
    add("retrieval_rr",1/(1+pos))
    add("ce_rr20",1/(20+cr))
    add("retrieval_rr20",1/(20+pos))
    add("ce_retrieval_gap",cr-pos)
    add("ce_retrieval_abs_gap",np.abs(cr-pos))
    add("ce_std",ce.std(1,keepdims=True))
    add("retrieval_std",retrieval.std(1,keepdims=True))

    legacy=np.stack(features,axis=-1)

    sr=[]

    for name,rows in sources.items():

        r=source_ranks(rows)

        sr.append(r)

        add(name+"_rank",r/301)

        add(
            name+"_rr",
            np.where(
                r<=300,
                1/(20+r),
                0
            )
        )

        add(name+"_present",r<=300)

        for k in (5,10,20,30,50,100):

            add(
                name+f"_top{k}",
                r<=k
            )

    R=np.stack(sr,axis=-1)

    for k in (5,10,20,30,50,100):

        add(
            f"agreement_top{k}",
            (R<=k).sum(-1)
        )

    add("source_best_rank",R.min(-1)/301)
    add("source_worst_rank",R.max(-1)/301)
    add("source_mean_rank",R.mean(-1)/301)
    add("source_rank_std",R.std(-1)/301)

    add(
        "source_rr_sum",
        np.where(
            R<=300,
            1/(20+R),
            0
        ).sum(-1)
    )

    add(
        "source_ce_rank_gap",
        R.min(-1)-cr
    )

    boundary_ce=np.sort(
        ce,axis=1
    )[:,-10,None]

    add(
        "ce_boundary_margin",
        ce-boundary_ce
    )

    add(
        "retrieval_boundary_margin",
        retrieval-retrieval[:,9,None]
    )

    add(
        "ce_boundary_rank_gap",
        cr-10
    )

    add(
        "retrieval_boundary_rank_gap",
        pos-10
    )

    F=np.stack(
        features,axis=-1
    ).astype(np.float32)


    return F, names


def evidence_engine(pids, cat):
    def clean(x):

        if isinstance(x,list):
            return " ".join(map(clean,x))

        if isinstance(x,dict):
            return " ".join(map(clean,x.values()))

        return re.sub(
            r"\s+"," ",
            re.sub(
                r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
                " ",
                html.unescape(str(x or ""))
            )
        ).strip().lower()

    STOP=set(ENGLISH_STOP_WORDS)|set("""
    product item great good nice amazing love
    perfect excellent bought purchase purchased
    recommend amazon shipping delivery review
    reviews stars quality works working use using
    """.split())

    WORD=re.compile(r"[a-z0-9]+")
    NUM=re.compile(r"\b\d+(?:\.\d+)?\b")

    MODEL=re.compile(
        r"\b(?=[a-z0-9-]{3,}\b)"
        r"(?=[a-z0-9-]*[a-z])"
        r"(?=[a-z0-9-]*\d)"
        r"[a-z0-9]+(?:-[a-z0-9]+)*\b"
    )

    def words(t):
        return [
            w for w in WORD.findall(t)
            if len(w)>=2 and w not in STOP
        ]

    def bigrams(t):
        w=WORD.findall(t)
        return {
            (a,b)
            for a,b in zip(w[:-1],w[1:])
            if a not in STOP or b not in STOP
        }

    print("BUILD PRODUCT EVIDENCE",flush=True)

    titles=[]
    full=[]
    df=Counter()

    for p in tqdm(pids,desc="Catalog"):

        x=cat[p]

        title=clean(x.get("title"))

        doc=" ".join(
            clean(x.get(k))
            for k in (
                "title","store",
                "features","description"
            )
        )

        titles.append(title)
        full.append(doc)

        df.update(set(words(doc)))

    idf={
        w:min(
            8.,
            float(np.log(
                (len(pids)+1)/(f+1)
            ))
        )
        for w,f in df.items()
    }

    def weight(ws):
        return sum(
            idf.get(w,8.)
            for w in ws
        )

    @lru_cache(maxsize=8192)
    def product(pid):

        x=cat[pids[pid]]

        t=titles[pid]
        d=full[pid]

        f=clean(x.get("features"))
        desc=clean(x.get("description"))
        store=clean(x.get("store"))

        return {
            "title":set(words(t)),
            "full":set(words(d)),
            "feature":set(words(f)),
            "description":set(words(desc)),
            "store":set(words(store)),
            "title_bigram":bigrams(t),
            "full_bigram":bigrams(d),
            "numbers":set(NUM.findall(d)),
            "models":set(MODEL.findall(t)),
            "rare":{
                w for w in words(d)
                if idf.get(w,0)>=5
            }
        }

    def query(row):

        reviews=[
            clean(r.get("text",""))
            for r in row["reviews"]
            if isinstance(r,dict)
        ][:5]

        reviews=reviews or [""]

        sets=[
            set(words(r))
            for r in reviews
        ]

        joined=" ".join(reviews)
        union=set().union(*sets)

        counts=Counter()

        for s in sets:
            counts.update(s)

        return {
            "sets":sets,
            "words":union,
            "counts":counts,
            "bigram":set().union(
                *(bigrams(r) for r in reviews)
            ),
            "numbers":set(NUM.findall(joined)),
            "models":set(MODEL.findall(joined)),
            "rare":{
                w for w in union
                if idf.get(w,0)>=5
            }
        }

    ev_names=[]

    for field in (
        "title",
        "full",
        "feature",
        "description",
        "store"
    ):
        ev_names.extend([
            field+"_idf_match",
            field+"_query_coverage",
            field+"_product_coverage",
            field+"_jaccard",
            field+"_review_max",
            field+"_review_mean",
            field+"_review_agreement"
        ])

    ev_names.extend([
        "title_bigram_count",
        "full_bigram_count",
        "rare_match_count",
        "rare_match_idf",
        "rare_query_coverage",
        "numeric_match_count",
        "numeric_query_coverage",
        "model_match_count",
        "model_query_coverage",
        "model_product_coverage",
        "model_no_overlap"
    ])


    def build(rows, ids):
        N,K=ids.shape
        gix=np.arange(N)
        E=np.zeros(
            (N,K,len(ev_names)),
            np.float32
        )

        # Evidence computed in bounded query chunks.

        for i in range(N):

            q=query(rows[int(gix[i])])

            qw=q["words"]
            qweight=max(weight(qw),1e-6)

            review_weights=[
                max(weight(s),1e-6)
                for s in q["sets"]
            ]

            for j,pid in enumerate(ids[i]):

                p=product(int(pid))
                vals=[]

                for field in (
                    "title",
                    "full",
                    "feature",
                    "description",
                    "store"
                ):

                    pw=p[field]

                    match=qw&pw

                    mw=weight(match)
                    pwgt=max(weight(pw),1e-6)

                    rs=[
                        weight(r&pw)/denom
                        for r,denom in zip(
                            q["sets"],review_weights
                        )
                    ]

                    agreement=sum(
                        idf.get(w,8.)*
                        max(q["counts"][w]-1,0)
                        for w in match
                    )

                    vals.extend([
                        mw,
                        mw/qweight,
                        mw/pwgt,
                        mw/max(
                            qweight+pwgt-mw,1e-6
                        ),
                        max(rs),
                        np.mean(rs),
                        agreement
                    ])

                rare=q["rare"]&p["rare"]
                nums=q["numbers"]&p["numbers"]
                models=q["models"]&p["models"]

                vals.extend([
                    len(q["bigram"]&p["title_bigram"]),
                    len(q["bigram"]&p["full_bigram"]),
                    len(rare),
                    weight(rare),
                    len(rare)/max(len(q["rare"]),1),
                    len(nums),
                    len(nums)/max(len(q["numbers"]),1),
                    len(models),
                    len(models)/max(len(q["models"]),1),
                    len(models)/max(len(p["models"]),1),
                    float(
                        bool(q["models"])
                        and bool(p["models"])
                        and not bool(models)
                    )
                ])

                E[i,j]=vals

        assert np.isfinite(E).all()


        return E
    return build, ev_names


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def atomic_npz(path, **arrays):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


@contextmanager
def run_lock(directory):
    # OS releases the lock after termination; the marker file may remain safely.
    f=(directory/'run.lock').open('a+b')
    f.seek(0,2)
    if f.tell()==0:
        f.write(b'0');f.flush()
    f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise RuntimeError('Another process is using this output directory. Run one command at a time.')
    try:
        yield
    finally:
        f.close()


def candidates_ok(ids, products, label):
    require(ids.ndim==2 and np.issubdtype(ids.dtype,np.integer),label+': invalid ID matrix')
    require(((ids>=0)&(ids<products)).all(),label+': product index out of range')
    require((np.diff(np.sort(ids,axis=1),axis=1)>0).all(),label+': duplicate candidates')


def reorder(keys, wanted, label):
    keys=[str(k) for k in keys]
    require(len(set(keys))==len(keys),label+': duplicate mapping keys')
    lookup={k:i for i,k in enumerate(keys)}
    require(all(str(k) in lookup for k in wanted),label+': missing query mapping')
    return np.asarray([lookup[str(k)] for k in wanted],np.int64)


def hybrid(sources, k=100):
    n=len(sources['V71'])
    ids=np.empty((n,k),np.int32)
    values=np.empty((n,k),np.float32)
    for i in tqdm(range(n),desc='Verify hybrid candidates'):
        score={}
        for name,w in (('V71',1.),('V58',.25),('V14',.25)):
            seen=set()
            for r,p in enumerate(sources[name][i],1):
                p=int(p)
                if p<0 or p in seen: continue
                seen.add(p)
                score[p]=score.get(p,0.)+w/(20+r)
        chosen=sorted(score,key=lambda p:(-score[p],p))[:k]
        require(len(chosen)==k,'Insufficient hybrid candidates')
        ids[i]=chosen
        values[i]=[score[p] for p in chosen]
    return ids,values


def make_features(rows,ids,ce,retrieval,sources,engine,ev_names):
    legacy,names=legacy_features(ids,ce,retrieval,sources)
    E=engine(rows,ids)
    F=np.concatenate([legacy,E,norm(E)],axis=-1).astype(np.float32)
    names=names+ev_names+[n+'_z' for n in ev_names]
    require(F.shape[-1]==150 and len(names)==150,'Feature count mismatch')
    require(np.isfinite(F).all(),'Nonfinite features')
    return F,names


def predict_models(models,F,ce):
    n,k=ce.shape
    combined=models['combined'].predict(F.reshape(-1,150),num_threads=6).reshape(n,k)
    evidence=models['evidence_only'].predict(F[:,:,58:].reshape(-1,92),num_threads=6).reshape(n,k)
    pos=np.broadcast_to(np.arange(1,k+1),ce.shape).astype(np.float32)
    fusion=1/(20+pos)+1/(20+ranks(ce))+.5/(20+ranks(evidence))
    require(np.isfinite(combined).all() and np.isfinite(fusion).all(),'Nonfinite model scores')
    return combined,evidence,fusion


def replay(root, pids, cat, engine, ev_names, models):
    O=root/'outputs'
    path=O/'independent_evidence_v121e2/fixed_holdout.npz'
    with np.load(path,allow_pickle=False) as z:
        data={key:z[key].copy() for key in ('ids','gold','indices','global_indices','mask','ce','retrieval',
              'features','feature_names','combined_scores','evidence_only_scores',
              'combined_ranker_predictions','evidence_only_fusion_predictions')}
    ids=data['ids'];n,k=ids.shape
    require(k==100 and data['mask'].all(),'Holdout candidate mask mismatch')
    candidates_ok(ids,len(pids),'Holdout')
    rows=read(root/'data/train_gold.json')
    gix=data['global_indices'];ix=data['indices'];gold=data['gold']
    vi=np.load(O/'multi_review_attention_v16/val_indices.npy',allow_pickle=False)
    require(np.array_equal(vi[ix],gix),'Holdout global/local index mismatch')
    require(np.array_equal(np.asarray(read(O/'data_split.json')['val_indices']),vi),'Validation split mismatch')
    mp={p:i for i,p in enumerate(pids)}
    require(np.array_equal([mp[str(rows[int(i)]['item_id'])] for i in gix],gold),'Gold/product ID mapping mismatch')
    require(data['features'].shape==(n,k,150),'Saved feature shape mismatch')
    combined,evidence,fusion=predict_models(models,data['features'],data['ce'])
    for name,actual in (('combined',combined),('evidence_only',evidence)):
        err=float(np.max(np.abs(actual-data[name+'_scores'])))
        print('SAVED MODEL REPLAY',name,'MAX ERROR',err,flush=True)
        require(np.allclose(actual,data[name+'_scores'],rtol=1e-8,atol=1e-8),'Saved model does not reproduce '+name)
    cp=ranking(ids,combined);ep=ranking(ids,fusion)
    require(np.array_equal(cp[:,:10],data['combined_ranker_predictions'][:,:10]),'Combined top10 mismatch')
    require(
    ep.shape == ids.shape
    and np.array_equal(np.sort(ep, axis=1), np.sort(ids, axis=1)),
    "Invalid evidence fusion ranking",
)
    print('EXISTING HOLDOUT REPLAY (not a fresh evaluation):',json.dumps({
        'n':n,'combined_ranker_R10':float((cp[:,:10]==gold[:,None]).any(1).mean()),
        'evidence_only_fusion_R10':float((ep[:,:10]==gold[:,None]).any(1).mean())}),flush=True)
    sources={}
    for name,path,key in (
        ('V71','dual_holdout_v71/20261127231946216912/predictions.npz','V71'),
        ('V58','tfidf_v58_holdout/fixed_holdout.npz','predictions')):
        with np.load(O/path,allow_pickle=False) as z:
            order=reorder(z['indices'],gix,name+' holdout')
            require(np.array_equal(z['gold'][order],gold),name+' holdout gold mismatch')
            sources[name]=z[key][order].copy()
    sources['V14']=np.load(O/'supervised_retriever_rebuilt/val_top100.npy',allow_pickle=False)[ix]
    regenerated,ret=hybrid(sources)
    require(np.array_equal(regenerated,ids),'Hybrid top100 differs from saved V121 inputs')
    require(np.allclose(ret,data['retrieval'],rtol=0,atol=1e-8),'Retrieval score mismatch')
    chosen=np.unique(np.linspace(0,n-1,min(16,n),dtype=int))
    F,names=make_features([rows[int(gix[i])] for i in chosen],ids[chosen],data['ce'][chosen],
        data['retrieval'][chosen],{k:v[chosen] for k,v in sources.items()},engine,ev_names)
    require(names==data['feature_names'].tolist(),'Feature names/order mismatch')
    expected=data['features'][chosen]
    error=np.max(np.abs(F-expected),axis=(0,1))
    print('REBUILT FEATURE MAX ERROR',float(error.max()),flush=True)
    if not np.allclose(F,expected,rtol=2e-5,atol=2e-5):
        bad=np.argsort(-error)[:5]
        raise ValueError('Feature reproduction mismatch: '+str([(names[j],float(error[j])) for j in bad]))
    c,e,f=predict_models(models,F,data['ce'][chosen])
    require(np.allclose(c,combined[chosen],rtol=1e-7,atol=1e-7),'Rebuilt combined features change model output')
    require(np.allclose(e,evidence[chosen],rtol=1e-7,atol=1e-7),'Rebuilt evidence features change model output')
    require(np.array_equal(ranking(ids[chosen],f)[:,:10],ep[chosen,:10]),'Rebuilt fusion ordering mismatch')
    print('CPU REPLAY PASSED: IDs, candidate generation, 150 feature names, feature values, model scores.',flush=True)
    return data,rows,chosen,names


class CEScorer:
    def __init__(self,modelpath,pids,cat,pair_batch):
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        require(torch.cuda.is_available(),'CUDA unavailable; --check works on CPU, inference requires your local GPU')
        self.torch=torch
        self.tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(modelpath,local_files_only=True).cuda().eval()
        require(self.model.config.num_labels==1,'CE must have one output logit')
        self.pids=pids;self.cat=cat;self.pair_batch=pair_batch;self.cache={}
        self.bf16=torch.cuda.is_bf16_supported()
        print('GPU:',torch.cuda.get_device_name(),'| pair batch:',pair_batch,'| BF16:',self.bf16,flush=True)

    @staticmethod
    def clean(x):
        if isinstance(x,list):return ' '.join(map(CEScorer.clean,x))
        return re.sub(r'\s+',' ',re.sub(r'<[^>]+>|\[\[VIDEOID:.*?\]\]',' ',html.unescape(str(x or '')))).strip()

    def enc(self,x,n):
        return self.tok.encode(x,add_special_tokens=False,truncation=True,max_length=n)

    def product(self,pid):
        pid=int(pid)
        if pid not in self.cache:
            x=self.cat[self.pids[pid]]
            title=self.enc(self.clean(x.get('title')),64)
            rest=self.enc(' '.join(self.clean(x.get(k)) for k in ('store','features','description')),125-len(title))
            self.cache[pid]=title+[self.tok.sep_token_id]+rest
        return self.cache[pid]

    def score(self,row,candidates):
        rr=[self.clean(r.get('text','')) for r in row['reviews'] if isinstance(r,dict)]
        rr=[self.enc(x,160) for x in ([x for x in rr if x][:5] or [''])]
        n=len(rr);out=[];torch=self.torch
        with torch.inference_mode():
            for start in range(0,len(candidates),max(1,self.pair_batch//n)):
                cc=candidates[start:start+max(1,self.pair_batch//n)];items=[]
                for pid in cc:
                    p=self.product(pid)
                    for q in rr:
                        ids=self.tok.build_inputs_with_special_tokens(q,p)
                        require(len(ids)<=self.model.config.max_position_embeddings,'CE input too long')
                        items.append({'input_ids':ids,'attention_mask':[1]*len(ids),
                            'token_type_ids':self.tok.create_token_type_ids_from_sequences(q,p)})
                b={k:v.cuda() for k,v in self.tok.pad(items,padding=True,return_tensors='pt').items()}
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.bf16):
                    v=self.model(**b).logits.float().reshape(len(cc),n)
                out.extend((.5*v.mean(-1)+.5*v.max(-1).values).cpu().numpy().tolist())
        result=np.asarray(out,np.float32)
        require(np.isfinite(result).all(),'Nonfinite new CE logits')
        return result


def cache_probe(scorer,rows,ids,scores,label,max_queries=8):
    usable=np.flatnonzero(np.isfinite(scores).any(1))
    if len(usable)==0:
        print(label,': no finite cache to reuse',flush=True)
        return {'pairs':0,'max_error':None}
    chosen=usable[np.unique(np.linspace(0,len(usable)-1,min(max_queries,len(usable)),dtype=int))]
    errors=[]
    for i in chosen:
        j=np.flatnonzero(np.isfinite(scores[i]))[:6]
        actual=scorer.score(rows[int(i)],ids[i,j])
        errors.extend(np.abs(actual-scores[i,j]).tolist())
    maximum=max(errors)
    print(label,'PROBED PAIRS',len(errors),'MAX ERROR',maximum,flush=True)
    require(maximum<=1e-4,label+': cache compatibility failed; refusing to mix scores')
    return {'pairs':len(errors),'max_error':maximum}


def validate_csv(path,qids,pids,expected=None):
    catalog=set(pids);wanted=list(map(str,qids));seen=[]
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f)
        require(next(r,None)==['query_id']+[f'item_id_{i}' for i in range(1,11)],'CSV header mismatch')
        for row in r:
            require(len(row)==11,'CSV must have 11 columns')
            require(len(set(row[1:]))==10,'CSV contains duplicate predictions')
            require(all(p in catalog for p in row[1:]),'CSV contains unknown product IDs')
            if expected is not None:
                require(len(seen)<len(expected),'CSV has extra rows')
                require(row[1:]==[pids[int(p)] for p in expected[len(seen)]],'CSV prediction mapping mismatch')
            seen.append(row[0])
    require(seen==wanted and len(set(seen))==len(seen),'CSV query order/coverage mismatch')
    return {'rows':len(seen),'columns':11,'unique_products_per_row':10,'validated':True}


def write_submission(path,qids,pids,predictions):
    candidates_ok(predictions,len(pids),'Submission predictions')
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['query_id']+[f'item_id_{i}' for i in range(1,11)])
        for q,p in zip(qids,predictions):w.writerow([str(q)]+[pids[int(i)] for i in p])
    result=validate_csv(tmp,qids,pids,predictions)
    os.replace(tmp,path)
    return result


def execute(args):
    import lightgbm as lgb
    from importlib.metadata import version,PackageNotFoundError
    root=args.root.resolve();O=root/'outputs'
    mode='run' if args.run else ('smoke' if args.smoke else 'check')
    print('===== V121 DEPLOYMENT =====',flush=True)
    print('MODE:',mode,'| NO TRAINING | NO NETWORK | NO AUTOMATIC KAGGLE UPLOAD',flush=True)
    print('GPU inference only in --smoke / --run. Input budgets remain review=160, product=126.',flush=True)
    modeldir=O/'reviewwise_v25/best'
    required=[
        'data/catalog.json','data/train_gold.json','data/test_queries.json',
        'outputs/product_ids.json','outputs/data_split.json',
        'outputs/multi_review_attention_v16/val_indices.npy',
        'outputs/supervised_retriever_rebuilt/val_top100.npy',
        'outputs/dual_holdout_v71/20261127231946216912/predictions.npz',
        'outputs/tfidf_v58_holdout/fixed_holdout.npz',
        'outputs/independent_hybrid_v119/test_top300.npz',
        'outputs/test_retrieval_v119/V71_test.npz','outputs/test_retrieval_v119/V58_test.npz',
        'outputs/test_retrieval_v119/V14_test.npz',
        'outputs/independent_evidence_v121e2/fixed_holdout.npz',
        'outputs/independent_evidence_v121d2/combined_ranker.txt',
        'outputs/independent_evidence_v121d2/evidence_only_ranker.txt',
    ]
    missing=[p for p in required if not (root/p).is_file()]
    require(not missing,'Missing required files: '+', '.join(missing))
    require(modeldir.is_dir(),'Missing reviewwise_v25/best model directory')
    model_files=sorted(p for p in modeldir.iterdir() if p.is_file())
    require(any(p.suffix=='.safetensors' or p.name=='pytorch_model.bin' for p in model_files),'CE weights not found')
    optional=['outputs/deploy_v27/test_pool.npz','outputs/deploy_v27/test_ce.npy']
    versions={}
    for name in ('numpy','scipy','scikit-learn','lightgbm','torch','transformers'):
        try: versions[name]=version(name)
        except PackageNotFoundError:versions[name]='unavailable'
    print('Hashing inputs to keep resume results tied to the same data/models...',flush=True)
    hashes={}
    hash_paths=[root/p for p in required]+model_files+[root/p for p in optional if (root/p).is_file()]
    for p in tqdm(hash_paths,desc='Input fingerprints'):
        hashes[p.relative_to(root).as_posix()]=sha(p)
    manifest={'script_sha256':sha(Path(__file__)),'inputs':hashes,'versions':versions,
              'pair_batch':args.pair_batch,'budgets':[160,126],'candidate_k':100,
              'outputs':['combined_ranker','evidence_only_fusion']}
    fingerprint=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:20]
    dest=O/'deploy_v121_v129'/fingerprint
    dest.mkdir(parents=True,exist_ok=True)
    with run_lock(dest):
        atomic_json(dest/'manifest.json',manifest)
        print('OUTPUT:',dest,flush=True)
        if mode=='run':
            receipt=dest/'smoke_passed.json'
            require(receipt.is_file() and read(receipt).get('fingerprint')==fingerprint,
                'Run --smoke first with these exact inputs and --pair-batch setting; full inference has not started.')
        pids=list(map(str,read(O/'product_ids.json')))
        records=read(root/'data/catalog.json');cat={str(r['item_id']):r for r in records};del records
        require(len(pids)==len(set(pids))==len(cat)==50000 and set(pids)==set(cat),'Catalog/product mapping mismatch')
        test=read(root/'data/test_queries.json')
        qids=np.asarray([str(r['query_id']) for r in test])
        require(len(test)==len(set(qids))==19858,'Expected 19858 unique test queries')
        sources={}
        for name,k in (('V71',300),('V58',100),('V14',100)):
            with np.load(O/f'test_retrieval_v119/{name}_test.npz',allow_pickle=False) as z:
                require(len(z['query_ids'])==len(qids),name+': unexpected query count')
                order=reorder(z['query_ids'],qids,name+' test')
                sources[name]=z['predictions'][order].copy()
            require(sources[name].shape==(len(test),k),name+': source shape mismatch')
            candidates_ok(sources[name],len(pids),name)
        with np.load(O/'independent_hybrid_v119/test_top300.npz',allow_pickle=False) as z:
            require(len(z['query_ids'])==len(qids),'Hybrid query count mismatch')
            order=reorder(z['query_ids'],qids,'Hybrid test')
            ids=z['ids'][order,:100].copy();retrieval=z['scores'][order,:100].copy()
            require(z['mask'][order,:100].all(),'Invalid top100 hybrid mask')
        candidates_ok(ids,len(pids),'Test hybrid')
        require(ids.shape==(len(test),100),'Test candidate shape mismatch')
        regenerated,ret=hybrid(sources)
        require(np.array_equal(regenerated,ids),'Test hybrid candidate order differs from V119 formula')
        require(np.allclose(ret,retrieval,rtol=0,atol=1e-8),'Test hybrid scores differ from V119 formula')
        del regenerated,ret
        old_ids=old_scores=None
        reuse=np.full(ids.shape,np.nan,np.float32)
        if all((root/p).is_file() for p in optional):
            with np.load(root/optional[0],allow_pickle=False) as z:
                require(len(z['query_ids'])==len(qids),'V27 cache query count mismatch')
                order=reorder(z['query_ids'],qids,'V27 test cache')
                old_ids=z['ids'][order].copy()
            old_scores=np.load(root/optional[1],allow_pickle=False)[order].copy()
            require(old_scores.shape==old_ids.shape==(len(test),100),'V27 cache shape mismatch')
            candidates_ok(old_ids,len(pids),'V27 cache')
            for i in range(len(test)):
                lookup={int(p):float(s) for p,s in zip(old_ids[i],old_scores[i]) if np.isfinite(s)}
                reuse[i]=[lookup.get(int(p),np.nan) for p in ids[i]]
        counts={'queries':len(test),'total_candidate_pairs':int(ids.size),
                'potentially_reusable_pairs':int(np.isfinite(reuse).sum()),
                'pairs_missing_from_old_cache':int((~np.isfinite(reuse)).sum())}
        print('CACHE PLAN (reuse needs GPU probes):',json.dumps(counts),flush=True)
        models={name:lgb.Booster(model_file=str(O/f'independent_evidence_v121d2/{name}_ranker.txt'))
                for name in ('combined','evidence_only')}
        require(models['combined'].num_feature()==150 and models['evidence_only'].num_feature()==92,'Ranker dimension mismatch')
        engine,ev_names=evidence_engine(pids,cat)
        held,train,chosen,names=replay(root,pids,cat,engine,ev_names,models)
        atomic_json(dest/'cpu_check.json',{'fingerprint':fingerprint,'passed':True,**counts})
        if mode=='check':
            print('CPU CHECK PASSED. Next: python deploy_v121_v129.py --smoke',flush=True)
            return
        scorer=CEScorer(modeldir,pids,cat,args.pair_batch)
        heldrows=[train[int(i)] for i in held['global_indices']]
        probes={'validation_cache':cache_probe(scorer,heldrows,held['ids'],held['ce'],'ORIGINAL CE CACHE')}
        if old_ids is not None:
            probes['test_cache']=cache_probe(scorer,test,old_ids,old_scores,'V27 TEST CACHE')
        atomic_json(dest/'gpu_cache_check.json',{'fingerprint':fingerprint,**probes})
        del train,heldrows,held,old_ids,old_scores
        stop=16 if mode=='smoke' else len(test)
        chunk_dir=dest/'chunks';chunk_dir.mkdir(exist_ok=True)
        computed=0;started=time.perf_counter();touched=0
        for start in range(0,stop,100):
            end=min(start+100,len(test));work_end=min(end,stop);path=chunk_dir/f'{start:06d}_{end:06d}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as z:b={k:z[k].copy() for k in z.files}
                require(str(b['fingerprint'].item())==fingerprint,'Chunk fingerprint mismatch')
                require(np.array_equal(b['ids'],ids[start:end]) and np.array_equal(b['query_ids'],qids[start:end]),'Chunk ID mismatch')
                require(all(b[k].shape==(end-start,100) for k in ('ce_scores','combined_scores','evidence_fusion_scores')),'Chunk shape mismatch')
                require(b['done'].shape==(end-start,) and b['done'].dtype==np.bool_,'Chunk completion flag mismatch')
                for key in ('ce_scores','combined_scores','evidence_fusion_scores'):
                    require(np.isfinite(b[key][b['done']]).all(),'Incomplete scores in completed chunk')
            else:
                b={'fingerprint':np.asarray(fingerprint),'query_ids':qids[start:end], 'ids':ids[start:end],
                   'ce_scores':reuse[start:end].copy(),'combined_scores':np.full((end-start,100),np.nan),
                   'evidence_fusion_scores':np.full((end-start,100),np.nan),'done':np.zeros(end-start,bool)}
            selected=np.flatnonzero(~b['done'][:work_end-start])
            if len(selected)==0:
                print('REUSED completed queries:',work_end,'/',stop,flush=True)
                continue
            print('SCORING queries',start+1,'to',work_end,'of',stop,flush=True)
            for t,j in enumerate(selected,1):
                pending=np.flatnonzero(~np.isfinite(b['ce_scores'][j]))
                if len(pending):
                    b['ce_scores'][j,pending]=scorer.score(test[start+j],ids[start+j,pending])
                    computed+=len(pending)
                if t%10==0 or t==len(selected):
                    atomic_npz(path,**b)
                    print('CE PROGRESS:',start+int(j)+1,'/',stop,'| new pairs this run:',computed,flush=True)
            gi=start+selected
            print('CPU: calculating evidence and saved ranker scores for',len(gi),'queries...',flush=True)
            F,fn=make_features([test[int(i)] for i in gi],ids[gi],b['ce_scores'][selected],retrieval[gi],
                {k:v[gi] for k,v in sources.items()},engine,ev_names)
            require(fn==names,'Test feature order mismatch')
            c,e,f=predict_models(models,F,b['ce_scores'][selected])
            b['combined_scores'][selected]=c;b['evidence_fusion_scores'][selected]=f;b['done'][selected]=True
            atomic_npz(path,**b);touched+=len(gi)
            del F,c,e,f
            print('COMPLETED:',work_end,'/',stop,flush=True)
        elapsed=time.perf_counter()-started
        summary={'fingerprint':fingerprint,'mode':mode,**counts,'new_ce_pairs_this_run':computed,
            'new_ranked_queries_this_run':touched,'elapsed_scoring_seconds':round(elapsed,2),
            'peak_gpu_allocated_gb':round(scorer.torch.cuda.max_memory_allocated()/1024**3,3)}
        if mode=='smoke':
            # No CSV is created for a partial test set.
            summary['smoke_queries']=stop
            summary['passed']=True
            if computed:
                remaining=max(0,counts['pairs_missing_from_old_cache']-computed)
                summary['rough_remaining_hours']=round(remaining*elapsed/computed/3600,2)
                summary['estimate_note']='Rough extrapolation only; review lengths, cache coverage and CPU evidence time vary.'
            atomic_json(dest/'smoke_passed.json',summary)
            print('===== SMOKE PASSED =====',flush=True)
            print(json.dumps(summary,indent=2),flush=True)
            print('No submission created. Continue with the same command using --run instead of --smoke.',flush=True)
            return
        ce=np.empty(ids.shape,np.float32);cs=np.empty(ids.shape);fs=np.empty(ids.shape)
        for start in range(0,len(test),100):
            end=min(start+100,len(test));path=chunk_dir/f'{start:06d}_{end:06d}.npz'
            with np.load(path,allow_pickle=False) as z:
                require(str(z['fingerprint'].item())==fingerprint and z['done'].all(),'Not all test queries are complete')
                require(np.array_equal(z['query_ids'],qids[start:end]) and np.array_equal(z['ids'],ids[start:end]),'Final chunk mapping mismatch')
                ce[start:end]=z['ce_scores'];cs[start:end]=z['combined_scores'];fs[start:end]=z['evidence_fusion_scores']
        require(np.isfinite(ce).all() and np.isfinite(cs).all() and np.isfinite(fs).all(),'Nonfinite final scores')
        cp=ranking(ids,cs)[:,:10];ep=ranking(ids,fs)[:,:10]
        atomic_npz(dest/'test_results.npz',query_ids=qids,ids=ids,mask=np.ones(ids.shape,bool),
            ce_scores=ce,retrieval_scores=retrieval,combined_scores=cs,evidence_fusion_scores=fs,
            combined_predictions=cp,evidence_fusion_predictions=ep,feature_names=np.asarray(names),fingerprint=np.asarray(fingerprint))
        summary['submissions']={}
        for name,p in (('combined_ranker',cp),('evidence_only_fusion',ep)):
            path=dest/f'submission_v121_{name}.csv'
            summary['submissions'][name]=write_submission(path,qids,pids,p)
            print('VALIDATED CSV:',path,flush=True)
        summary['selection_note']='Two existing fixed methods; no test labels, no new training, no score-based selection.'
        atomic_json(dest/'complete.json',summary)
        print('===== DEPLOYMENT COMPLETE =====',flush=True)
        print(json.dumps(summary,indent=2),flush=True)
        print('No Kaggle upload performed. Original files/checkpoints unchanged.',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true')
    group.add_argument('--smoke',action='store_true')
    group.add_argument('--run',action='store_true')
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--pair-batch',type=int,default=32)
    args=ap.parse_args()
    require(args.pair_batch>=5,'--pair-batch must be >=5')
    execute(args)


if __name__=='__main__':
    main()
