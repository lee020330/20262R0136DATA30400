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

from pathlib import Path
import ast
import copy
import json
import time
import re
import html
import os

import numpy as np
import torch
import torch.nn.functional as F
import lightgbm as lgb
import joblib

from transformers import AutoTokenizer, AutoModel

from deploy_v121_v129 import (
    atomic_npz,
    atomic_json,
    write_submission,
    run_lock,
    sha
)

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "test_semantic_v178"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

TOP = 50
CHUNK = 200

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

meta = load(
    O / "test_features_v178b/test_metadata.npz"
)

base = load(
    O / "final_test_v178a/test_base.npz"
)

lex = load(
    O / "test_lexical_v178c1/test_scores.npz"
)

dense = load(
    O / "test_dense_v178c2/test_scores.npz"
)

test = read(ROOT / "data/test_queries.json")
train = read(ROOT / "data/train_gold.json")

pids = read(O / "product_ids.json")

catalog = {
    str(x["item_id"]): x
    for x in read(ROOT / "data/catalog.json")
}

query_ids = np.asarray([
    str(x["query_id"])
    for x in test
])

ids = meta["ids"]

N, K = ids.shape

require(
    (N, K) == (19858, 100),
    "Test shape mismatch"
)

require(
    meta["mask"].all(),
    "Invalid test mask"
)

for d in [meta, base, lex, dense]:

    require(
        np.array_equal(
            d["query_ids"].astype(str),
            query_ids
        ),
        "Query alignment mismatch"
    )

    require(
        np.array_equal(d["ids"], ids),
        "Candidate alignment mismatch"
    )

require(
    ((ids >= 0) & (ids < len(pids))).all(),
    "Invalid candidate IDs"
)

require(
    (
        np.diff(
            np.sort(ids, axis=1),
            axis=1
        ) > 0
    ).all(),
    "Duplicate candidates"
)

require(
    len(pids) == len(set(pids))
    == len(catalog) == 50000,
    "Invalid catalog mapping"
)

F_base = np.load(
    O / "test_features_v178b/test_features.npy",
    mmap_mode="r"
)

require(
    F_base.shape == (N, K, 150),
    "Base feature shape mismatch"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

v172 = load(
    O / "large_scale_lexical_v172/results.npz"
)

v173 = load(
    O / "large_scale_dense_v173/results.npz"
)

v176 = load(
    O / "supervised_stacking_v176/results.npz"
)

for d in [v172, v173, v176]:

    require(
        np.array_equal(
            d["ids"], hold["ids"]
        ),
        "Holdout candidate mismatch"
    )

    require(
        np.array_equal(
            d["global_indices"].reshape(-1),
            hold["global_indices"].reshape(-1)
        ),
        "Holdout query mismatch"
    )

    require(
        np.array_equal(
            d["gold"].reshape(-1),
            hold["gold"].reshape(-1)
        ),
        "Holdout gold mismatch"
    )

test_order = np.argsort(
    -meta["combined_scores"],
    axis=1,
    kind="stable"
)

test_ranked = np.take_along_axis(
    ids,
    test_order,
    axis=1
)

test_top = test_ranked[:, :TOP]

hold_order = np.argsort(
    -hold["combined_scores"],
    axis=1,
    kind="stable"
)

hold_ranked = np.take_along_axis(
    hold["ids"],
    hold_order,
    axis=1
)

hold_top = hold_ranked[:, :TOP]

SOURCE153 = ROOT / (
    "evaluate_bidirectional_alignment_v153.py"
)

SOURCE163 = ROOT / (
    "evaluate_multiview_dense_v163.py"
)

SOURCE164 = ROOT / (
    "evaluate_attribute_bm25_v164.py"
)

MODEL_ROOT = (
    O / "retriever_dual_v71"
    / "20261127231946216912"
)

def tree_of(path):

    return ast.parse(
        path.read_text(
            encoding="utf-8-sig"
        )
    )

def function_node(tree, name):

    result = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    ]

    require(
        len(result) == 1,
        f"Function not found: {name}"
    )

    return result[0]

def execute_nodes(nodes, namespace):

    module = ast.Module(
        body=copy.deepcopy(nodes),
        type_ignores=[]
    )

    ast.fix_missing_locations(module)

    exec(
        compile(
            module,
            "<original_functions>",
            "exec"
        ),
        namespace
    )

def extract_functions(
    tree,
    names,
    namespace
):

    nodes = [
        function_node(tree, name)
        for name in names
    ]

    execute_nodes(
        nodes,
        namespace
    )

def extract_feature_names(
    tree,
    namespace
):

    selected = []

    for node in tree.body:

        if isinstance(node, ast.Assign):

            if any(
                isinstance(t, ast.Name)
                and t.id == "feature_names"
                for t in node.targets
            ):

                selected.append(node)

        elif isinstance(node, ast.For):

            code = ast.unparse(node)

            if "feature_names.append" in code:

                selected.append(node)

        elif isinstance(node, ast.Expr):

            code = ast.unparse(node)

            if code.startswith(
                "feature_names.extend("
            ):

                selected.append(node)

    execute_nodes(
        selected,
        namespace
    )

    return list(
        namespace["feature_names"]
    )

def verify_features(
    actual,
    expected,
    label,
    atol=2e-5,
    rtol=2e-5
):

    require(
        actual.shape == expected.shape,
        label + ": shape mismatch"
    )

    require(
        np.array_equal(
            np.isnan(actual),
            np.isnan(expected)
        ),
        label + ": NaN pattern mismatch"
    )

    finite = (
        np.isfinite(actual)
        & np.isfinite(expected)
    )

    diff = np.abs(
        actual[finite]
        - expected[finite]
    )

    print(json.dumps({
        "replay": label,
        "mae": float(diff.mean())
        if len(diff) else 0.0,
        "max_error": float(diff.max())
        if len(diff) else 0.0
    }), flush=True)

    require(
        np.allclose(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
            equal_nan=True
        ),
        label + ": reproduction failed"
    )

def run_cached(
    name,
    candidates,
    names,
    compute,
    allow_nan=False,
    chunk=CHUNK
):

    path = OUT / f"{name}.npz"
    progress = OUT / f"{name}_progress.npz"

    shape = (
        len(candidates),
        candidates.shape[1],
        len(names)
    )

    def validate(d):

        require(
            np.array_equal(
                d["query_ids"], query_ids
            ),
            name + ": query mismatch"
        )

        require(
            np.array_equal(
                d["candidates"],
                candidates
            ),
            name + ": candidate mismatch"
        )

        require(
            d["feature_names"].tolist()
            == names,
            name + ": feature schema mismatch"
        )

        require(
            d["features"].shape == shape,
            name + ": shape mismatch"
        )

    if path.exists():

        d = load(path)

        validate(d)

        print("Loaded:", name)

        return d["features"]

    result = np.full(
        shape,
        np.nan,
        dtype=np.float32
    )

    done = np.zeros(
        len(candidates),
        dtype=bool
    )

    if progress.exists():

        d = load(progress)

        validate(d)

        result = d["features"]
        done = d["done"]

        require(
            done.shape == (N,)
            and done.dtype == np.bool_,
            "Invalid progress flags"
        )

        print(
            name,
            "resumed:",
            int(done.sum())
        )

    for start in range(
        0,
        len(candidates),
        chunk
    ):

        end = min(
            start + chunk,
            len(candidates)
        )

        rows = np.arange(start, end)
        rows = rows[~done[rows]]

        if not len(rows):
            continue

        values = compute(rows)

        require(
            values.shape == (
                len(rows),
                shape[1],
                shape[2]
            ),
            name + ": generated shape mismatch"
        )

        require(
            not np.isinf(values).any(),
            name + ": infinite features"
        )

        if not allow_nan:

            require(
                np.isfinite(values).all(),
                name + ": nonfinite features"
            )

        result[rows] = values

        done[rows] = True

        atomic_npz(
            progress,
            query_ids=query_ids,
            candidates=candidates,
            feature_names=np.asarray(names),
            features=result,
            done=done
        )

        print(json.dumps({
            "stage": name,
            "completed": int(done.sum()),
            "total": len(done),
            "elapsed_seconds": round(
                time.perf_counter() - START,
                2
            )
        }), flush=True)

    require(
        done.all(),
        name + ": incomplete cache"
    )

    atomic_npz(
        path,
        query_ids=query_ids,
        candidates=candidates,
        feature_names=np.asarray(names),
        features=result
    )

    if progress.exists():

        progress.unlink()

    return result

tree164 = tree_of(SOURCE164)

print("\n===== V178 BM25 SETUP =====")

index = joblib.load(
    O / "attribute_bm25_v164/bm25_index.joblib"
)

require(
    list(index["product_ids"]) == pids,
    "BM25 product mapping mismatch"
)

terms = index[
    "vectorizer"
].get_feature_names_out()

ns164 = {
    "np": np,
    "re": re,
    "html": html,
    "TOP": TOP,
    "FIELDS": index["fields"],
    "vectorizer": index["vectorizer"],
    "matrices": index["matrices"],
    "lengths": index["lengths"],
    "averages": index["averages"],
    "idf": index["idf"],
    "numeric_term": np.asarray([
        bool(re.search(r"\d", t))
        and " " not in t
        for t in terms
    ]),
    "model_term": np.asarray([
        bool(re.search(r"[a-z]", t))
        and bool(re.search(r"\d", t))
        and " " not in t
        for t in terms
    ]),
    "rare_threshold": float(
        np.quantile(
            index["idf"], 0.80
        )
    )
}

extract_functions(
    tree164,
    [
        "text",
        "normalize",
        "reviews",
        "weighted_coverage",
        "bm25_scores"
    ],
    ns164
)

bm25_names = extract_feature_names(
    tree164,
    ns164
)

require(
    len(bm25_names) == 34,
    "BM25 feature count mismatch"
)

bm25_function = function_node(
    tree164,
    "build_features"
)

loops = [
    node for node in ast.walk(
        bm25_function
    )
    if isinstance(node, ast.For)
    and ast.unparse(node.iter)
    == "enumerate(groups)"
]

require(
    len(loops) == 1,
    "Original BM25 loop not found"
)

bm25_loop = copy.deepcopy(
    loops[0]
)

bm25_loop.body = [
    node for node in bm25_loop.body
    if not (
        isinstance(node, ast.If)
        and "completed:" in ast.unparse(node)
    )
]

bm25_module = ast.Module(
    body=[bm25_loop],
    type_ignores=[]
)

ast.fix_missing_locations(
    bm25_module
)

bm25_code = compile(
    bm25_module,
    "<original_bm25_loop>",
    "exec"
)

def compute_bm25(
    rows,
    ranked_candidates,
    all_records
):

    namespace = ns164.copy()

    namespace.update({
        "train": all_records,
        "groups": rows,
        "ranked": ranked_candidates,
        "lexical": np.zeros(
            (
                len(rows),
                TOP,
                len(bm25_names)
            ),
            dtype=np.float32
        )
    })

    # Extracted functions resolve globals
    # in the original namespace.

    ns164["train"] = all_records

    exec(
        bm25_code,
        namespace
    )

    return namespace["lexical"]

bm25_hold = load(
    O / "attribute_bm25_v164/holdout_features.npz"
)

require(
    np.array_equal(
        bm25_hold["candidates"],
        hold_top
    ),
    "BM25 holdout candidates mismatch"
)

require(
    np.array_equal(
        bm25_hold["global_indices"],
        hold["global_indices"]
    ),
    "BM25 holdout groups mismatch"
)

require(
    bm25_names
    == bm25_hold["feature_names"].tolist(),
    "BM25 schema mismatch"
)

probe = np.unique(
    np.linspace(
        0,
        len(hold_top) - 1,
        32,
        dtype=int
    )
)

actual = compute_bm25(
    hold["global_indices"][probe],
    hold_ranked[probe],
    train
)

verify_features(
    actual,
    bm25_hold["features"][probe],
    "V164 BM25"
)

print("\n===== V178 MANIFEST =====")

fingerprint_paths = [
    Path(__file__).resolve(),
    SOURCE153,
    SOURCE163,
    SOURCE164,
    ROOT / "data/test_queries.json",
    ROOT / "data/catalog.json",
    O / "product_ids.json",
    O / "test_features_v178b/test_metadata.npz",
    O / "test_features_v178b/manifest.json",
    O / "test_lexical_v178c1/test_scores.npz",
    O / "test_dense_v178c2/test_scores.npz",
    O / "large_scale_dense_v173/full_product_embeddings.npz",
    O / "multiview_dense_v163/product_embeddings.npz",
    O / "attribute_bm25_v164/bm25_index.joblib",
    O / "supervised_stacking_v176/full_stacking.txt"
]

for folder in [
    "query_encoder",
    "product_encoder"
]:

    fingerprint_paths.extend([
        p for p in (
            MODEL_ROOT / folder
        ).iterdir()
        if p.is_file()
    ])

manifest = {
    "queries": N,
    "candidate_width": K,
    "inputs": {
        str(p.relative_to(ROOT)): sha(p)
        for p in fingerprint_paths
    }
}

manifest_path = OUT / "manifest.json"

with run_lock(OUT):

    if manifest_path.exists():

        require(
            read(manifest_path) == manifest,
            "Input fingerprint changed"
        )

    else:

        require(
            not list(OUT.glob("*.npz")),
            "Existing cache without manifest"
        )

        atomic_json(
            manifest_path,
            manifest
        )

    bm25_test = run_cached(
        "bm25_features",
        test_top,
        bm25_names,
        lambda rows: compute_bm25(
            rows,
            test_ranked[rows],
            test
        ),
        chunk=500
    )

    print("\n===== V178 MULTIVIEW SETUP =====")

    require(
        torch.cuda.is_available(),
        "CUDA required for remaining features"
    )

    device = torch.device("cuda")

    tree163 = tree_of(SOURCE163)

    fields = [
        "full",
        "title_store",
        "features",
        "description"
    ]

    ns163 = {
        "np": np,
        "torch": torch,
        "F": F,
        "re": re,
        "html": html,
        "AutoModel": AutoModel,
        "AutoTokenizer": AutoTokenizer,
        "MODEL": MODEL_ROOT,
        "device": device,
        "BATCH": 32,
        "MAX_LENGTH": 128,
        "TOP": TOP,
        "fields": fields,
        "pids": pids,
        "catalog": catalog,
        "tokenizer": AutoTokenizer.from_pretrained(
            MODEL_ROOT / "query_encoder",
            local_files_only=True
        )
    }

    extract_functions(
        tree163,
        [
            "text",
            "get_model",
            "encode",
            "product_views",
            "review_texts"
        ],
        ns163
    )

    dense_names = extract_feature_names(
        tree163,
        ns163
    )

    require(
        len(dense_names) == 28,
        "Multi-view feature count mismatch"
    )

    multiview_cache = load(
        O / "multiview_dense_v163/product_embeddings.npz"
    )

    require(
        multiview_cache["fields"].tolist()
        == fields,
        "Multi-view fields mismatch"
    )

    require(
        int(
            multiview_cache["max_length"].item()
        ) == 128,
        "Multi-view token budget mismatch"
    )

    dense_product_cache_path = (
        OUT / "multiview_products.npz"
    )

    unique = np.unique(
        test_top
    )

    old_products = multiview_cache[
        "product_ids"
    ]

    old_lookup = {
        int(p): i
        for i, p in enumerate(
            old_products
        )
    }

    old_embeddings = multiview_cache[
        "embeddings"
    ]

    old_available = multiview_cache[
        "available"
    ]

    HIDDEN = old_embeddings.shape[-1]

    if dense_product_cache_path.exists():

        d = load(
            dense_product_cache_path
        )

        require(
            np.array_equal(
                d["product_ids"],
                unique
            ),
            "Product cache mapping mismatch"
        )

        require(
            d["fields"].tolist() == fields,
            "Product cache fields mismatch"
        )

        product_embeddings = d["embeddings"]
        product_available = d["available"]

    else:

        product_embeddings = np.zeros(
            (len(unique), 4, HIDDEN),
            dtype=np.float16
        )

        product_available = np.zeros(
            (len(unique), 4),
            dtype=bool
        )

        missing = []

        for i, pid in enumerate(unique):

            j = old_lookup.get(int(pid))

            if j is not None:

                product_embeddings[i] = (
                    old_embeddings[j]
                )

                product_available[i] = (
                    old_available[j]
                )

            else:

                missing.append(i)

        missing = np.asarray(
            missing,
            dtype=np.int32
        )

        print(json.dumps({
            "test_unique_products": len(unique),
            "reused_products": int(
                len(unique) - len(missing)
            ),
            "missing_products": len(missing)
        }))

        if len(missing):

            model = ns163["get_model"](
                "product_encoder"
            )

            views = [
                ns163["product_views"](
                    int(unique[i])
                )
                for i in missing
            ]

            full_cache = load(
                O / "large_scale_dense_v173"
                / "full_product_embeddings.npz"
            )

            require(
                np.array_equal(
                    full_cache["product_ids"],
                    np.arange(len(pids))
                ),
                "Full product mapping mismatch"
            )

            for field_index in range(4):

                active = [
                    j for j, row in enumerate(views)
                    if row[field_index]
                ]

                for start in range(
                    0, len(active), 512
                ):

                    selected = active[
                        start:start+512
                    ]

                    dest = missing[selected]

                    if field_index == 0:

                        values = full_cache[
                            "vectors"
                        ][unique[dest]]

                    else:

                        values = ns163["encode"](
                            model,
                            [
                                views[j][field_index]
                                for j in selected
                            ]
                        ).astype(np.float16)

                    product_embeddings[
                        dest, field_index
                    ] = values

                    product_available[
                        dest, field_index
                    ] = True

                print(
                    "Completed product field:",
                    fields[field_index],
                    flush=True
                )

            del model
            del full_cache

            torch.cuda.empty_cache()

        atomic_npz(
            dense_product_cache_path,
            product_ids=unique,
            fields=np.asarray(fields),
            embeddings=product_embeddings,
            available=product_available
        )

    require(
        product_embeddings.shape
        == (len(unique), 4, HIDDEN),
        "Product embedding shape mismatch"
    )

    require(
        np.isfinite(
            product_embeddings
        ).all(),
        "Invalid product embeddings"
    )

    dense_function = function_node(
        tree163,
        "build_features"
    )

    dense_loops = [
        node for node in dense_function.body
        if isinstance(node, ast.For)
        and ast.unparse(node.iter)
        == "range(n)"
    ]

    require(
        len(dense_loops) == 1,
        "Original multi-view loop not found"
    )

    dense_module = ast.Module(
        body=[
            copy.deepcopy(
                dense_loops[0]
            )
        ],
        type_ignores=[]
    )

    ast.fix_missing_locations(
        dense_module
    )

    dense_code = compile(
        dense_module,
        "<original_multiview_loop>",
        "exec"
    )

    def compute_multiview(
        candidates,
        vectors,
        offsets,
        embeddings,
        available,
        lookup
    ):

        namespace = {
            "np": np,
            "TOP": TOP,
            "n": len(candidates),
            "query_vectors": vectors,
            "offsets": offsets,
            "data": {
                "candidates": candidates
            },
            "product_embeddings": embeddings,
            "product_available": available,
            "lookup": lookup,
            "features": np.zeros(
                (
                    len(candidates),
                    TOP,
                    len(dense_names)
                ),
                dtype=np.float32
            )
        }

        exec(
            dense_code,
            namespace
        )

        return namespace["features"]

    dense_hold = load(
        O / "multiview_dense_v163/holdout_features.npz"
    )

    require(
        np.array_equal(
            dense_hold["candidates"],
            hold_top
        ),
        "Multi-view holdout candidate mismatch"
    )

    require(
        np.array_equal(
            dense_hold["groups"],
            hold["global_indices"]
        ),
        "Multi-view holdout group mismatch"
    )

    require(
        dense_hold["feature_names"].tolist()
        == dense_names,
        "Multi-view holdout schema mismatch"
    )

    def encode_queries(
        records,
        indices,
        model
    ):

        ns163["train"] = records

        rr = [
            ns163["review_texts"](
                int(i)
            )
            for i in indices
        ]

        counts = np.asarray([
            len(r) for r in rr
        ])

        flat = [
            r
            for row in rr
            for r in row
        ]

        vectors = ns163["encode"](
            model,
            flat
        )

        offsets = np.concatenate([
            [0],
            np.cumsum(counts)
        ])

        return vectors, offsets

    query_model = ns163["get_model"](
        "query_encoder"
    )

    hold_q, hold_offsets = (
        encode_queries(
            train,
            hold["global_indices"][probe],
            query_model
        )
    )

    actual = compute_multiview(
        hold_top[probe],
        hold_q,
        hold_offsets,
        old_embeddings,
        old_available,
        old_lookup
    )

    verify_features(
        actual,
        dense_hold["features"][probe],
        "V163 multiview",
        atol=3e-3,
        rtol=3e-3
    )

    query_cache = (
        OUT / "multiview_queries.npz"
    )

    if query_cache.exists():

        d = load(query_cache)

        require(
            np.array_equal(
                d["query_ids"],
                query_ids
            ),
            "Multi-view query mapping mismatch"
        )

        query_vectors = d["vectors"]
        query_offsets = d["offsets"]

    else:

        vector_bank = []

        counts = []

        for start in range(
            0, N, 512
        ):

            end = min(
                start + 512, N
            )

            vectors, offsets = (
                encode_queries(
                    test,
                    np.arange(start, end),
                    query_model
                )
            )

            vector_bank.append(
                vectors
            )

            counts.extend(
                np.diff(offsets)
                .tolist()
            )

            if (
                end % 2048 == 0
                or end == N
            ):

                print(json.dumps({
                    "stage": "multiview_query_encoding",
                    "completed": end,
                    "total": N
                }), flush=True)

        query_vectors = np.concatenate(
            vector_bank
        )

        query_offsets = np.concatenate([
            [0],
            np.cumsum(counts)
        ])

        atomic_npz(
            query_cache,
            query_ids=query_ids,
            vectors=query_vectors,
            offsets=query_offsets
        )

        del vector_bank

    del query_model

    torch.cuda.empty_cache()

    new_lookup = {
        int(p): i
        for i, p in enumerate(unique)
    }

    def dense_batch(rows):

        values = [
            query_vectors[
                query_offsets[i]:
                query_offsets[i+1]
            ]
            for i in rows
        ]

        offsets = np.concatenate([
            [0],
            np.cumsum([
                len(x) for x in values
            ])
        ])

        return compute_multiview(
            test_top[rows],
            np.concatenate(values),
            offsets,
            product_embeddings,
            product_available,
            new_lookup
        )

    multiview_test = run_cached(
        "multiview_features",
        test_top,
        dense_names,
        dense_batch,
        allow_nan=True,
        chunk=500
    )

    print("\n===== V178 BIDIRECTIONAL SETUP =====")

    tree153 = tree_of(SOURCE153)

    ns153 = {
        "np": np,
        "torch": torch,
        "F": F,
        "AutoTokenizer": AutoTokenizer,
        "AutoModel": AutoModel,
        "MODEL_ROOT": MODEL_ROOT,
        "MAX_LENGTH": 128,
        "BATCH": 8,
        "catalog_map": catalog,
        "product_ids": pids,
        "device": None,
        "tokenizer": None,
        "query_model": None,
        "product_model": None
    }

    extract_functions(
        tree153,
        [
            "flatten",
            "fields",
            "load_models",
            "encode",
            "bidirectional",
            "extract_query"
        ],
        ns153
    )

    late_names = extract_feature_names(
        tree153,
        ns153
    )

    require(
        len(late_names) == 23,
        "Late-interaction feature count mismatch"
    )

    ns153["field_cache"] = [
        ns153["fields"](i)
        for i in range(len(pids))
    ]

    late_hold = load(
        O / "bidirectional_alignment_v153"
        / "holdout_features.npz"
    )

    require(
        np.array_equal(
            late_hold["ids"],
            hold["ids"]
        ),
        "Late holdout candidate mismatch"
    )

    require(
        np.array_equal(
            late_hold["global_indices"],
            hold["global_indices"]
        ),
        "Late holdout query mismatch"
    )

    require(
        late_names
        == late_hold["feature_names"].tolist(),
        "Late feature schema mismatch"
    )

    late_path = OUT / "late_features.npz"

    if not late_path.exists():

        ns153["load_models"]()

        late_probe = probe[:8]

        actual = np.stack([
            ns153["extract_query"](
                hold["ids"][i],
                train[
                    int(
                        hold["global_indices"][i]
                    )
                ]["reviews"]
            )
            for i in late_probe
        ])

        verify_features(
            actual,
            late_hold["features"][late_probe],
            "V153 bidirectional",
            atol=2e-4,
            rtol=2e-4
        )

    def late_batch(rows):

        return np.stack([
            ns153["extract_query"](
                ids[i],
                test[int(i)]["reviews"]
            )
            for i in rows
        ])

    late_test = run_cached(
        "late_features",
        ids,
        late_names,
        late_batch,
        chunk=100
    )

    ns153["query_model"] = None
    ns153["product_model"] = None

    torch.cuda.empty_cache()

    print("\n===== V178 FULL STACKING =====")

    def zscore(x):

        x = np.asarray(
            x,
            dtype=np.float32
        )

        return (
            x - x.mean(
                axis=1,
                keepdims=True
            )
        ) / (
            x.std(
                axis=1,
                keepdims=True
            ) + 1e-8
        )

    def normalize_missing(x):

        finite = np.isfinite(x)

        count = finite.sum(
            axis=1,
            keepdims=True
        ).clip(min=1)

        mean = np.where(
            finite, x, 0
        ).sum(
            axis=1,
            keepdims=True
        ) / count

        diff = np.where(
            finite,
            x - mean,
            0
        )

        std = np.sqrt(
            (diff ** 2).sum(
                axis=1,
                keepdims=True
            ) / count
        )

        return np.where(
            finite,
            diff / (std + 1e-8),
            np.nan
        ).astype(np.float32)

    def logrank(x):

        order = np.argsort(
            -x,
            axis=1,
            kind="stable"
        )

        rank = np.argsort(
            order,
            axis=1,
            kind="stable"
        ) + 1

        return -np.log(
            rank.astype(np.float32)
        )

    def bank(
        lex3,
        lex18,
        initial,
        dense3,
        dense18
    ):

        return {
            "lexical_train_3000": lex3,
            "lexical_train_18000": lex18,
            "dense_initial": initial,
            "dense_train_3000": dense3,
            "dense_train_18000": dense18,
            "dense_delta_18k": dense18 - initial,
            "dense_delta_3k": dense3 - initial,
            "lexical_delta": lex18 - lex3
        }

    test_bank = bank(
        lex["train_3000_scores"],
        lex["train_18000_scores"],
        dense["initial_scores"],
        dense["train_3000_scores"],
        dense["train_18000_scores"]
    )

    hold_bank = bank(
        v172["train_3000_holdout_scores"],
        v172["train_18000_holdout_scores"],
        v173["initial_holdout_scores"],
        v173["train_3000_holdout_scores"],
        v173["train_18000_holdout_scores"]
    )

    names = meta[
        "feature_names"
    ].tolist()

    for name in test_bank:

        names.extend([
            name,
            name + "_z",
            name + "_logrank"
        ])

    for prefix, feature_names in [
        ("late", late_names),
        ("multiview", dense_names),
        ("bm25", bm25_names)
    ]:

        local = [
            f"{prefix}_{name}"
            for name in feature_names
        ]

        names.extend(local)

        names.extend([
            name + "_z"
            for name in local
        ])

    require(
        len(names) == 344,
        "Final feature count mismatch"
    )

    require(
        names
        == v176["feature_names"].tolist(),
        "V176 final schema mismatch"
    )

    def align_top50(
        values,
        order
    ):

        result = np.full(
            (
                len(values),
                100,
                values.shape[-1]
            ),
            np.nan,
            dtype=np.float32
        )

        result[
            np.arange(len(values))[:, None],
            order[:, :TOP]
        ] = values

        return result

    def stack_features(
        raw,
        score_bank,
        late,
        multi,
        bm25,
        order
    ):

        parts = [
            raw.astype(np.float32)
        ]

        for values in score_bank.values():

            parts.append(
                np.stack([
                    values,
                    zscore(values),
                    logrank(values)
                ], axis=2)
            )

        multi = align_top50(
            multi,
            order
        )

        bm25 = align_top50(
            bm25,
            order
        )

        for values in [
            late,
            multi,
            bm25
        ]:

            values = values.astype(
                np.float32
            )

            values[
                ~np.isfinite(values)
            ] = np.nan

            parts.extend([
                values,
                normalize_missing(values)
            ])

        X = np.concatenate(
            parts,
            axis=2
        ).astype(np.float32)

        X[
            ~np.isfinite(X)
        ] = np.nan

        require(
            X.shape[-1] == 344,
            "Final stack shape mismatch"
        )

        return X

    ranker = lgb.Booster(
        model_file=str(
            O / "supervised_stacking_v176"
            / "full_stacking.txt"
        )
    )

    require(
        ranker.num_feature() == 344,
        "Ranker feature mismatch"
    )

    def predict(X):

        return ranker.predict(
            X.reshape(-1, 344),
            num_threads=4
        ).reshape(
            X.shape[:2]
        ).astype(np.float32)

    print("\n===== V178 STACKING HOLDOUT REPLAY =====")

    Xh = stack_features(
        hold["features"],
        hold_bank,
        late_hold["features"],
        dense_hold["features"],
        bm25_hold["features"],
        hold_order
    )

    actual = predict(Xh)

    expected = v176[
        "full_stacking_scores"
    ]

    verify_features(
        actual,
        expected,
        "V176 full stacking scores",
        atol=1e-6,
        rtol=1e-6
    )

    order = np.argsort(
        -actual,
        axis=1,
        kind="stable"
    )

    ranked = np.take_along_axis(
        hold["ids"],
        order,
        axis=1
    )

    hold_r10 = float(
        (
            ranked[:, :10]
            == hold["gold"].reshape(-1, 1)
        ).any(axis=1).mean()
    )

    require(
        np.isclose(
            hold_r10,
            0.730
        ),
        "V176 direct Recall replay mismatch"
    )

    print(
        "V176 direct R10:",
        hold_r10
    )

    del Xh

    scores = np.full(
        ids.shape,
        np.nan,
        dtype=np.float32
    )

    print("\n===== V178 FINAL TEST INFERENCE =====")

    for start in range(
        0, N, CHUNK
    ):

        end = min(
            start + CHUNK,
            N
        )

        rows = np.arange(
            start, end
        )

        X = stack_features(
            F_base[rows],
            {
                name: values[rows]
                for name, values
                in test_bank.items()
            },
            late_test[rows],
            multiview_test[rows],
            bm25_test[rows],
            test_order[rows]
        )

        scores[rows] = predict(X)

        if (
            end % 2000 == 0
            or end == N
        ):

            print(json.dumps({
                "stage": "stacking",
                "completed": end,
                "total": N
            }), flush=True)

        del X

    require(
        np.isfinite(scores).all(),
        "Final nonfinite scores"
    )

    order = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )

    full_ranked = np.take_along_axis(
        ids,
        order,
        axis=1
    )

    atomic_npz(
        OUT / "test_results.npz",
        query_ids=query_ids,
        ids=ids,
        feature_names=np.asarray(names),
        full_stacking_scores=scores,
        full_stacking_ranked=full_ranked
    )

    submission_path = (
        OUT
        / "submission_v176_full_direct.csv"
    )

    submission = write_submission(
        submission_path,
        query_ids,
        pids,
        full_ranked[:, :10]
    )

    overlap = np.asarray([
        len(
            set(full_ranked[i, :10])
            & set(test_ranked[i, :10])
        )
        for i in range(N)
    ])

    report = {
        "test_queries": N,
        "feature_count": 344,
        "holdout_direct_R10": hold_r10,
        "holdout_score_replay": True,
        "bm25_shape": list(
            bm25_test.shape
        ),
        "multiview_shape": list(
            multiview_test.shape
        ),
        "late_shape": list(
            late_test.shape
        ),
        "mean_top10_overlap": float(
            overlap.mean()
        ),
        "changed_top10_sets": int(
            (overlap < 10).sum()
        ),
        "submission": submission,
        "submission_path": str(
            submission_path
        ),
        "new_training": False,
        "new_ce_inference": False,
        "elapsed_seconds": round(
            time.perf_counter() - START,
            2
        )
    }

    atomic_json(
        OUT / "summary.json",
        report
    )

    print("\n===== V178 FINAL STATUS =====")

    print(json.dumps(
        report,
        indent=2
    ))

print("\nSaved:", OUT)
print("No new model training.")
print("No new CE inference.")
print("No automatic Kaggle upload.")
