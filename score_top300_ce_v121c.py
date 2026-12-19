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
import argparse
import json
import sys
import numpy as np

HELPER = Path("complete_top100_ce_v121c.py")
OUTPUT = Path("outputs/independent_ce_v121c_top300")

TRAIN_CACHE = Path("outputs/independent_ranking_v120/tune_top300_ce_ready.npz")
HOLDOUT_CACHE = Path("outputs/independent_ranker_v120d/holdout_top300_ce_ready.npz")


def load_ce_model():
    if not HELPER.exists():
        raise FileNotFoundError(f"모델 helper를 찾을 수 없습니다: {HELPER.resolve()}")

    source = HELPER.read_text(encoding="utf-8-sig")
    if "specs=[" not in source:
        raise ValueError("helper에서 specs=[ 경계를 찾지 못했습니다.")

    prefix = source.split("specs=[", 1)[0]
    namespace = {
        "__name__": "__main__",
        "__file__": str(HELPER.resolve()),
    }

    original_argv = sys.argv[:]
    try:
        sys.argv = [str(HELPER.resolve())]
        exec(compile(prefix, str(HELPER.resolve()), "exec"), namespace)
    finally:
        sys.argv = original_argv

    required = ("score_candidates", "model", "torch", "np", "vi", "vg", "tune", "hold", "rows", "mp")
    missing = [key for key in required if key not in namespace]
    if missing:
        raise RuntimeError(f"CE helper에서 필요한 객체를 찾지 못했습니다: {missing}")

    return namespace


def load_cache(path, expected_indices, namespace):
    if not path.exists():
        raise FileNotFoundError(f"CE 캐시 파일을 찾을 수 없습니다: {path.resolve()}")

    with np.load(path, allow_pickle=False) as z:
        data = {key: z[key].copy() for key in z.files}

    needed = ("indices", "global_indices", "gold", "ids", "mask",
              "retrieval_scores", "ce_scores")
    missing = [key for key in needed if key not in data]
    if missing:
        raise ValueError(f"{path}에 필요한 배열이 없습니다: {missing}")

    ids = data["ids"]
    mask = data["mask"].astype(bool)
    scores = data["ce_scores"].astype(np.float32)
    retrieval = data["retrieval_scores"].astype(np.float32)
    indices = data["indices"]
    global_indices = data["global_indices"]
    gold = data["gold"]

    if ids.shape != (1000, 300):
        raise ValueError(f"{path}: 후보 배열 크기가 예상과 다릅니다: {ids.shape}")
    if not np.array_equal(mask, ids >= 0):
        raise ValueError(f"{path}: mask와 ids가 일치하지 않습니다.")
    if not np.array_equal(expected_indices, indices):
        raise ValueError(f"{path}: tune/holdout query 인덱스가 맞지 않습니다.")
    if not np.array_equal(namespace["vi"][indices], global_indices):
        raise ValueError(f"{path}: global_indices가 원본 질의와 맞지 않습니다.")
    if not np.array_equal(namespace["vg"][indices], gold):
        raise ValueError(f"{path}: gold가 원본 질의와 맞지 않습니다.")

    expected_gold = np.asarray(
        [namespace["mp"][namespace["rows"][int(i)]["item_id"]] for i in global_indices]
    )
    if not np.array_equal(expected_gold, gold):
        raise ValueError(f"{path}: gold product ID 검증에 실패했습니다.")

    return {
        "indices": indices,
        "global_indices": global_indices,
        "gold": gold,
        "ids": ids,
        "mask": mask,
        "retrieval_scores": retrieval,
        "ce_scores": scores,
    }


def validate_existing_scores(label, data, namespace):
    valid = data["mask"] & np.isfinite(data["ce_scores"])
    cached_count = int(valid.sum())
    pending_count = int((data["mask"] & ~np.isfinite(data["ce_scores"])).sum())

    print(f"\n[{label}] cached={cached_count:,}, pending={pending_count:,}")

    errors = []
    sample_rows = np.linspace(
        0, len(data["global_indices"]) - 1, num=8, dtype=int
    )

    for i in sample_rows:
        candidates = np.flatnonzero(valid[i])[:6]
        if not len(candidates):
            continue

        actual = namespace["score_candidates"](
            int(data["global_indices"][i]),
            data["ids"][i, candidates],
        )
        actual = np.asarray(actual, dtype=np.float32).reshape(-1)
        expected = data["ce_scores"][i, candidates]

        if len(actual) != len(expected):
            raise ValueError(f"{label}: cache 검증 점수 개수가 맞지 않습니다.")

        errors.extend(np.abs(actual - expected).tolist())

    max_error = max(errors, default=0.0)
    print(f"[{label}] cache max error={max_error:.8f}")

    if not errors:
        raise ValueError(f"{label}: 비교할 기존 CE 점수가 없어 검증할 수 없습니다.")
    if max_error > 1e-4:
        raise ValueError(
            f"{label}: CE 모델 점수가 기존 캐시와 다릅니다. "
            "누락 점수 계산을 중단합니다."
        )

    return pending_count, max_error


def score_split(label, source_path, expected_indices, limit, namespace):
    data = load_cache(source_path, expected_indices, namespace)
    pending_count, max_error = validate_existing_scores(label, data, namespace)

    part_dir = OUTPUT / f"{label}_parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    pending = data["mask"] & ~np.isfinite(data["ce_scores"])
    rows_to_score = np.flatnonzero(pending.any(axis=1))
    selected_rows = rows_to_score[:limit]

    score_fn = namespace["score_candidates"]

    for i in selected_rows:
        cols = np.flatnonzero(pending[i])
        part_path = part_dir / f"query_{i:04d}.npz"

        reused = False
        if part_path.exists():
            with np.load(part_path, allow_pickle=False) as saved:
                same_query = int(saved["global_index"]) == int(data["global_indices"][i])
                same_ids = np.array_equal(saved["candidate_ids"], data["ids"][i, cols])
                if same_query and same_ids:
                    values = saved["scores"].astype(np.float32)
                    reused = True

        if not reused:
            values = np.asarray(
                score_fn(int(data["global_indices"][i]), data["ids"][i, cols]),
                dtype=np.float32,
            ).reshape(-1)

            if len(values) != len(cols) or not np.isfinite(values).all():
                raise ValueError(f"{label}: query row {i}에서 CE 점수가 유효하지 않습니다.")

            temp_path = part_path.with_name(part_path.stem + ".tmp.npz")
            np.savez_compressed(
                temp_path,
                global_index=np.asarray(data["global_indices"][i]),
                candidate_ids=data["ids"][i, cols],
                scores=values,
            )
            temp_path.replace(part_path)

        if len(values) != len(cols):
            raise ValueError(f"{label}: 저장된 점수 개수가 후보 수와 맞지 않습니다.")

        data["ce_scores"][i, cols] = values
        print(
            f"{label}: query row {i + 1}/1000, "
            f"scored {len(cols)} candidates"
            + (" (resumed)" if reused else "")
        )

    if len(selected_rows) < len(rows_to_score):
        print(
            f"{label}: smoke 완료. {len(selected_rows)}/{len(rows_to_score)}개 "
            "누락 query row 처리."
        )
        return False, pending_count, max_error

    remaining = data["mask"] & ~np.isfinite(data["ce_scores"])
    if remaining.any():
        raise ValueError(f"{label}: 아직 CE 점수가 비어 있는 후보가 있습니다.")

    output_path = OUTPUT / f"{label}_top300.npz"
    np.savez_compressed(
        output_path,
        indices=data["indices"],
        global_indices=data["global_indices"],
        gold=data["gold"],
        ids=data["ids"],
        mask=data["mask"],
        retrieval_scores=data["retrieval_scores"],
        ce_scores=data["ce_scores"],
        cached=data["mask"].copy(),
        pending=np.zeros_like(data["mask"], dtype=bool),
    )

    print(f"{label}: 완료 → {output_path}")
    return True, pending_count, max_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all",
        action="store_true",
        help="누락 CE 점수를 tune과 holdout 전체에서 계산합니다.",
    )
    parser.add_argument(
        "--limit-queries",
        type=int,
        default=2,
        help="기본 smoke에서 split마다 처리할 누락 query 수입니다.",
    )
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    namespace = load_ce_model()
    torch = namespace["torch"]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 사용할 수 없습니다.")

    print("GPU:", torch.cuda.get_device_name(0))
    namespace["model"].eval()

    limit = 10**9 if args.all else max(1, args.limit_queries)
    results = {}

    splits = (
        ("tune", TRAIN_CACHE, namespace["tune"]),
        ("holdout", HOLDOUT_CACHE, namespace["hold"]),
    )

    all_complete = True
    for label, path, expected_indices in splits:
        complete, pending_count, max_error = score_split(
            label, path, expected_indices, limit, namespace
        )
        results[label] = {
            "complete": complete,
            "original_pending": pending_count,
            "cache_max_error": max_error,
        }
        all_complete &= complete

    (OUTPUT / "summary.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    if args.all:
        if not all_complete:
            raise RuntimeError("전체 CE 점수 계산이 완료되지 않았습니다.")
        print("\nTUNE/HOLDOUT TOP-300 CE CACHE COMPLETE")
    else:
        print("\nSmoke 완료. 오류가 없으면 다음 명령으로 전체 계산을 이어가세요:")
        print("py .\\score_top300_ce_v121c.py --all")


if __name__ == "__main__":
    main()