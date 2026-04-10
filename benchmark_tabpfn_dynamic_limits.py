#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Dynamic multi-GPU benchmark runner for TabPFN, following TabICL benchmark logic.

- Discovers *_train.csv / *_test.csv pairs under --root (same as TabICL runner).
- Dynamic scheduling (work stealing): N worker processes pull datasets from a shared queue.
- Each worker binds to one GPU via HIP_VISIBLE_DEVICES=<gpu_id> (ROCm) and also sets
  CUDA_VISIBLE_DEVICES=<gpu_id> (CUDA), then uses device "cuda:0".
- Writes per-worker CSVs, merges into one ALL CSV, and writes ONE global summary TXT.

Checkpoint handling (download-first):
- If --model-path is given, load local ckpt.
- Else, try to download the requested HF file via huggingface_hub first.
- If download fails, fall back to TabPFN's internal auto download (model_path="auto").

TabPFN limits to be aware of:
- v2.5 pretraining limits: 50k rows, 2k features, 10 classes (10 classes is NOT ignorable).
  You can pass --ignore-pretraining-limits to relax row/feature limits (but not class limit).
- CPU is only feasible for small datasets; for large datasets prefer GPU.

Example:
  python benchmark_tabpfn_dynamic.py \
    --root limix/tabzilla_csv \
    --out-dir results/tabpfn2_5/tabzilla_dynamic \
    --workers 8 \
    --checkpoint-version v2.5_default \
    --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.exceptions import UndefinedMetricWarning
import warnings

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# -----------------------------
# Helpers: dataset discovery
# -----------------------------

TABPFN_PRETRAIN_MAX_ROWS = 50_000
TABPFN_PRETRAIN_MAX_FEATURES = 2_000
TABPFN_PRETRAIN_MAX_CLASSES = 10

TARGET_CANDIDATES = [
    "target", "label", "class", "y",
    "TARGET", "Label", "Class", "Y",
]


def sanitize_dataset_id(train_path: Path) -> str:
    m = re.search(r"(OpenML-ID-\d+)", str(train_path))
    return m.group(1) if m else train_path.parent.name


def find_dataset_pairs(root: Path) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    for train_path in root.rglob("*_train.csv"):
        test_path = train_path.with_name(train_path.name.replace("_train.csv", "_test.csv"))
        if test_path.exists():
            pairs.append((train_path, test_path))
    return sorted(pairs, key=lambda x: str(x[0]))


def find_missing_test_datasets(root: Path) -> List[str]:
    missing: List[str] = []
    for train_path in root.rglob("*_train.csv"):
        test_path = train_path.with_name(train_path.name.replace("_train.csv", "_test.csv"))
        if not test_path.exists():
            missing.append(sanitize_dataset_id(train_path))
    return sorted(set(missing))


def infer_target_column(train_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    for c in TARGET_CANDIDATES:
        if c in train_df.columns:
            return c
    extra = [c for c in train_df.columns if c not in test_df.columns]
    if len(extra) == 1:
        return extra[0]
    return train_df.columns[-1]


def _normalize_local_ckpt_path(model_path: Optional[str]) -> Optional[str]:
    if not model_path:
        return None
    mp = Path(model_path).expanduser()
    try:
        mp = mp.resolve()
    except Exception:
        pass
    if not mp.exists():
        raise FileNotFoundError(f"Local checkpoint not found: {mp}")
    return str(mp)


def _default_all_out(out_dir: Path) -> Path:
    return out_dir / "tabpfn_results.ALL.csv"


def _default_summary_txt(out_dir: Path) -> Path:
    return out_dir / "tabpfn_results.summary.txt"


def _fmt_hms(seconds: float) -> str:
    """Format seconds -> H:MM:SS (rounded to nearest second)."""
    if seconds is None:
        return ""
    total = int(round(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h}:{m:02d}:{s:02d}"


# -----------------------------
# Checkpoint download (HF)
# -----------------------------

HF_REPO_ID = "Prior-Labs/tabpfn_2_5"
HF_FILENAMES = {
    # matches README's naming for 2.5 default classifier
    "v2.5_default": "tabpfn-v2.5-classifier-v2.5_default.ckpt",
    "v2.5_default-2": "tabpfn-v2.5-classifier-v2.5_default-2.ckpt",
    "v2.5_large-samples": "tabpfn-v2.5-classifier-v2.5_large-samples.ckpt",
    "v2.5_large-features-L": "tabpfn-v2.5-classifier-v2.5_large-features-L.ckpt",
    "v2.5_large-features-XL": "tabpfn-v2.5-classifier-v2.5_large-features-XL.ckpt",
}


def try_hf_download(
    repo_id: str,
    filename: str,
    cache_dir: Optional[str] = None,
) -> Optional[str]:
    """
    Try to download a single ckpt file from Hugging Face Hub.
    Returns local path if success, else None.
    """
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return None

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    try:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=cache_dir,
            token=token,
        )
        return path
    except Exception:
        return None


# -----------------------------
# Result schema
# -----------------------------

@dataclass
class ResultRow:
    dataset_id: str
    n_train: int
    n_test: int
    n_features: int
    n_classes: Optional[int]
    # Pretraining-limit checks (TabPFN v2.5)
    over_limit_rows: Optional[bool]
    over_limit_features: Optional[bool]
    over_limit_classes: Optional[bool]
    skip_reason: Optional[str]

    accuracy: Optional[float]
    f1_weighted: Optional[float]
    logloss: Optional[float]
    fit_seconds: float
    predict_seconds: float
    status: str
    error: Optional[str]


# -----------------------------
# Core evaluation (reuses one clf per worker)
# -----------------------------

def run_one_dataset_with_clf(
    clf,
    train_csv: Path,
    test_csv: Path,
) -> ResultRow:
    dataset_id = sanitize_dataset_id(train_csv)

    try:
        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)

        target_col = infer_target_column(train_df, test_df)

        X_train = train_df.drop(columns=[target_col])
        y_train = train_df[target_col]

        # ---- TabPFN pretraining-limit checks (v2.5) ----
        n_train = int(len(X_train))
        n_features = int(X_train.shape[1])
        n_classes = int(pd.Series(y_train).nunique())

        over_rows = n_train > TABPFN_PRETRAIN_MAX_ROWS
        over_feats = n_features > TABPFN_PRETRAIN_MAX_FEATURES
        over_classes = n_classes > TABPFN_PRETRAIN_MAX_CLASSES

        # Classes limit is hard and cannot be ignored.
        if over_classes:
            return ResultRow(
                dataset_id=dataset_id,
                n_train=n_train,
                n_test=int(len(test_df)),
                n_features=n_features,
                n_classes=n_classes,
            over_limit_rows=bool(len(X_train) > TABPFN_PRETRAIN_MAX_ROWS),
            over_limit_features=bool(X_train.shape[1] > TABPFN_PRETRAIN_MAX_FEATURES),
            over_limit_classes=bool((n_classes or 0) > TABPFN_PRETRAIN_MAX_CLASSES),
            skip_reason=None,
                over_limit_rows=over_rows,
                over_limit_features=over_feats,
                over_limit_classes=over_classes,
                skip_reason=f"n_classes>{TABPFN_PRETRAIN_MAX_CLASSES}",
                accuracy=None,
                f1_weighted=None,
                logloss=None,
                fit_seconds=0.0,
                predict_seconds=0.0,
                status="skip",
                error=None,
            )

        # Rows/features can be ignored only if ignore_pretraining_limits=True on classifier.
        if (over_rows or over_feats) and not getattr(clf, "ignore_pretraining_limits", False):
            reason_parts = []
            if over_rows:
                reason_parts.append(f"n_train>{TABPFN_PRETRAIN_MAX_ROWS}")
            if over_feats:
                reason_parts.append(f"n_features>{TABPFN_PRETRAIN_MAX_FEATURES}")
            return ResultRow(
                dataset_id=dataset_id,
                n_train=n_train,
                n_test=int(len(test_df)),
                n_features=n_features,
                n_classes=n_classes,
            over_limit_rows=bool(len(X_train) > TABPFN_PRETRAIN_MAX_ROWS),
            over_limit_features=bool(X_train.shape[1] > TABPFN_PRETRAIN_MAX_FEATURES),
            over_limit_classes=bool((n_classes or 0) > TABPFN_PRETRAIN_MAX_CLASSES),
            skip_reason=None,
                over_limit_rows=over_rows,
                over_limit_features=over_feats,
                over_limit_classes=over_classes,
                skip_reason=" & ".join(reason_parts),
                accuracy=None,
                f1_weighted=None,
                logloss=None,
                fit_seconds=0.0,
                predict_seconds=0.0,
                status="skip",
                error=None,
            )

        if target_col in test_df.columns:
            X_test = test_df.drop(columns=[target_col])
            y_test = test_df[target_col]
        else:
            X_test = test_df
            y_test = None

        t0 = time.time()
        clf.fit(X_train, y_train)
        fit_s = time.time() - t0

        # Avoid duplicate inference: use predict_proba once if y_test exists.
        t1 = time.time()
        if y_test is not None:
            try:
                proba = clf.predict_proba(X_test)
                y_pred = clf.classes_[np.argmax(proba, axis=1)]
                ll = log_loss(y_test, proba, labels=clf.classes_)
            except Exception:
                y_pred = clf.predict(X_test)
                proba = None
                ll = None
        else:
            y_pred = clf.predict(X_test)
            proba = None
            ll = None
        pred_s = time.time() - t1

        if y_test is not None:
            acc = accuracy_score(y_test, y_pred)
            f1w = f1_score(y_test, y_pred, average="weighted")
            n_classes = getattr(clf, "n_classes_", None)
        else:
            acc = f1w = None
            n_classes = int(pd.Series(y_train).nunique())

        return ResultRow(
            dataset_id=dataset_id,
            n_train=int(len(X_train)),
            n_test=int(len(X_test)),
            n_features=int(X_train.shape[1]),
            n_classes=n_classes,
            over_limit_rows=bool(len(X_train) > TABPFN_PRETRAIN_MAX_ROWS),
            over_limit_features=bool(X_train.shape[1] > TABPFN_PRETRAIN_MAX_FEATURES),
            over_limit_classes=bool((n_classes or 0) > TABPFN_PRETRAIN_MAX_CLASSES),
            skip_reason=None,
            accuracy=float(acc) if acc is not None else None,
            f1_weighted=float(f1w) if f1w is not None else None,
            logloss=float(ll) if ll is not None else None,
            fit_seconds=float(fit_s),
            predict_seconds=float(pred_s),
            status="ok",
            error=None,
        )

    except Exception as e:
        return ResultRow(
            dataset_id=dataset_id,
            n_train=0,
            n_test=0,
            n_features=0,
            n_classes=None,
            over_limit_rows=None,
            over_limit_features=None,
            over_limit_classes=None,
            skip_reason=None,
            accuracy=None,
            f1_weighted=None,
            logloss=None,
            fit_seconds=0.0,
            predict_seconds=0.0,
            status="fail",
            error=f"{type(e).__name__}: {e}",
        )


# -----------------------------
# Worker process (dynamic queue)
# -----------------------------

def worker_main(
    worker_id: int,
    gpu_id: int,
    task_queue,
    out_csv: str,
    clf_kwargs: Dict,
    verbose: bool,
):
    """
    Each worker:
    - bind to one GPU
    - create TabPFNClassifier once
    - pull tasks until sentinel None
    - write its own CSV at the end
    """
    try:
        # Bind GPU (ROCm + CUDA)
        os.environ["HIP_VISIBLE_DEVICES"] = str(gpu_id)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        # Reduce CPU contention
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")

        # Import inside worker after setting *_VISIBLE_DEVICES
        from tabpfn import TabPFNClassifier  # noqa

        # In each worker, "cuda:0" refers to the one visible GPU (if available)
        if not clf_kwargs.get("device"):
            clf_kwargs["device"] = "cuda:0"

        clf = TabPFNClassifier(**clf_kwargs)

        rows: List[ResultRow] = []
        while True:
            item = task_queue.get()
            if item is None:
                break

            train_csv, test_csv = item
            row = run_one_dataset_with_clf(clf, Path(train_csv), Path(test_csv))
            rows.append(row)

            if verbose:
                print(f"[worker {worker_id} | gpu {gpu_id}] [{row.status}] {row.dataset_id} acc={row.accuracy}")

        df = pd.DataFrame([asdict(r) for r in rows])
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)

    except Exception:
        # If a worker crashes, write a marker row for debugging
        err = traceback.format_exc()
        crash_df = pd.DataFrame([{
            "dataset_id": f"__WORKER_CRASH__{worker_id}",
            "n_train": 0,
            "n_test": 0,
            "n_features": 0,
            "n_classes": None,
            "over_limit_rows": None,
            "over_limit_features": None,
            "over_limit_classes": None,
            "skip_reason": None,
            "accuracy": None,
            "f1_weighted": None,
            "logloss": None,
            "fit_seconds": 0.0,
            "predict_seconds": 0.0,
            "status": "fail",
            "error": err,
        }])
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        crash_df.to_csv(out_csv, index=False)
        if verbose:
            print(f"[worker {worker_id}] CRASHED:\n{err}")


# -----------------------------
# Summary writer
# -----------------------------

def write_summary_txt(
    out_txt: Path,
    root: Path,
    discovered_pairs: int,
    processed_pairs: int,
    missing_test_ids: List[str],
    failed_ids: List[str],
    skipped_ids: List[str],
    skipped_over_classes: List[str],
    skipped_over_rows: List[str],
    skipped_over_features: List[str],
    avg_acc: Optional[float],
    topn_avgs: Dict[int, float],
    wall_seconds: Optional[float] = None,
    started_at: Optional[str] = None,
    finished_at: Optional[str] = None,
    extra_meta: Optional[Dict] = None,
):
    lines: List[str] = []
    lines.append(f"root: {root}")
    lines.append(f"discovered_pairs: {discovered_pairs}")
    lines.append(f"processed_pairs: {processed_pairs}")

    # ---- timing ----
    if started_at is not None:
        lines.append(f"started_at: {started_at}")
    if finished_at is not None:
        lines.append(f"finished_at: {finished_at}")
    if wall_seconds is not None:
        lines.append(f"wall_seconds: {wall_seconds:.3f}")
        lines.append(f"wall_time_hms: {_fmt_hms(wall_seconds)}")

    lines.append(f"missing_test_count: {len(missing_test_ids)}")
    if missing_test_ids:
        lines.append("missing_test_datasets: " + ", ".join(missing_test_ids))
    else:
        lines.append("missing_test_datasets: (none)")

    lines.append(f"failed_count: {len(failed_ids)}")
    if failed_ids:
        lines.append("failed_datasets: " + ", ".join(failed_ids))
    else:
        lines.append("failed_datasets: (none)")

    # ---- skipped due to TabPFN limits ----
    lines.append(f"skipped_count: {len(skipped_ids)}")
    if skipped_ids:
        lines.append("skipped_datasets: " + ", ".join(skipped_ids))
    else:
        lines.append("skipped_datasets: (none)")

    lines.append(f"skipped_over_classes_count: {len(skipped_over_classes)}")
    if skipped_over_classes:
        lines.append("skipped_over_classes: " + ", ".join(skipped_over_classes))
    else:
        lines.append("skipped_over_classes: (none)")

    lines.append(f"skipped_over_rows_count: {len(skipped_over_rows)}")
    if skipped_over_rows:
        lines.append("skipped_over_rows: " + ", ".join(skipped_over_rows))
    else:
        lines.append("skipped_over_rows: (none)")

    lines.append(f"skipped_over_features_count: {len(skipped_over_features)}")
    if skipped_over_features:
        lines.append("skipped_over_features: " + ", ".join(skipped_over_features))
    else:
        lines.append("skipped_over_features: (none)")

    if avg_acc is None:
        lines.append("avg_accuracy_ok: (none)")
    else:
        lines.append(f"avg_accuracy_ok: {avg_acc:.6f}")

    # Top-N by highest accuracy (only if enough OK results exist)
    for n in (27, 63, 154):
        if n in topn_avgs:
            lines.append(f"avg_accuracy_ok_top_{n}: {topn_avgs[n]:.6f}")

    if extra_meta:
        lines.append("meta_json: " + json.dumps(extra_meta, ensure_ascii=False))

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--root", required=True, help="Root folder containing *_train.csv and *_test.csv")
    ap.add_argument("--out-dir", required=True, help="Output directory for per-worker CSVs and merged results")
    ap.add_argument("--all-out", default=None, help="Path to merged ALL CSV (default: <out-dir>/tabpfn_results.ALL.csv)")
    ap.add_argument("--summary-txt", default=None, help="Path to ONE global summary txt (default: <out-dir>/tabpfn_results.summary.txt)")
    ap.add_argument("--workers", type=int, default=1, help="Number of worker processes (usually #GPUs)")
    ap.add_argument("--gpus", default=None, help="Comma-separated GPU ids to use (default: 0..workers-1)")

    # --- checkpoint selection ---
    ap.add_argument(
        "--checkpoint-version",
        type=str,
        default="v2.5_default",
        choices=sorted(HF_FILENAMES.keys()),
        help="Choose TabPFN pretrained checkpoint filename (HF repo Prior-Labs/tabpfn_2_5).",
    )
    ap.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to local TabPFN checkpoint (.ckpt). If provided, uses local file and will NOT auto-download.",
    )
    ap.add_argument(
        "--hf-cache-dir",
        type=str,
        default=None,
        help="Optional cache_dir for huggingface_hub downloads (if not set, uses default HF cache).",
    )

    # --- TabPFN params (subset) ---
    ap.add_argument("--device", default="cuda:0", help='Device string in workers (recommend: "cuda:0")')
    ap.add_argument("--n-estimators", type=int, default=8)
    ap.add_argument("--softmax-temp", type=float, default=0.9)
    ap.add_argument("--fit-mode", type=str, default="fit_preprocessors",
                    choices=["low_memory", "fit_preprocessors", "fit_with_cache", "batched"])
    ap.add_argument("--inference-precision", type=str, default="auto",
                    help='torch dtype like "float32" / "float16" / "bfloat16", or "auto"/"autocast"')
    ap.add_argument("--ignore-pretraining-limits", action="store_true",
                    help="Relax TabPFN pretraining limits for rows/features (NOT for #classes).")
    ap.add_argument("--n-preprocessing-jobs", type=int, default=1)
    ap.add_argument("--random-state", type=int, default=42)
    ap.add_argument("--verbose", action="store_true")

    args = ap.parse_args()

    # ---- whole-run timing start ----
    run_start_ts = time.time()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(run_start_ts))

    # Reduce CPU contention (good default for multi-proc)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_out = Path(args.all_out) if args.all_out else _default_all_out(out_dir)
    summary_txt = Path(args.summary_txt) if args.summary_txt else _default_summary_txt(out_dir)

    root = Path(args.root)
    missing_test_ids = find_missing_test_datasets(root)
    pairs = find_dataset_pairs(root)
    discovered_pairs = len(pairs)

    if discovered_pairs == 0:
        empty_df = pd.DataFrame(columns=[f.name for f in ResultRow.__dataclass_fields__.values()])
        all_out.parent.mkdir(parents=True, exist_ok=True)
        empty_df.to_csv(all_out, index=False)

        run_end_ts = time.time()
        finished_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(run_end_ts))
        wall_seconds = run_end_ts - run_start_ts

        write_summary_txt(
            out_txt=summary_txt,
            root=root,
            discovered_pairs=0,
            processed_pairs=0,
            missing_test_ids=missing_test_ids,
            failed_ids=[],
            skipped_ids=[],
            skipped_over_classes=[],
            skipped_over_rows=[],
            skipped_over_features=[],
            avg_acc=None,
            topn_avgs={},
            wall_seconds=wall_seconds,
            started_at=started_at,
            finished_at=finished_at,
            extra_meta={"note": "No dataset pairs found"},
        )
        print("No dataset pairs found. Wrote empty outputs.")
        return

    workers = int(args.workers)
    if workers < 1:
        raise ValueError("--workers must be >= 1")

    if args.gpus:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip() != ""]
        if len(gpu_ids) != workers:
            raise ValueError(f"--gpus must list exactly {workers} ids, got {len(gpu_ids)}")
    else:
        gpu_ids = list(range(workers))

    # --- resolve checkpoint path (download-first) ---
    local_model_path = _normalize_local_ckpt_path(args.model_path)
    used_model_path = local_model_path
    download_attempted = False

    if used_model_path is None:
        download_attempted = True
        filename = HF_FILENAMES[args.checkpoint_version]
        used_model_path = try_hf_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            cache_dir=args.hf_cache_dir,
        )
        # If HF download didn't work, fall back to TabPFN internal "auto"
        if used_model_path is None:
            used_model_path = "auto"

    # --- inference_precision parsing ---
    inference_precision = args.inference_precision
    # Let tabpfn parse string for "auto"/"autocast"; for explicit dtypes we map.
    if inference_precision.lower() in ("auto", "autocast"):
        ip = inference_precision.lower()
    else:
        # Map common dtype strings
        dtype_map = {
            "float32": "float32",
            "fp32": "float32",
            "float16": "float16",
            "fp16": "float16",
            "bfloat16": "bfloat16",
            "bf16": "bfloat16",
            "float64": "float64",
            "fp64": "float64",
        }
        key = inference_precision.lower()
        ip = dtype_map.get(key, inference_precision)

    clf_kwargs: Dict = dict(
        n_estimators=args.n_estimators,
        softmax_temperature=args.softmax_temp,
        model_path=used_model_path,
        device=args.device,
        ignore_pretraining_limits=bool(args.ignore_pretraining_limits),
        inference_precision=ip,
        fit_mode=args.fit_mode,
        random_state=args.random_state,
        n_preprocessing_jobs=args.n_preprocessing_jobs,
    )

    # --- multiprocessing setup ---
    import multiprocessing as mp

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    task_queue: mp.Queue = mp.Queue()  # unbounded

    # Enqueue all tasks
    for train_csv, test_csv in pairs:
        task_queue.put((str(train_csv), str(test_csv)))

    # Sentinels
    for _ in range(workers):
        task_queue.put(None)

    # Start workers
    procs: List[mp.Process] = []
    worker_csv_paths: List[Path] = []
    for wid in range(workers):
        w_csv = out_dir / f"worker_{wid}.csv"
        worker_csv_paths.append(w_csv)
        p = mp.Process(
            target=worker_main,
            args=(wid, gpu_ids[wid], task_queue, str(w_csv), dict(clf_kwargs), args.verbose),
            daemon=False,
        )
        p.start()
        procs.append(p)

    # Wait
    for p in procs:
        p.join()

    # Merge per-worker CSVs
    dfs: List[pd.DataFrame] = []
    for w_csv in worker_csv_paths:
        if w_csv.exists():
            try:
                dfs.append(pd.read_csv(w_csv))
            except Exception:
                continue

    if dfs:
        all_df = pd.concat(dfs, ignore_index=True)
    else:
        all_df = pd.DataFrame(columns=[f.name for f in ResultRow.__dataclass_fields__.values()])

    all_out.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(all_out, index=False)

    # Compute summary
    processed_pairs = int(len(all_df))  # attempted rows (ok + fail)

    if len(all_df):
        ok_df = all_df[(all_df["status"] == "ok") & all_df["accuracy"].notna()].copy()
    else:
        ok_df = pd.DataFrame(columns=["accuracy", "status", "dataset_id"])

    avg_acc = float(ok_df["accuracy"].mean()) if len(ok_df) > 0 else None

    # Top-N averages by highest accuracy
    cutoffs = (27, 63, 154)
    topn_avgs: Dict[int, float] = {}
    if len(ok_df) > 0:
        ok_sorted = ok_df.sort_values("accuracy", ascending=False, kind="mergesort")
        ok_count = len(ok_sorted)
        for n in cutoffs:
            if ok_count >= n:
                topn_avgs[n] = float(ok_sorted.head(n)["accuracy"].mean())

    failed_ids: List[str] = []
    if len(all_df):
        failed_ids = (
            all_df.loc[all_df["status"] == "fail", "dataset_id"]
            .dropna()
            .astype(str)
            .tolist()
        )
        failed_ids = sorted(set(failed_ids))

    # ---- timing end ----
    run_end_ts = time.time()
    finished_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(run_end_ts))
    wall_seconds = run_end_ts - run_start_ts

    extra_meta = {
        "checkpoint_version": args.checkpoint_version,
        "hf_repo_id": HF_REPO_ID,
        "hf_filename": HF_FILENAMES[args.checkpoint_version],
        "download_attempted": bool(download_attempted),
        "used_model_path": used_model_path,
    }

    write_summary_txt(
        out_txt=summary_txt,
        root=root,
        discovered_pairs=discovered_pairs,
        processed_pairs=processed_pairs,
        missing_test_ids=missing_test_ids,
        failed_ids=failed_ids,
        skipped_ids=skipped_ids,
        skipped_over_classes=skipped_over_classes,
        skipped_over_rows=skipped_over_rows,
        skipped_over_features=skipped_over_features,
        avg_acc=avg_acc,
        topn_avgs=topn_avgs,
        wall_seconds=wall_seconds,
        started_at=started_at,
        finished_at=finished_at,
        extra_meta=extra_meta,
    )

    # Print config for reproducibility
    print("\nSaved per-worker CSVs to:", str(out_dir))
    print("Saved merged ALL CSV to:", str(all_out))
    print("Saved summary TXT to:", str(summary_txt))
    print(f"\nTotal wall time: {wall_seconds:.3f}s ({_fmt_hms(wall_seconds)})")
    print("\nTabPFN kwargs:")
    print(json.dumps(clf_kwargs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
