#!/usr/bin/env python3
"""
Create and monitor a Machine State inference job.

Classifies the held-out SWaT eval files with a checkpoint produced by
3_fine_tune/create_fine_tune_job.py. Every run uses one — the classifier is built
by the fine-tuning job, never inside the batch job:

    --method head (default)  the trained Omega head (data/checkpoint_id.txt)
    --method knn             KNN vectors stored from the train split
                             (data/knn_checkpoint_id.txt)
    --baseline               KNN vectors stored from the small nshot split
                             (data/baseline_checkpoint_id.txt)

Usage:
    python 4_inference/create_inference_job.py [--method head|knn] [checkpoint_id]
    python 4_inference/create_inference_job.py --baseline

If checkpoint_id is omitted, it is read from the method's data/ file above.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402  (shared 2.0 client: base URL, auth, pagination)

DATA_DIR = str(atai.DATA_DIR)

OMEGA_15_BASE_MODEL_PATH = atai.env(
    "OMEGA_15_BASE_MODEL_PATH",
    # Shared marketplace depot — resolves across dev/stage/prod (matches the pipeline default).
    "s3://atai-marketplace-model-depot/omega/1.5/model.pt",
)

POLL_INTERVAL_SEC = 5
TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED", "CANCELED"}


import glob

SUBSET_DIR = str(atai.SUBSET_DIR)
CLASSES = ("normal", "attack")

# Optional suffix on file_ids — must match FILE_SUFFIX used at upload time.
FILE_SUFFIX = atai.env("FILE_SUFFIX", "")

# Eval inference step (1 = densest, ~150k windows ≈ 25 min; raise to speed up).
EVAL_STEP = int(atai.env("EVAL_STEP", "1"))


def finetune_window() -> int:
    """Window the fine-tuned head was trained at (recorded by 3_fine_tune).
    Inference must reuse it, or the head gets embeddings it was not trained on."""
    path = os.path.join(DATA_DIR, "finetune_window.txt")
    if os.path.exists(path):
        with open(path) as f:
            return int(f.read().strip())
    return 32


def get_data_columns() -> list:
    sample = sorted(glob.glob(os.path.join(SUBSET_DIR, "swat_*_nshot_0.csv")))[0]
    with open(sample) as f:
        header = next(csv.reader(f))
    return [c for c in header if c != "timestamp"]


def split_files(split: str, with_metadata: bool) -> list:
    files = []
    for cls in CLASSES:
        for path in sorted(glob.glob(os.path.join(SUBSET_DIR, f"swat_{cls}_{split}_*.csv"))):
            stem = os.path.basename(path)[:-len(".csv")]
            file_id = f"{stem}{FILE_SUFFIX}.csv"
            files.append({"file_id": file_id, "metadata": {"class": cls}} if with_metadata
                         else {"file_id": file_id})
    if not files:
        raise SystemExit(f"No swat_*_{split}_*.csv in {SUBSET_DIR}. Run 1_prepare_data/make_subset.py first.")
    return files


# worker.n_shots is still a REQUIRED input of the pipeline, but the worker ignores
# it when a checkpoint is attached (always, here). The eval set is what's scored.
N_SHOT_FILES = split_files("nshot", with_metadata=True)
INFERENCE_FILES = split_files("eval", with_metadata=False)


def make_payload(checkpoint_id: str | None, method: str) -> dict:
    # The worker rebuilds the classifier from the checkpoint — trained head or
    # stored KNN vectors — and takes window_size/data_columns/KNN params from the
    # checkpoint's metadata, so classifier_config below is not used. Same encoder,
    # same eval set throughout — only the checkpoint differs.
    inputs = {
        "worker.inference": INFERENCE_FILES,
        "worker.n_shots": N_SHOT_FILES,
    }
    inputs["worker.fine_tune_checkpoint"] = [
        {"kind": "checkpoint", "checkpoint_id": checkpoint_id, "metadata": {}}
    ]

    cfg = atai.knn_config()
    window = finetune_window() if method == "head" else cfg["window_size"]
    knn = {k: cfg[k] for k in ("n_neighbors", "metric", "weights")}
    name = {"head": "swat-machine-state-fine-tuned", "knn": "swat-machine-state-knn",
            "baseline": "swat-machine-state-baseline"}[method]
    payload = {
        "name": name,
        "pipeline_type": "batch",
        "pipeline_key": "machine-state-classification",
        "inputs": inputs,
        "parameters": {
            "worker": {
                "parallelism": 1,
                "config": {
                    "model_type": "omega_1_5_base",
                    "omega_1_5": {"base_model_path": OMEGA_15_BASE_MODEL_PATH},
                    "reader_config": {
                        "window_size": window,
                        "step_size": EVAL_STEP,
                        "timestamp_column": "timestamp",
                        "data_columns": get_data_columns(),
                    },
                    "classifier_config": knn,
                    "batch_size": 32,
                    "data_source": {"source_type": "s3"},
                    "flush_every_n_iteration": 100,
                },
            }
        },
    }
    # Pin a specific pipeline version (e.g. a draft not yet published org-wide).
    pipeline_version = atai.env("MSJ_PIPELINE_VERSION")
    if pipeline_version:
        payload["pipeline_version"] = pipeline_version
    return payload


def create_job(payload: dict) -> dict:
    resp = atai.post("/batch/jobs", payload)
    if not resp.ok:
        print(f"Job creation failed ({resp.status_code}): {resp.text}")
        resp.raise_for_status()
    return resp.json()


CKPT_FILES = {"head": "checkpoint_id.txt", "knn": "knn_checkpoint_id.txt",
              "baseline": "baseline_checkpoint_id.txt"}
FT_CMDS = {"head": "--method head", "knn": "--method knn", "baseline": "--baseline"}


def main() -> None:
    usage = f"Usage: {sys.argv[0]} [--baseline | --method head|knn] [checkpoint_id]"
    args = sys.argv[1:]
    method = "head"
    if "--baseline" in args:
        args.remove("--baseline")
        method = "baseline"
    if "--method" in args:
        i = args.index("--method")
        if method == "baseline" or i + 1 >= len(args):
            raise SystemExit(usage)
        method = args[i + 1]
        del args[i:i + 2]
    if method not in CKPT_FILES or len(args) > 1:
        raise SystemExit(usage)

    if args:
        checkpoint_id = args[0]
    else:
        ckpt_path = os.path.join(DATA_DIR, CKPT_FILES[method])
        if not os.path.exists(ckpt_path):
            print(f"No checkpoint id. Run 3_fine_tune/create_fine_tune_job.py {FT_CMDS[method]} first,")
            print(f"or pass one explicitly: {sys.argv[0]} {FT_CMDS[method]} <checkpoint_id>")
            sys.exit(1)
        with open(ckpt_path) as f:
            checkpoint_id = f.read().strip()

    mode = {"head": "fine-tuned Omega head", "knn": "KNN, train-split vectors",
            "baseline": "baseline: few-shot KNN, nshot-split vectors"}[method]
    print("=" * 60)
    print(f" Machine State Inference ({mode})")
    print("=" * 60)
    print(f"  Endpoint:   {atai.BASE}")
    print(f"  Checkpoint: {checkpoint_id}")
    print(f"  Inference:  {[f['file_id'] for f in INFERENCE_FILES]}")

    job = create_job(make_payload(checkpoint_id, method))
    job_id = job["id"]
    print(f"  Job ID:     {job_id}")
    print(f"  Status:     {job['status']}")

    status = atai.watch(f"/batch/jobs/{job_id}", TERMINAL_STATUSES, POLL_INTERVAL_SEC)
    print(f"\nJob finished with status: {status}")
    if status != "COMPLETED":
        sys.exit(1)

    filename = {"head": "last_inference_job_id.txt", "knn": "knn_inference_job_id.txt",
                "baseline": "baseline_inference_job_id.txt"}[method]
    job_id_path = os.path.join(DATA_DIR, filename)
    with open(job_id_path, "w") as f:
        f.write(job_id)
    print(f"Saved job id to {job_id_path}")
    print(f"Next: python 5_evaluate/evaluate_results.py {job_id}")
    print("  or: python 5_evaluate/evaluate_results.py --compare   (baseline vs fine-tuned)")


if __name__ == "__main__":
    main()
