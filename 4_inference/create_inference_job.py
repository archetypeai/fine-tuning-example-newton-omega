#!/usr/bin/env python3
"""
Classify the held-out SWaT eval files with a fine-tuned Omega head.

Runs a `machine-state-classification` batch job: it windows each eval CSV, embeds
every window with the frozen Omega 1.5 encoder, and labels it with a classifier:

    --baseline           KNN built inside the job from the nshot files (no fine-tune)
    --knn --split train  KNN built inside the job from the train files (no fine-tune)
    --split nshot        head trained on the nshot split (data/head_nshot_checkpoint_id.txt)
    (default)            head trained on the train split (data/checkpoint_id.txt)

For a head, use the same --split you gave 3_fine_tune.

Usage:
    python 4_inference/create_inference_job.py --baseline | --knn --split train
    python 4_inference/create_inference_job.py [--split train|nshot] [checkpoint_id]
"""

import csv
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402  (shared 2.0 client: base URL, auth, pagination)

DATA_DIR = str(atai.DATA_DIR)


POLL_INTERVAL_SEC = 5
TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED", "CANCELED"}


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
    return atai.WINDOW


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


# worker.n_shots is a REQUIRED input: the labelled reference a KNN run is built from.
# With a head checkpoint attached the worker ignores it. Only the eval files are scored.
INFERENCE_FILES = split_files("eval", with_metadata=False)


def make_payload(checkpoint_id: str | None, label: str, split: str = "nshot") -> dict:
    """With a checkpoint, the worker loads the head from it and classifies with that.
    Without one (the baseline), it embeds the n-shot files and classifies by KNN vote
    using classifier_config."""
    inputs = {
        "worker.inference": INFERENCE_FILES,
        "worker.n_shots": split_files(split, with_metadata=True),
    }
    if checkpoint_id:
        inputs["worker.fine_tune_checkpoint"] = [
            {"kind": "checkpoint", "checkpoint_id": checkpoint_id, "metadata": {}}
        ]
    window = finetune_window() if checkpoint_id else atai.WINDOW
    name = "swat-machine-state-" + re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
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
                    "reader_config": {
                        "window_size": window,
                        "step_size": EVAL_STEP,
                        "timestamp_column": "timestamp",
                        "data_columns": get_data_columns(),
                    },
                    "classifier_config": atai.KNN,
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


def main() -> None:
    key, args = atai.parse_run(sys.argv[1:])
    classifier, split = key
    run = atai.RUNS[key]
    if len(args) > 1 or (classifier == "knn" and args):
        raise SystemExit(f"Usage: {sys.argv[0]} {atai.USAGE} [checkpoint_id]")
    checkpoint_id = None
    if args:
        checkpoint_id = args[0]
    elif run["ckpt"]:
        ckpt_path = os.path.join(DATA_DIR, run["ckpt"])
        if not os.path.exists(ckpt_path):
            print(f"No checkpoint id. Run 3_fine_tune/create_fine_tune_job.py {run['flags']} first,".replace("  ", " "))
            print(f"or pass one explicitly: {sys.argv[0]} {run['flags']} <checkpoint_id>".replace("  ", " "))
            sys.exit(1)
        with open(ckpt_path) as f:
            checkpoint_id = f.read().strip()
    mode = run["label"]
    print("=" * 60)
    print(f" Machine State Inference ({mode})")
    print("=" * 60)
    print(f"  Endpoint:   {atai.BASE}")
    print(f"  Checkpoint: {checkpoint_id or f'(none: KNN built from the {split} files)'}")
    print(f"  Inference:  {[f['file_id'] for f in INFERENCE_FILES]}")

    # A KNN run uses its split as the reference; a head run sends the small nshot
    # files only because the input is required (they are ignored).
    job = create_job(make_payload(checkpoint_id, run["label"], split if classifier == "knn" else "nshot"))
    job_id = job["id"]
    print(f"  Job ID:     {job_id}")
    print(f"  Status:     {job['status']}")

    status = atai.watch(f"/batch/jobs/{job_id}", TERMINAL_STATUSES, POLL_INTERVAL_SEC)
    print(f"\nJob finished with status: {status}")
    if status != "COMPLETED":
        sys.exit(1)

    filename = run["job"]
    job_id_path = os.path.join(DATA_DIR, filename)
    with open(job_id_path, "w") as f:
        f.write(job_id)
    print(f"Saved job id to {job_id_path}")
    print(f"Next: python 5_evaluate/evaluate_results.py {job_id}")
    print("  or: python 5_evaluate/evaluate_results.py --compare   (every saved run)")


if __name__ == "__main__":
    main()
