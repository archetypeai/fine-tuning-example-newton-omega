# Fine-Tuning an Omega Head on Archetype AI — an end-to-end example

A hands-on example of **fine-tuning a classification head on Newton Omega 1.5** on the
Archetype AI platform, then running it as a batch job and scoring it.

The task is **cyber-physical attack detection**: given a window of sensor readings
from a water-treatment plant, decide whether the plant is operating **normally** or
is **under attack**. We use the
[Secure Water Treatment (SWaT)](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/) dataset from iTrust, SUTD
— 51 sensors/actuators sampled at 1 Hz with a clean binary `Normal/Attack` label.
**The data isn't included in this repository**: download it and build the splits
locally ([Get the data](#get-the-data)); see [Data attribution](#data-attribution).

Everything runs in the cloud against **Prod** through the platform API (platform 2.0).
You don't need a GPU or the model weights — just an API key. A developer key is enough.

## The idea

Omega is a foundation model for time-series: it turns a window of sensor data into
an embedding vector. Its weights are **frozen**; to classify, you put a classifier on
top of those embeddings:

```
sensor window → [Omega 1.5 encoder, frozen] → embedding → [head] → normal / attack
                                                           ↑ the only part that learns
```

The **head** is a small neural network with its own weights, trained on your labelled
windows by a fine-tuning job. **Today, fine-tuning Omega trains a head only. The
encoder's weights never change**, which is also why it takes minutes, not hours.

This example trains the head twice, on a small and a large labelled split, to answer:
**how much labelled data does a head need?**

> **What about KNN?** Omega's other classifier is a nearest-neighbour vote over a
> handful of labelled windows. On platform 2.0 it runs **inside the batch job**
> (`machine-state-classification` with `worker.n_shots` and no checkpoint) — nothing to
> fine-tune, so it isn't part of this example; see the batch examples. The results
> say when to use it instead of a head.

## Model and platform

Results below were produced on **Prod, 2026-11-23, platform 2.0.1**, with:

| | |
|---|---|
| Base model | **Newton Omega 1.5** (`newton-omega-1-5`, `mdl_79dn74y5mk8rcsp37p950c9sfp`) |
| Fine-tuning pipeline | `fine-tuning-omega` 2.0.1-715-48b6d50 (`method: head`) |
| Inference pipeline | `machine-state-classification` 2.0.1-715-48b6d50 |

The request says only `model: "omega"`; the platform picks the default Omega version
and records it on the job as `base_model_tag`. `create_fine_tune_job.py` prints it
(`Base: newton-omega-1-5 (...)`). If the default moves to a newer Omega, a re-run uses
it and the numbers can shift — check that line before comparing.

## Run it

| Step | Command | What it does |
|------|---------|--------------|
| 1. Prepare | `python 1_prepare_data/make_subset.py --source-dir ~/Downloads/swat` | Build the 24 split CSVs in `data/subset/` from the raw SWaT files ([Get the data](#get-the-data)) |
| 2. Upload | `python 2_upload/upload_files.py` | Upload them (skips any already uploaded) |
| 3. Fine-tune | `python 3_fine_tune/create_fine_tune_job.py`<br>`python 3_fine_tune/create_fine_tune_job.py --split nshot` | Train a head on `train` (~4 min), and one on the small `nshot` split (~1 min). Each saves its `ckp_…` checkpoint |
| 4. Inference | `python 4_inference/create_inference_job.py`<br>`python 4_inference/create_inference_job.py --split nshot` | Classify the held-out `eval` set with each head (~7 min each) |
| 5. Evaluate | `python 5_evaluate/evaluate_results.py --compare` | Accuracy, confusion matrix and per-class P/R/F1 for both heads |

Use the same `--split` for a run's fine-tune and its inference. The two runs don't share any state, so you can run
them in parallel terminals. State flows through small files in `data/`
(`checkpoint_id.txt`, `head_nshot_checkpoint_id.txt`, `finetune_window.txt`,
`*_inference_job_id.txt`).

## Setup

```bash
cp .env.example .env          # set ATAI_API_KEY (endpoint defaults to Prod)

# Option A — uv (recommended)
uv sync
source .venv/bin/activate     # Windows: .venv\Scripts\activate

# Option B — plain venv + pip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "archetypeai>=26.12.7.0"
```

If your shell exports `ATAI_API_ENDPOINT` / `ATAI_API_KEY`, they take precedence over
`.env`; the scripts print a warning when that happens. Run
`unset ATAI_API_ENDPOINT ATAI_API_KEY` first.

## Get the data

SWaT isn't redistributed here. Get the two raw CSVs, `normal.csv` (7 days of normal
operation) and `attack.csv` (the attack days), from the Kaggle mirror:

```bash
pip install kaggle                     # Kaggle CLI; needs a Kaggle API token
kaggle datasets download -d vishala28/swat-dataset-secure-water-treatment-system \
    -p ~/Downloads/swat --unzip        # normal.csv, attack.csv, merged.csv (~100 MB zipped)
python 1_prepare_data/make_subset.py --source-dir ~/Downloads/swat
```

The API token is a `kaggle.json` from your Kaggle account settings, saved to
`~/.kaggle/kaggle.json` (see the [Kaggle CLI docs](https://github.com/Kaggle/kaggle-api)).
You can also download the zip from the
[dataset page](https://www.kaggle.com/datasets/vishala28/swat-dataset-secure-water-treatment-system)
in a browser.

From these files, `make_subset.py` reproduces byte for byte the 24 split CSVs this
example was run and scored on (checked 2026-11-23). The Kaggle mirror is an
individual's upload and states no licence of its own; iTrust's terms still apply.
The official source is iTrust: [request the
dataset](https://www.sutd.edu.sg/itrust/request-for-datasets/) (SWaT.A1_Dec 2015; approval can
take up to three working days).

## The data

`make_subset.py` builds four disjoint splits (`data/subset/`, not committed) from the
same distribution:

- **Contiguous shots** — each split is a contiguous slice of the timeline (not shuffled).
- **Z-scoring** — channels are standardized using statistics computed across all records
  (normal + attack). This keeps every channel on one consistent scale and avoids extreme
  values (normal-only stats would blow attack readings up to ~500σ).
- **Imputation** — missing/invalid sensor readings are forward-filled from the last
  valid value.

It keeps the **real SWaT timestamp** (e.g. `28/12/2015 10:29:14 AM`) and **40
channels**, dropping 11 constant actuators that never change.

| Split | Rows/class | Used for |
|---|---|---|
| `nshot` | 2,000 | training data for the small head (`--split nshot`) |
| `train` | 20,000 | training data for the main head |
| `tune` | 2,000 | validation for both fine-tunes (picks the checkpoint) |
| `eval` | 28,000 | held-out test set, scored once for every run |

Sizes are bounded by SWaT's attack data (~54.6k Attack rows total).

## Results

Held-out `eval` set (balanced, 54,476 windows at window 128, step 1), Omega 1.5,
`seed=0`, Prod, 2026-11-23:

| Run | Labelled data | Accuracy | Macro-F1 | Attack recall | Normal recall |
|---|---|---|---|---|---|
| Head, `--split nshot` | `nshot` (2k rows/class) | 49.9% | 0.333 | 0.0% | 99.8% |
| **Head, `train`** | `train` (20k rows/class) | **90.3%** | **0.903** | **88.1%** | **92.5%** |

**A head needs enough data.** On the small split the head never learns: its only
checkpoint (step 1, validation macro-F1 0.33) predicts "normal" for almost every
window — 0.33 is the macro-F1 of always answering one class. At window 128 / step 4 the
`nshot` split gives only ~470 training windows per class. With 10× the data the head
trains properly (validation macro-F1 0.962 → 0.984 over four checkpoints) and scores
90.3% on `eval`.

**With only the small split, use KNN instead.** Run inside `machine-state-classification`
with no fine-tuning (see the batch examples), it reached **79.7%** on the same `eval` set
(Prod, 2026-11-23). A head is worth training once you have enough labelled data: here
+10.6 points over KNN, from the same attack recall (88.1% vs 87.6%) with **3.7× fewer
false alarms** (2,055 vs 7,659 normal windows misclassified).

**Reproducible.** The `train` head and the KNN run matched an earlier run (July 2026,
on Dev, platform 1.x, same seed) window for window, after the platform 2.0 migration
and the new Omega checkpoint format.

### Seeds

Head training has run-to-run variance (weight init, shuffle order). In a 5-seed sweep
(June 2026, an earlier worker build) every seed but one beat KNN's 0.796:

| Seed | Macro-F1 |
|---|---|
| 0 *(default)* | 0.918 |
| 13 | 0.917 |
| 1 | 0.913 |
| 7 | 0.900 |
| 123 | 0.834 |
| 42 | 0.746 *(underfit)* |

If a run underperforms, rerun with a different `OMEGA_FT_SEED`. Only `batch_size`,
`n_epochs` and the reader window are configurable today.

## How it works

- **Fine-tune** — `POST /fine-tuning/jobs` with `model: "omega"` and
  `method.type: "head"` (pipeline `fine-tuning-omega`). The worker windows each labelled
  CSV (window 128, step 4), embeds the windows with frozen Omega 1.5, trains the head for
  up to 30 epochs, and saves a checkpoint each time validation macro-F1 improves. The
  highest step is the best one; the script writes it to `data/checkpoint_id.txt` (or
  `head_nshot_checkpoint_id.txt`). Inputs: the split's files as `training_files` (8 for
  `train`, 2 for `nshot`), the 2 `tune` files as `validation_files`, each with its class
  in `label`.
- **Inference** — a `machine-state-classification` batch job (`POST /batch/jobs`). It
  windows each `eval` CSV, embeds every window with frozen Omega 1.5, and labels it with
  the head from the checkpoint. Output: one CSV per input file with a `Prediction` per
  window.
- **Evaluate** — reads every output (paged) and scores each `Prediction` against the class
  in the file name.

### The inference request

```json
POST /batch/jobs
{
  "name": "swat-machine-state-head-train",
  "pipeline_type": "batch",
  "pipeline_key": "machine-state-classification",
  "inputs": {
    "worker.inference":            [ { "file_id": "swat_normal_eval_0_g.csv" }, ... ],
    "worker.n_shots":              [ { "file_id": "swat_normal_nshot_0_g.csv", "metadata": {"class": "normal"} }, ... ],
    "worker.fine_tune_checkpoint": [ { "kind": "checkpoint", "checkpoint_id": "ckp_…", "metadata": {} } ]
  },
  "parameters": {
    "worker": {
      "parallelism": 1,
      "config": {
        "model_type": "omega_1_5_base",
        "reader_config": { "window_size": 128, "step_size": 1, "timestamp_column": "timestamp", "data_columns": [ ... ] },
        "batch_size": 32
      }
    }
  }
}
```

> **⚠️ Three things to get right.**
> - **Attach the checkpoint on `worker.fine_tune_checkpoint`.** The job then logs
>   `Loading fine-tuned configuration` and uses the head. Without it, the job builds a
>   KNN from `worker.n_shots` instead.
> - **`worker.n_shots` is required anyway.** The pipeline won't accept the job without
>   it; with a checkpoint attached, the worker ignores it.
> - **`window_size` must equal the fine-tune's training window** (128, saved in
>   `data/finetune_window.txt`). The head only understands embeddings from the window it
>   was trained on; a mismatch quietly tanks accuracy.

Checkpoints belong to the org that trained them: run step 3 to get your own `ckp_…`.
There's no `fine_tuned_model` name to reference; you attach the checkpoint id directly.

## Notes

- **The `knn` fine-tuning method doesn't work on Prod today.** The API still accepts
  `method.type: "knn"`, but its pipeline (`knn-fine-tuning-omega`) wasn't carried into
  platform 2.0.1, and its job fails to start (`ImagePullBackOff`). KNN runs in the batch
  job instead (see [The idea](#the-idea)).
- **A fine-tuned head runs only in `machine-state-classification` batch jobs.** The
  Direct Query and Inference APIs serve the base Omega, and no agent node loads a
  fine-tuned head (agents fit their own kNN / centroid / LOF heads).
- `FILE_SUFFIX` (in `.env`) appends a tag to file ids so changed data can be uploaded
  under new ids — a file id is the file name, and an existing name is
  skipped.
- The scripts run on the [official python client](https://github.com/archetypeai/python-client)
  (`atai.py`), tagged `client="agent_skills"`. It has no fine-tuning or batch methods yet, so
  those calls go through its `requests_get` / `requests_post`.
- **If a fine-tune fails**, the reason is in `GET /fine-tuning/jobs/{id}/logs`, which
  `create_fine_tune_job.py` prints while it watches. `/events` shows only `exit=1`.

## Licence

The code is under the [Apache License 2.0](LICENSE). The SWaT dataset isn't included
and isn't covered by it: it belongs to iTrust, SUTD, and is used under iTrust's
[terms of usage](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/terms-of-usage/).

## Data attribution

All sensor data used here comes from the **Secure Water Treatment (SWaT)** dataset,
SWaT.A1_Dec 2015:

- **Source:** iTrust, Centre for Research in Cyber Security, Singapore University of
  Technology and Design ([dataset page](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/)).
- **Collected by:** Sridhar Adepu, Kaung Myat Aung, Desmond Wan, Beebi Siti Salimah
  Binte Liyakkathali, Aanand R and Andrew Tay (iTrust).
- **Terms:** available on request from iTrust. Its terms ask users to credit
  "iTrust, Centre for Research in Cyber Security, Singapore University of Technology
  and Design" in published work, to tell iTrust when such work is published, and not
  to share the dataset; so this repository doesn't include it.
- **No endorsement:** iTrust is not involved in this example and does not endorse it.

**What `make_subset.py` changes:** it takes contiguous `Normal` rows from `normal.csv`
and `Attack` rows from `attack.csv` (by SWaT's own `Normal/Attack` label), keeps 40 of
the 51 channels (dropping 11 constant actuators), forward-fills missing readings
(dropping rows that start with no earlier value), z-scores every channel with statistics
over both classes, and writes the `nshot`, `train`, `tune` and `eval` splits as one file
per class and chunk, with the class in the file name.
