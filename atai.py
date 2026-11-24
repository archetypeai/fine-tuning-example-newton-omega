"""Shared Archetype AI platform client for this example (platform API 2.0).

Every path is relative to {root}/api: `/files/uploads/...`, `/fine-tuning/jobs/...`,
`/batch/jobs/...`. ATAI_API_ENDPOINT may be the bare root, end in /api, or carry a
legacy /v0.x suffix; all three resolve to the same base.

Reads ATAI_API_KEY and ATAI_API_ENDPOINT from the environment, then from .env at the
repo root. A value exported in your shell wins over .env — `unset` it if requests
hit the wrong environment.
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent
DATA_DIR = REPO / "data"
SUBSET_DIR = DATA_DIR / "subset"


def _load_dotenv() -> None:
    env = REPO / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            shell = os.environ.get(k)
            if shell is not None and shell != v and k.startswith("ATAI_"):
                # The shell wins over .env; say so, since it silently points
                # requests at another environment or key.
                shown = shell if k == "ATAI_API_ENDPOINT" else shell[:6] + "…"
                print(f"[atai] {k} from your shell ({shown}) overrides .env. "
                      f"Run `unset {k}` to use .env.", file=sys.stderr)
            os.environ.setdefault(k, v)


_load_dotenv()


def api_base(endpoint: str) -> str:
    e = endpoint.strip().rstrip("/")
    e = re.sub(r"/v[0-9]+(\.[0-9]+)*$", "", e)
    e = re.sub(r"/api$", "", e)
    return e + "/api"


BASE = api_base(os.environ.get("ATAI_API_ENDPOINT", ""))
AUTH = {"Authorization": f"Bearer {os.environ.get('ATAI_API_KEY', '')}"}


# Window every run uses (128 won an earlier sweep on this data).
WINDOW = 128

# KNN settings for the baseline (no fine-tune: the batch job builds the KNN itself
# from the n-shot files). k=15 / cosine won the same sweep.
KNN = {"n_neighbors": 15, "metric": "cosine", "weights": "uniform"}

# The runs: classifier x labelled split. KNN needs no fine-tune (the batch job builds
# it from the split's files passed as n_shots); the head is fine-tuned on the split.
RUNS = {
    ("knn", "nshot"): {"ckpt": None, "job": "baseline_inference_job_id.txt",
                       "label": "KNN (nshot)", "flags": "--baseline"},
    ("knn", "train"): {"ckpt": None, "job": "knn_train_inference_job_id.txt",
                       "label": "KNN (train)", "flags": "--knn --split train"},
    ("head", "nshot"): {"ckpt": "head_nshot_checkpoint_id.txt", "job": "head_nshot_inference_job_id.txt",
                        "label": "Head (nshot)", "flags": "--split nshot"},
    ("head", "train"): {"ckpt": "checkpoint_id.txt", "job": "last_inference_job_id.txt",
                        "label": "Head (train)", "flags": ""},
}
RUN_ORDER = [("knn", "nshot"), ("knn", "train"), ("head", "nshot"), ("head", "train")]
USAGE = "[--baseline | --knn --split nshot|train | --split nshot|train]"


def parse_run(args: list[str], allow_knn: bool = True) -> tuple[tuple[str, str], list[str]]:
    """((classifier, split), remaining args). --baseline = --knn --split nshot.
    `--method head` is accepted and ignored."""
    args = list(args)
    if "--method" in args:
        i = args.index("--method")
        if args[i + 1:i + 2] != ["head"]:
            raise SystemExit("This example fine-tunes the head only (`--method head`). "
                             "KNN needs no fine-tune: use 4_inference --knn / --baseline.")
        del args[i:i + 2]
    classifier, split = "head", "train"
    if "--baseline" in args:
        args.remove("--baseline")
        if "--split" in args or "--knn" in args:
            raise SystemExit(f"--baseline is --knn --split nshot. Usage: {USAGE}")
        classifier, split = "knn", "nshot"
    if "--knn" in args:
        args.remove("--knn")
        classifier = "knn"
    if "--split" in args:
        i = args.index("--split")
        split = args[i + 1] if i + 1 < len(args) else ""
        del args[i:i + 2]
    if (classifier, split) not in RUNS:
        raise SystemExit(f"Usage: {USAGE}")
    if classifier == "knn" and not allow_knn:
        raise SystemExit("KNN has no fine-tune step: run "
                         f"`python 4_inference/create_inference_job.py {RUNS[(classifier, split)]['flags']}`.")
    return (classifier, split), args


def env(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key, default)


def get(path: str, params: dict | None = None, attempts: int = 6) -> dict:
    """GET {BASE}{path} as JSON, retrying transient 5xx and network errors."""
    last = None
    for i in range(attempts):
        try:
            r = requests.get(f"{BASE}{path}", headers=AUTH, params=params, timeout=30)
            if r.status_code >= 500:
                last = f"{r.status_code} {r.reason}"
            else:
                r.raise_for_status()
                return r.json()
        except requests.RequestException as e:
            last = str(e)
        time.sleep(min(5 * (i + 1), 30))
    raise RuntimeError(f"GET {path} failed after {attempts} attempts: {last}")


def post(path: str, body: dict | None = None) -> requests.Response:
    """POST once (creates are not idempotent). Returns the response unchecked."""
    return requests.post(f"{BASE}{path}", headers={**AUTH, "Content-Type": "application/json"},
                         json=body, timeout=60)


def list_all(path: str, limit: int = 100) -> list:
    """Every item of a cursor-paginated list, oldest first.

    Platform 2.0 lists are {data, has_more, next_cursor}, newest first; the next
    (older) page is `after=<next_cursor>`. `offset` is ignored and there is no total.
    """
    items: list = []
    after = None
    while True:
        params = {"limit": limit, **({"after": after} if after else {})}
        page = get(path, params)
        items.extend(page.get("data") or [])
        after = page.get("next_cursor")
        if not page.get("has_more") or not after:
            break
    return list(reversed(items))


def fetch_ref(ref: str) -> str:
    """Download a batch output. A ref is a root path (`/api/files/fil_…/content`);
    strip its /api so it isn't doubled on BASE. Absolute URLs are presigned."""
    if ref.startswith("/"):
        path = re.sub(r"^/(api|v[0-9]+(\.[0-9]+)*)(?=/)", "", ref)
        r = requests.get(f"{BASE}{path}", headers=AUTH, timeout=120)
    else:
        r = requests.get(ref, timeout=120)
    r.raise_for_status()
    return r.text


def watch(path: str, terminal: set[str], interval: int = 15) -> str:
    """Poll a job (batch or fine-tuning) and print new events until it ends."""
    last = None
    seen: set = set()
    print("\nWatching job progress ...")
    while True:
        status = get(path).get("status")
        if status != last:
            print(f"[status] {status}")
            last = status
        for e in reversed(get(f"{path}/events", {"limit": 50}).get("data") or []):
            key = e.get("id") or (e.get("created_at"), e.get("message"))
            if key not in seen:
                seen.add(key)
                print(f"  [event][{e.get('level', '')}] {e.get('event_type') or e.get('type', '')}: "
                      f"{e.get('message') or '-'}")
        if status in terminal:
            return status
        time.sleep(interval)
