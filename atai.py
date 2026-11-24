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
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def api_base(endpoint: str) -> str:
    e = endpoint.strip().rstrip("/")
    e = re.sub(r"/v[0-9]+(\.[0-9]+)*$", "", e)
    e = re.sub(r"/api$", "", e)
    return e + "/api"


BASE = api_base(os.environ.get("ATAI_API_ENDPOINT", ""))
AUTH = {"Authorization": f"Bearer {os.environ.get('ATAI_API_KEY', '')}"}


# KNN settings shared by every run (window also used by the head). A fixed config
# from an earlier grid search on this data; tune your own with the OSM agent's
# Optimizations API, or drop a data/best_knn_config.json to override.
KNN_DEFAULT = {"window_size": 128, "n_neighbors": 15, "metric": "cosine", "weights": "uniform"}


def knn_config() -> dict:
    import json
    path = DATA_DIR / "best_knn_config.json"
    return {**KNN_DEFAULT, **json.loads(path.read_text())} if path.exists() else dict(KNN_DEFAULT)


# The runs this example can make: (method, training split) -> files and labels.
# --baseline is shorthand for --method knn --split nshot.
RUNS = {
    ("head", "train"): {"ckpt": "checkpoint_id.txt", "job": "last_inference_job_id.txt",
                        "label": "Head (train)", "flags": "--method head"},
    ("head", "nshot"): {"ckpt": "head_nshot_checkpoint_id.txt", "job": "head_nshot_inference_job_id.txt",
                        "label": "Head (nshot)", "flags": "--method head --split nshot"},
    ("knn", "train"): {"ckpt": "knn_checkpoint_id.txt", "job": "knn_inference_job_id.txt",
                       "label": "KNN (train)", "flags": "--method knn"},
    ("knn", "nshot"): {"ckpt": "baseline_checkpoint_id.txt", "job": "baseline_inference_job_id.txt",
                       "label": "KNN baseline (nshot)", "flags": "--baseline"},
}


def parse_run(args: list[str]) -> tuple[str, str, list[str]]:
    """(method, split, remaining args) from [--baseline | --method head|knn] [--split train|nshot]."""
    args = list(args)
    usage = "[--baseline | --method head|knn [--split train|nshot]]"
    method, split = "head", "train"
    if "--baseline" in args:
        args.remove("--baseline")
        method, split = "knn", "nshot"
        if "--method" in args or "--split" in args:
            raise SystemExit(f"--baseline takes no --method/--split. Usage: {usage}")
    for flag in ("--method", "--split"):
        if flag in args:
            i = args.index(flag)
            if i + 1 >= len(args):
                raise SystemExit(f"Usage: {usage}")
            if flag == "--method":
                method = args[i + 1]
            else:
                split = args[i + 1]
            del args[i:i + 2]
    if (method, split) not in RUNS:
        raise SystemExit(f"Unknown run --method {method} --split {split}. Usage: {usage}")
    return method, split, args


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
