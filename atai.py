"""Shared platform access for this example, on the official Archetype AI python client
(https://github.com/archetypeai/python-client). The client uploads the files; it has no
fine-tuning or batch methods yet, so those calls go through its requests_get /
requests_post, which add the headers and the retries.

Every path is relative to {root}/api: `/files`, `/fine-tuning/jobs/...`, `/batch/jobs/...`. ATAI_API_ENDPOINT may be the bare root, end in /api, or carry a
legacy /v0.x suffix; all three resolve to the same base.

Reads ATAI_API_KEY and ATAI_API_ENDPOINT from the environment, then from .env at the
repo root. A value exported in your shell wins over .env — `unset` it if requests
hit the wrong environment.
"""

from __future__ import annotations

import functools
import json
import os
import re
import sys
import time
from pathlib import Path

from archetypeai import ApiError, ArchetypeAI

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


# Window the head trains and infers at (128 won an earlier sweep on this data).
WINDOW = 128

# The two runs: the same head method, trained on a small or a large labelled split.
RUNS = {
    "train": {"ckpt": "checkpoint_id.txt", "job": "last_inference_job_id.txt",
              "label": "Head (train)", "flags": ""},
    "nshot": {"ckpt": "head_nshot_checkpoint_id.txt", "job": "head_nshot_inference_job_id.txt",
              "label": "Head (nshot)", "flags": "--split nshot"},
}


def parse_split(args: list[str]) -> tuple[str, list[str]]:
    """(split, remaining args) from [--split train|nshot]. `--method head` is accepted
    and ignored; the head is the only method this example runs."""
    args = list(args)
    if "--method" in args:
        i = args.index("--method")
        if args[i + 1:i + 2] != ["head"]:
            raise SystemExit("This example fine-tunes the head only (`--method head`). "
                             "KNN runs inside machine-state-classification with no fine-tuning.")
        del args[i:i + 2]
    split = "train"
    if "--split" in args:
        i = args.index("--split")
        split = args[i + 1] if i + 1 < len(args) else ""
        del args[i:i + 2]
    if split not in RUNS:
        raise SystemExit("Usage: [--split train|nshot]")
    unknown = [a for a in args if a.startswith("--")]
    if unknown:
        raise SystemExit(f"Unknown option {unknown[0]}. This example fine-tunes the head only; "
                         "KNN (no fine-tune) belongs to the batch examples. Usage: [--split train|nshot]")
    return split, args


def env(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key, default)


@functools.cache
def client() -> ArchetypeAI:
    key = os.environ.get("ATAI_API_KEY")
    if not key or not os.environ.get("ATAI_API_ENDPOINT"):
        raise SystemExit("Set ATAI_API_KEY and ATAI_API_ENDPOINT in .env (see .env.example)")
    return ArchetypeAI(key, api_endpoint=BASE, client="agent_skills")


def get(path: str, params: dict | None = None) -> dict:
    return client().requests_get(f"{BASE}{path}", params=params or {})


def post(path: str, body: dict) -> dict:
    """POST once: a repeated create would start a second job, so it isn't marked idempotent."""
    return client().requests_post(f"{BASE}{path}", data_payload=json.dumps(body),
                                  additional_headers={"Content-Type": "application/json"})


def uploaded(name: str) -> bool:
    try:
        return bool(client().files.get_metadata(file_id=name).get("is_valid"))
    except ApiError as e:
        if e.status_code == 404:
            return False
        raise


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
    strip its /api so it isn't doubled on BASE."""
    return client().requests_download(BASE + ref.removeprefix("/api")).text


def succeeded(job: dict) -> bool:
    """COMPLETED only says the job ran; `outcome` says whether it worked."""
    return job.get("status") in {"SUCCEEDED", "COMPLETED"} and job.get("outcome") in (None, "SUCCESS")


def watch(path: str, terminal: set[str], interval: int = 15, feed: str = "events") -> dict:
    """Poll a job and print new events until it ends; return the job.

    Fine-tuning jobs: pass feed="logs". Their `events` leave out the worker's messages,
    so a failed run shows only "exit=1" there; the reason is in `logs`.
    """
    last = None
    seen: set = set()
    print("\nWatching job progress ...")
    while True:
        try:
            job = get(path)
            events = get(f"{path}/{feed}", {"limit": 100}).get("data") or []
        except ApiError as e:
            if e.status_code is not None and e.status_code < 500:
                raise
            print(f"  (platform unreachable, still watching: {e})")
            time.sleep(interval)
            continue
        status = job.get("status")
        if status != last:
            print(f"[status] {status}")
            last = status
        for e in reversed(events):
            key = e.get("id") or (e.get("created_at"), e.get("message"))
            if key not in seen:
                seen.add(key)
                print(f"  [event][{e.get('level', '')}] {e.get('event_type') or e.get('type', '')}: "
                      f"{e.get('message') or '-'}")
        if status in terminal:
            return job
        time.sleep(interval)
