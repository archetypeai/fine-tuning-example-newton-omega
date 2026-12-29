"""Network-free tests: the official client is faked (python -m pytest)."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import atai  # noqa: E402


def stage(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeClient:
    """Stands in for ArchetypeAI: records POSTs and uploads, answers GETs from a list."""
    api_endpoint = "https://x/api"

    def __init__(self, gets=()):
        self.gets, self.posts, self.uploads = list(gets), [], []
        self.files = self.local = self

    def get_metadata(self, file_id):
        if file_id not in [name for name, _ in self.uploads]:
            raise atai.ApiError({}, status_code=404)
        return {"is_valid": True}

    def upload(self, path):
        self.uploads.append((Path(path).name, Path(path).read_text()))
        return {"file_id": Path(path).name}

    def requests_get(self, url, params=None):
        answer = self.gets.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def requests_post(self, url, data_payload, additional_headers=None, idempotent=False):
        self.posts.append((url, json.loads(data_payload), idempotent))
        return {"id": "ftj_1"}

    def requests_download(self, url):
        return SimpleNamespace(text=url)


@pytest.fixture
def use(monkeypatch):
    def install(*gets):
        fake = FakeClient(gets)
        monkeypatch.setattr(atai, "client", lambda: fake)
        monkeypatch.setattr(atai, "BASE", fake.api_endpoint)
        monkeypatch.setattr(atai.time, "sleep", lambda _: None)
        return fake
    return install


@pytest.fixture
def subset(monkeypatch, tmp_path):
    for cls in ("normal", "attack"):
        for split in ("train", "tune", "nshot", "eval"):
            (tmp_path / f"swat_{cls}_{split}_0.csv").write_text("timestamp,FIT101,LIT101\n1,0.1,0.2\n")
    monkeypatch.setattr(atai, "SUBSET_DIR", tmp_path)
    monkeypatch.setattr(atai, "DATA_DIR", tmp_path)
    return tmp_path


def test_client_is_tagged(monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "k")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://platform.u1.archetypeai.app")
    monkeypatch.setattr(atai, "BASE", atai.api_base("https://platform.u1.archetypeai.app"))
    client = atai.client.__wrapped__()
    assert client.api_endpoint == "https://platform.u1.archetypeai.app/api"
    assert client.auth_headers["X-Atai-Client"] == "agent_skills"


def test_upload_adds_the_suffix(use, subset, monkeypatch):
    fake = use()
    upload = stage("2_upload/upload_files.py")
    monkeypatch.setattr(upload, "FILE_SUFFIX", "_v2")
    for _ in range(2):  # the second time it is skipped, not replaced
        assert upload.upload_file(str(subset / "swat_normal_train_0.csv")) == "swat_normal_train_0_v2.csv"
    assert [name for name, _ in fake.uploads] == ["swat_normal_train_0_v2.csv"]


def test_fine_tune_request_and_a_single_create(use, subset):
    fake = use()
    body = stage("3_fine_tune/create_fine_tune_job.py").build_request("train")
    assert body["method"]["head"]["reader"] == {"window_size": 128, "step_size": 4, "data_columns": ["FIT101", "LIT101"]}
    assert [f["label"] for f in body["training_files"]] == ["normal", "attack"]
    atai.post("/fine-tuning/jobs", body)
    assert fake.posts == [("https://x/api/fine-tuning/jobs", body, False)]


def test_inference_attaches_the_head(use, subset):
    use()
    payload = stage("4_inference/create_inference_job.py").make_payload("ckp_1", "Head (train)")
    assert payload["inputs"]["worker.fine_tune_checkpoint"][0]["checkpoint_id"] == "ckp_1"
    assert payload["inputs"]["worker.n_shots"][0]["metadata"] == {"class": "normal"}


def test_watch_shows_the_workers_error_and_survives_an_outage(use, capsys):
    log = {"id": "e1", "level": "FAILED", "type": "training.failed", "message": "out of memory"}
    use({"status": "RUNNING"}, {"data": [log]}, atai.ApiError({}, status_code=503),
        {"status": "FAILED"}, {"data": [log]})
    assert not atai.succeeded(atai.watch("/fine-tuning/jobs/ftj_1", {"FAILED"}, feed="logs"))
    assert capsys.readouterr().out.count("out of memory") == 1


def test_lists_follow_the_cursor_and_refs_keep_one_api_prefix(use):
    use({"data": [3, 2], "has_more": True, "next_cursor": "c"}, {"data": [1], "has_more": False})
    assert atai.list_all("/x") == [1, 2, 3]
    assert atai.fetch_ref("/api/files/fil_1/content") == "https://x/api/files/fil_1/content"
