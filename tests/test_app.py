"""Unit and integration tests for genuine-checker."""

import csv
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from ai_client import AIConfig, extract_json_object, load_initial_ai_config
import app as checker_app
from text_utils import is_blocked_by_rules, normalize_text


class DummyModel:
    """Deterministic stub model returning a configured class-1 probability."""

    def __init__(self, prob_one: float) -> None:
        self.prob_one = prob_one

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        return [[1.0 - self.prob_one, self.prob_one] for _ in texts]

    def predict(self, texts: list[str]) -> list[int]:
        label = 1 if self.prob_one >= 0.5 else 0
        return [label for _ in texts]


def test_normalize_text() -> None:
    assert normalize_text("  HEELLLLLO   @$$h0le   ") == "heelo asshole"
    assert normalize_text("chut1y@   b0$d1ke") == "chutiya bosdike"
    assert normalize_text("sir   ki   speed   itti   jada") == "sir ki speed itti jada"


def test_rule_filters() -> None:
    assert is_blocked_by_rules("a")[0] is True
    assert is_blocked_by_rules("https://t.me/spam")[0] is True
    assert is_blocked_by_rules("visit www.example.com now")[0] is True
    assert is_blocked_by_rules("+ + +")[0] is True
    assert is_blocked_by_rules("🔥🔥🔥")[0] is True
    assert is_blocked_by_rules("tu chutiya hai")[0] is True
    assert is_blocked_by_rules("bh0sd1ke")[0] is True

    # Genuine questions with numbers, question marks, or Hinglish 'chod' (leave) must pass rules.
    assert is_blocked_by_rules("Sir what is Rw =????????????????")[0] is False
    assert is_blocked_by_rules("sir 18 cm ka use kya h yaha")[0] is False
    assert is_blocked_by_rules("sir kuch mahine bd hm batch chod denge kya kre")[0] is False


@pytest.fixture()
def client(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setattr(checker_app, "NEW_DATA_PATH", tmp_path / "new_data.csv")
    monkeypatch.setattr(checker_app, "MODEL_PATH", tmp_path / "model.pkl")
    monkeypatch.setattr(checker_app, "MODEL_BACKUP_PATH", tmp_path / "model_backup.pkl")
    monkeypatch.setattr(checker_app, "AI_CONFIG_PATH", tmp_path / "ai_config.json")
    monkeypatch.setattr(checker_app, "USAGE_STATS_PATH", tmp_path / "usage_stats.json")
    checker_app._ai_config = AIConfig(provider="auto", base_url="", model="claude-haiku-5-5", api_key="test-anthropic-key")
    checker_app._usage_stats = checker_app._default_usage_stats()
    checker_app._last_retrain_milestone = 0
    checker_app._retrain_in_progress = False
    checker_app._model = DummyModel(0.85)
    with TestClient(checker_app.app) as c:
        # Ensure lifespan didn't overwrite with disk model if tmp model didn't exist.
        checker_app._model = DummyModel(0.85)
        yield c


def test_health_and_auth(client: TestClient) -> None:
    gui = client.get("/")
    assert gui.status_code == 200
    assert "genuine-checker" in gui.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    no_key = client.post("/check", json={"text": "sir doubt hai"})
    assert no_key.status_code == 401

    bad_key = client.post("/check", json={"text": "sir doubt hai"}, headers={"X-API-Key": "wrong"})
    assert bad_key.status_code == 401


def test_check_rules_and_model_branches(client: TestClient) -> None:
    headers = {"X-API-Key": "test-secret-key"}

    res_rules = client.post("/check", json={"text": "join https://t.me/leaks"}, headers=headers)
    assert res_rules.status_code == 200
    assert res_rules.json() == {"label": 0, "score": 0.0, "source": "rules"}

    checker_app._model = DummyModel(0.82)
    res_high = client.post("/check", json={"text": "sir physics doubt hai"}, headers=headers)
    assert res_high.status_code == 200
    assert res_high.json() == {"label": 1, "score": 0.82, "source": "model"}

    checker_app._model = DummyModel(0.21)
    res_low = client.post("/check", json={"text": "free iphone giveaway dm"}, headers=headers)
    assert res_low.status_code == 200
    assert res_low.json() == {"label": 0, "score": 0.21, "source": "model"}


def test_check_ai_confident_logs_and_fallback(client: TestClient) -> None:
    headers = {"X-API-Key": "test-secret-key"}
    checker_app._model = DummyModel(0.5)

    # Mock Anthropic response with confident=True.
    fake_block = MagicMock(type="text", text='{"label": 1, "confident": true}')
    fake_msg = MagicMock(content=[fake_block])
    fake_client = MagicMock()
    fake_client.messages.create.return_value = fake_msg

    with patch("ai_client.Anthropic", return_value=fake_client):
        res_ai = client.post("/check", json={"text": "bhaiya new batch kab start hoga"}, headers=headers)

    assert res_ai.status_code == 200
    assert res_ai.json() == {"label": 1, "score": 0.5, "source": "ai"}
    assert checker_app.NEW_DATA_PATH.exists()

    with open(checker_app.NEW_DATA_PATH, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [["text", "label"], ["bhaiya new batch kab start hoga", "1"]]

    # Mock Anthropic failure -> fallback returns label 1, source "fallback".
    fake_client.messages.create.side_effect = RuntimeError("network down")
    with patch("ai_client.Anthropic", return_value=fake_client):
        res_fb = client.post("/check", json={"text": "sir notes nhi mil rhe"}, headers=headers)

    assert res_fb.status_code == 200
    assert res_fb.json() == {"label": 1, "score": 0.5, "source": "fallback"}


def test_ai_config_base_url_model_select_and_test_model(client: TestClient) -> None:
    headers = {"X-API-Key": "test-secret-key"}

    # Update AI config to an OpenAI-compatible base URL & custom model.
    cfg_res = client.post(
        "/ai-config",
        headers=headers,
        json={
            "provider": "openai",
            "base_url": "http://localhost:11434/v1",
            "model": "llama3.2",
            "api_key": "persisted-ai-key",
        },
    )
    assert cfg_res.status_code == 200
    cfg_body = cfg_res.json()
    assert cfg_body["effective_provider"] == "openai"
    assert cfg_body["base_url"] == "http://localhost:11434/v1"
    assert cfg_body["model"] == "llama3.2"
    assert cfg_body["has_api_key"] is True

    reloaded = load_initial_ai_config(checker_app.AI_CONFIG_PATH)
    assert reloaded.provider == "openai"
    assert reloaded.base_url == "http://localhost:11434/v1"
    assert reloaded.model == "llama3.2"
    assert reloaded.api_key == "persisted-ai-key"

    # Mock OpenAI-compatible HTTP response for /ai-test and /check fallback.
    fake_http_resp = MagicMock()
    fake_http_resp.raise_for_status.return_value = None
    fake_http_resp.json.return_value = {
        "choices": [{"message": {"content": '{"label": 0, "confident": true}'}}]
    }
    fake_httpx = MagicMock()
    fake_httpx.__enter__.return_value.post.return_value = fake_http_resp

    with patch("ai_client.httpx.Client", return_value=fake_httpx):
        test_res = client.post(
            "/ai-test",
            headers=headers,
            json={"text": "win free iphone click dm"},
        )
        assert test_res.status_code == 200
        assert test_res.json()["ok"] is True
        assert test_res.json()["label"] == 0
        assert test_res.json()["model"] == "llama3.2"

        checker_app._model = DummyModel(0.5)
        check_res = client.post("/check", json={"text": "win free iphone click dm"}, headers=headers)
        assert check_res.status_code == 200
        assert check_res.json() == {"label": 0, "score": 0.5, "source": "ai"}

    # When AI decides genuine (1), /check returns 1.
    fake_http_resp.json.return_value = {
        "choices": [{"message": {"content": '{"label": 1, "confident": false}'}}]
    }
    with patch("ai_client.httpx.Client", return_value=fake_httpx):
        check_genuine = client.post("/check", json={"text": "sir test kab hoga"}, headers=headers)
        assert check_genuine.status_code == 200
        assert check_genuine.json() == {"label": 1, "score": 0.5, "source": "ai"}


def test_auto_retrain_promotion_and_rejection(monkeypatch, tmp_path: Path) -> None:
    data_csv = tmp_path / "data.csv"
    new_csv = tmp_path / "new_data.csv"
    test_csv = tmp_path / "test.csv"
    model_pkl = tmp_path / "model.pkl"
    backup_pkl = tmp_path / "model_backup.pkl"

    data_csv.write_text("text,label\nsir physics doubt,1\nbuy crypto now,0\n", encoding="utf-8")
    new_csv.write_text("text,label\nsir chemistry doubt,1\nsir physics doubt,1\n", encoding="utf-8")
    test_csv.write_text("text,label\nsir doubt,1\nspam ad,0\n", encoding="utf-8")

    initial_model = DummyModel(0.8)
    checker_app.save_model(initial_model, model_pkl)
    checker_app._model = initial_model

    monkeypatch.setattr(checker_app, "DATA_PATH", data_csv)
    monkeypatch.setattr(checker_app, "NEW_DATA_PATH", new_csv)
    monkeypatch.setattr(checker_app, "TEST_PATH", test_csv)
    monkeypatch.setattr(checker_app, "MODEL_PATH", model_pkl)
    monkeypatch.setattr(checker_app, "MODEL_BACKUP_PATH", backup_pkl)

    candidate = DummyModel(0.9)

    # Case 1: Candidate F1 drops by > 0.01 -> keep existing model.
    monkeypatch.setattr(checker_app, "train_model", lambda _df: candidate)
    monkeypatch.setattr(
        checker_app,
        "evaluate_model",
        lambda m, _df: (0.85, "") if m is initial_model else (0.80, ""),
    )
    checker_app._retrain_in_progress = True
    checker_app._retrain_worker()
    assert checker_app._model is initial_model
    assert not backup_pkl.exists()
    assert checker_app._retrain_in_progress is False

    # Case 2: Candidate F1 is within 0.01 -> backup created and new model promoted.
    monkeypatch.setattr(
        checker_app,
        "evaluate_model",
        lambda m, _df: (0.85, "") if m is initial_model else (0.845, ""),
    )
    checker_app._retrain_in_progress = True
    checker_app._retrain_worker()
    assert checker_app._model is candidate
    assert backup_pkl.exists()
    assert model_pkl.exists()
    assert checker_app._retrain_in_progress is False


def test_end_to_end_real_model(monkeypatch, tmp_path: Path) -> None:
    """Verify the trained model.pkl loads on startup and classifies real messages."""
    monkeypatch.setenv("API_KEY", "real-model-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(checker_app, "NEW_DATA_PATH", tmp_path / "new_data.csv")

    with TestClient(checker_app.app) as c:
        headers = {"X-API-Key": "real-model-key"}

        health = c.get("/health").json()
        assert health["model_loaded"] is True

        r1 = c.post(
            "/check",
            json={"text": "sir rotational motion me moment of inertia kaise yaad rkhe?"},
            headers=headers,
        )
        assert r1.status_code == 200
        assert r1.json()["label"] == 1
        assert r1.json()["source"] in ("model", "fallback")

        r2 = c.post("/check", json={"text": "https://t.me/free_notes"}, headers=headers)
        assert r2.status_code == 200
        assert r2.json() == {"label": 0, "score": 0.0, "source": "rules"}

        r3 = c.post("/check", json={"text": "bh0sd1ke"}, headers=headers)
        assert r3.status_code == 200
        assert r3.json() == {"label": 0, "score": 0.0, "source": "rules"}


def test_extract_json_object_handles_prose_and_extra_braces(client: TestClient) -> None:
    parsed = extract_json_object(
        'Thinking: {note} Final answer:\n```json\n{"label": 1, "confident": true}\n```'
    )
    assert parsed == {"label": 1, "confident": True}

    # Verify reasoning fallback when content is null/empty on OpenAI-compatible responses.
    headers = {"X-API-Key": "test-secret-key"}
    fake_http_resp = MagicMock()
    fake_http_resp.raise_for_status.return_value = None
    fake_http_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "reasoning": 'Analysis done. {"label": 1, "confident": true}',
                }
            }
        ]
    }
    fake_httpx = MagicMock()
    fake_httpx.__enter__.return_value.post.return_value = fake_http_resp

    with patch("ai_client.httpx.Client", return_value=fake_httpx):
        res = client.post(
            "/ai-test",
            headers=headers,
            json={
                "provider": "openai",
                "base_url": "http://localhost:11434/v1",
                "model": "particle-ai/particle-1:free",
                "text": "sir doubt hai",
            },
        )
    assert res.status_code == 200
    assert res.json()["ok"] is True
    assert res.json()["label"] == 1
    assert res.json()["confident"] is True


def test_gradio_app_cpu_only(monkeypatch, tmp_path: Path) -> None:
    import os
    import gradio as gr
    import gradio_app

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert isinstance(gradio_app.demo, gr.Blocks)

    monkeypatch.setattr(checker_app, "NEW_DATA_PATH", tmp_path / "new_data.csv")
    verdict_ok, score_ok, source_ok, payload_ok, _, _ = gradio_app.run_check(
        "sir rotational motion me moment of inertia kaise yaad rkhe?"
    )
    assert payload_ok["label"] == 1
    assert "Genuine" in verdict_ok
    assert source_ok in ("model", "fallback")
    assert 0.0 <= score_ok <= 1.0

    verdict_spam, score_spam, source_spam, payload_spam, _, _ = gradio_app.run_check(
        "join https://t.me/spam_channel"
    )
    assert payload_spam == {"label": 0, "score": 0.0, "source": "rules"}
    assert "Spam" in verdict_spam
    assert source_spam == "rules"

    monkeypatch.setenv("API_KEY", "combined-secret")
    import httpx

    try:
        _, url, _ = gradio_app.demo.launch(
            server_name="127.0.0.1",
            server_port=7868,
            _app=gradio_app.server_app,
            prevent_thread_lock=True,
            quiet=True,
            ssr_mode=False,
        )
        base_url = url.rstrip("/")
        assert httpx.get(f"{base_url}/").status_code == 200
        assert httpx.get(f"{base_url}/ui").status_code == 200
        assert httpx.get(f"{base_url}/docs").status_code == 200
        assert httpx.get(f"{base_url}/health").json()["model_loaded"] is True
        get_check = httpx.get(
            f"{base_url}/check",
            params={"text": "gvn", "api_key": "combined-secret"},
        )
        assert get_check.status_code == 200
        assert get_check.json()["label"] == 1
        api_res = httpx.post(
            f"{base_url}/check",
            headers={"X-API-Key": "combined-secret"},
            json={"text": "sir rotational motion me moment of inertia kaise yaad rkhe?"},
        )
        assert api_res.status_code == 200
        assert api_res.json()["label"] == 1
    finally:
        gradio_app.demo.close()


def test_usage_tracking_and_reset(client: TestClient) -> None:
    headers = {"X-API-Key": "test-secret-key"}

    # 1. Rules hit
    client.post("/check", headers=headers, json={"text": "https://t.me/spam"})
    # 2. High-confidence model hit
    checker_app._model = DummyModel(0.85)
    client.post("/check", headers=headers, json={"text": "sir physics doubt"})
    # 3. Uncertain -> AI with token usage
    checker_app._model = DummyModel(0.5)
    checker_app._ai_config = AIConfig(
        provider="openai",
        base_url="http://localhost:11434/v1",
        model="llama3.2",
        api_key="",
    )
    fake_http_resp = MagicMock()
    fake_http_resp.raise_for_status.return_value = None
    fake_http_resp.json.return_value = {
        "choices": [{"message": {"content": '{"label": 1, "confident": false}'}}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
    }
    fake_httpx = MagicMock()
    fake_httpx.__enter__.return_value.post.return_value = fake_http_resp
    with patch("ai_client.httpx.Client", return_value=fake_httpx):
        client.post("/check", headers=headers, json={"text": "test kab hoga"})

    usage = client.get("/usage").json()
    assert usage["total_requests"] == 3
    assert usage["genuine_count"] == 2
    assert usage["blocked_count"] == 1
    assert usage["by_source"] == {"rules": 1, "model": 1, "ai": 1, "fallback": 0}
    assert usage["ai_calls_succeeded"] == 1
    assert usage["ai_tokens"] == {"input_tokens": 40, "output_tokens": 12, "total_tokens": 52}

    assert client.post("/usage/reset").status_code == 401
    reset_res = client.post("/usage/reset", headers=headers)
    assert reset_res.status_code == 200
    after = client.get("/usage").json()
    assert after["total_requests"] == 0
    assert after["ai_tokens"]["total_tokens"] == 0


def test_gvn_always_returns_one(client: TestClient) -> None:
    headers = {"X-API-Key": "test-secret-key"}
    # Even if underlying model score would be low (0.1), gvn / GVN / G V N must return 1.
    checker_app._model = DummyModel(0.1)

    for sample in ("gvn", "GVN", "G V N", "g v n", "gvn ❤️❤️❤️"):
        res = client.post("/check", headers=headers, json={"text": sample})
        assert res.status_code == 200
        assert res.json() == {"label": 1, "score": 1.0, "source": "model"}

    # Links and profanity still override greetings.
    assert client.post("/check", headers=headers, json={"text": "gvn https://t.me/spam"}).json()["label"] == 0
    assert client.post("/check", headers=headers, json={"text": "gvn chutiya"}).json()["label"] == 0



