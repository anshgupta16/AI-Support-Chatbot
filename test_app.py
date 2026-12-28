import os
from fastapi.testclient import TestClient

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")
os.environ["ADMIN_TOKEN"] = "super-secret-admin-token"

import main  # noqa: E402


def test_health():
    with TestClient(main.app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["chunks"] >= 1


def test_static_greeting_zero_tokens():
    with TestClient(main.app) as client:
        res = client.post("/chat", json={"message": "hi", "history": []})
        assert res.status_code == 200
        assert "Hi! How can I help you today?" in res.text


def test_off_topic_cutoff_zero_tokens():
    with TestClient(main.app) as client:
        res = client.post("/chat", json={"message": "zzzzunrelatedwordxyz", "history": []})
        assert res.status_code == 200
        assert "don't have that in my knowledge base" in res.text
        assert "wa.me/" in res.text


def test_lead_and_csv_sanitization():
    with TestClient(main.app) as client:
        res = client.post(
            "/lead",
            json={"name": "=CMD|calc", "email": "test@example.com", "notes": "+123"},
        )
        assert res.status_code == 201

        unauth = client.get("/admin/leads")
        assert unauth.status_code == 401

        csv_res = client.get(
            "/admin/leads?format=csv",
            headers={"X-Admin-Token": "super-secret-admin-token"},
        )
        assert csv_res.status_code == 200
        assert "'=CMD|calc" in csv_res.text
        assert "'+123" in csv_res.text


def test_admin_dashboard_and_analytics():
    with TestClient(main.app) as client:
        page = client.get("/admin")
        assert page.status_code == 200
        assert "AI Chatbot Admin Dashboard" in page.text

        analytics = client.get(
            "/admin/analytics",
            headers={"X-Admin-Token": "super-secret-admin-token"},
        )
        assert analytics.status_code == 200
        assert "feedback" in analytics.json()
        assert "unanswered" in analytics.json()
