import asyncio
import hashlib
import hmac
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import server.main as commenter_main
from server.ai_engine import InstaViralAIEngine
from server.instagram_service import InstagramGraphAPI


class TestInstaViralAI(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_instaviral.db")
        self._orig_db = commenter_main.DB_FILE
        commenter_main.DB_FILE = self.db_path
        commenter_main.init_db()
        commenter_main.instagram_service._recent_comment_ids.clear()
        commenter_main.instagram_service._user_last_dm_ts.clear()
        self.client = TestClient(commenter_main.app)
        self.engine = InstaViralAIEngine(brand_name="Jasper Store", default_price="300,000 so'm")

    def tearDown(self):
        commenter_main.DB_FILE = self._orig_db
        self.tmpdir.cleanup()

    def test_root_and_health(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "active")
        self.assertIn("InstaViral AI", data["service"])
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_no_hardcoded_verify_token_fallback(self):
        with open(commenter_main.__file__, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("jasper_instaviral_token_2026", src)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("META_VERIFY_TOKEN", None)
            res = self.client.get(
                "/webhook?hub.mode=subscribe&hub.challenge=abc&hub.verify_token=jasper_instaviral_token_2026"
            )
            self.assertEqual(res.status_code, 503)

    def test_webhook_verification_handshake(self):
        with patch.dict(os.environ, {"META_VERIFY_TOKEN": "env-verify-secret"}, clear=False):
            bad = self.client.get("/webhook?hub.mode=subscribe&hub.challenge=test_12345&hub.verify_token=wrong")
            self.assertEqual(bad.status_code, 403)

            good = self.client.get(
                "/webhook?hub.mode=subscribe&hub.challenge=test_12345&hub.verify_token=env-verify-secret"
            )
            self.assertEqual(good.status_code, 200)
            self.assertEqual(good.text, "test_12345")

    def test_webhook_post_hmac_signature(self):
        payload_bytes = json.dumps({
            "entry": [{
                "changes": [{
                    "field": "comments",
                    "value": {
                        "id": "cmt_1001",
                        "text": "Narxi qancha?",
                        "from": {"id": "user_55", "username": "ali_test"},
                        "media": {"id": "media_77"},
                    },
                }]
            }]
        }).encode("utf-8")

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("META_APP_SECRET", None)
            unset = self.client.post("/webhook", content=payload_bytes, headers={"Content-Type": "application/json"})
            self.assertEqual(unset.status_code, 503)

        secret = "test_meta_app_secret_987"
        valid_sig = "sha256=" + hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()

        with patch.dict(os.environ, {"META_APP_SECRET": secret}, clear=False):
            missing = self.client.post("/webhook", content=payload_bytes, headers={"Content-Type": "application/json"})
            self.assertEqual(missing.status_code, 403)

            bad = self.client.post(
                "/webhook",
                content=payload_bytes,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=deadbeef"},
            )
            self.assertEqual(bad.status_code, 403)

            ok = self.client.post(
                "/webhook",
                content=payload_bytes,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": valid_sig},
            )
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json()["processed_count"], 1)

            dup = self.client.post(
                "/webhook",
                content=payload_bytes,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": valid_sig},
            )
            self.assertEqual(dup.status_code, 200)
            self.assertEqual(dup.json()["processed_count"], 0)

    def test_settings_auth_and_no_token_leak(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("INSTAVIRAL_API_KEY", None)
            self.assertEqual(self.client.get("/api/settings").status_code, 503)
            self.assertEqual(self.client.post("/api/settings", json={"brand_name": "X"}).status_code, 503)

        with patch.dict(
            os.environ,
            {
                "INSTAVIRAL_API_KEY": "viral-admin-key",
                "META_VERIFY_TOKEN": "secret-verify-val",
                "META_APP_SECRET": "secret-app-val",
            },
            clear=False,
        ):
            self.assertEqual(self.client.get("/api/settings").status_code, 401)
            self.assertEqual(
                self.client.post(
                    "/api/settings",
                    json={"brand_name": "Safe Brand", "access_token": "EAAG_super_secret_token_value"},
                    headers={"X-API-Key": "viral-admin-key"},
                ).status_code,
                200,
            )
            res = self.client.get("/api/settings", headers={"Authorization": "Bearer viral-admin-key"})
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertNotIn("access_token", data)
            self.assertNotIn("verify_token", data)
            self.assertNotIn("EAAG_super_secret_token_value", json.dumps(data))
            self.assertNotIn("secret-verify-val", json.dumps(data))
            self.assertTrue(data["has_access_token"])
            self.assertTrue(data["has_verify_token"])
            self.assertTrue(data["has_app_secret"])

    def test_history_limit_cap_and_cors(self):
        self.assertEqual(self.client.get("/api/comments/history?limit=0").status_code, 422)
        self.assertEqual(self.client.get("/api/comments/history?limit=201").status_code, 422)
        self.assertEqual(self.client.get("/api/comments/history?limit=10").status_code, 200)

        cors_mw = next(m for m in commenter_main.app.user_middleware if m.cls.__name__ == "CORSMiddleware")
        self.assertNotIn("*", cors_mw.kwargs.get("allow_origins", []))
        self.assertTrue(cors_mw.kwargs.get("allow_credentials"))

    def test_pricing_compliment_shipping_intents(self):
        res = self.engine.generate_reply("Assalomu alaykum narxi qancha?", username="ali_99")
        self.assertEqual(res["intent"], "PRICING")
        self.assertTrue(res["send_dm"])
        self.assertIn("300,000 so'm", res["reply_text"])

        comp = self.engine.generate_reply("Video daxshat chiqibdi zo'r 🔥", username="dilnoza")
        self.assertEqual(comp["intent"], "COMPLIMENT")
        self.assertEqual(comp["sentiment"], "POSITIVE")

        ship = self.engine.generate_reply("Samarqandga dastavka bormi?", username="jasur")
        self.assertEqual(ship["intent"], "SHIPPING_LOCATION")

    def test_process_comment_and_analytics_api(self):
        response = self.client.post("/api/comments/process", json={
            "username": "shoxrux_pro",
            "comment_text": "Qayerdan sotib olsak bo'ladi?",
            "media_id": "reels_123",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["analysis"]["intent"], "PURCHASE_INTENT")

        analytics = self.client.get("/api/analytics")
        self.assertEqual(analytics.status_code, 200)
        self.assertIn("total_comments_processed", analytics.json())

    def test_async_dm_cooldown(self):
        svc = InstagramGraphAPI(access_token="", dm_cooldown_sec=60.0)
        first = asyncio.run(svc.send_direct_message("u_1", "Hello"))
        second = asyncio.run(svc.send_direct_message("u_1", "Again"))
        self.assertTrue(first["success"])
        self.assertFalse(second["success"])
        self.assertEqual(second["skipped"], "COOLDOWN")


if __name__ == "__main__":
    unittest.main()
