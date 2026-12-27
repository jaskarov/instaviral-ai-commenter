import logging
import os
import time
from collections import OrderedDict
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger("instagram_service")


class InstagramGraphAPI:
    """Async Instagram Graph API client with bounded per-user cooldown and dedupe.

    Meta Messaging Policy note:
    - Comment private replies are restricted to a single reply per comment within
      7 days of the comment.
    - Subsequent outbound DMs require the user to reply first (opening Meta's
      24-hour customer messaging window / opt-in). Do not send unsolicited bulk DMs.
    """

    def __init__(
        self,
        access_token: Optional[str] = None,
        page_id: Optional[str] = None,
        dm_cooldown_sec: float = 3600.0,
        max_tracked_entries: int = 1000,
    ):
        self.access_token = (access_token if access_token is not None else os.getenv("INSTAGRAM_ACCESS_TOKEN", "")).strip()
        self.page_id = (page_id if page_id is not None else os.getenv("INSTAGRAM_PAGE_ID", "")).strip()
        self.base_url = "https://graph.facebook.com/v19.0"
        self.dm_cooldown_sec = dm_cooldown_sec
        self.max_tracked_entries = max_tracked_entries
        self._recent_comment_ids: OrderedDict[str, float] = OrderedDict()
        self._user_last_dm_ts: OrderedDict[str, float] = OrderedDict()

    @property
    def is_configured(self) -> bool:
        return bool(self.access_token and len(self.access_token) > 20)

    def _record_bounded(self, store: OrderedDict, key: str, now: float) -> None:
        store[key] = now
        store.move_to_end(key)
        while len(store) > self.max_tracked_entries:
            store.popitem(last=False)

    def should_process_comment(self, comment_id: str) -> bool:
        if not comment_id:
            return False
        if comment_id in self._recent_comment_ids:
            return False
        self._record_bounded(self._recent_comment_ids, comment_id, time.monotonic())
        return True

    def can_send_dm(self, recipient_id: str) -> bool:
        if not recipient_id:
            return False
        now = time.monotonic()
        last_ts = self._user_last_dm_ts.get(recipient_id)
        if last_ts is not None and (now - last_ts) < self.dm_cooldown_sec:
            return False
        return True

    async def reply_to_comment(self, comment_id: str, message: str) -> Dict[str, Any]:
        if not self.is_configured:
            logger.info("[SIMULATION] Replying to comment %s", comment_id)
            return {
                "success": True,
                "mode": "SIMULATION",
                "id": f"sim_reply_{comment_id}",
                "message": message,
            }

        url = f"{self.base_url}/{comment_id}/replies"
        headers = {"Authorization": f"Bearer {self.access_token}"}
        payload = {"message": message}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
            data = resp.json() if resp.content else {}
            if resp.status_code == 200 and "id" in data:
                return {"success": True, "mode": "LIVE", "id": data["id"]}
            logger.warning("Meta comment reply failed: status=%s comment_id=%s", resp.status_code, comment_id)
            return {"success": False, "mode": "LIVE", "status_code": resp.status_code, "error": data}
        except httpx.HTTPError as exc:
            logger.error("Meta comment reply HTTP error for comment_id=%s: %s", comment_id, type(exc).__name__)
            return {"success": False, "mode": "LIVE", "error": type(exc).__name__}

    async def send_direct_message(self, recipient_id: str, message: str) -> Dict[str, Any]:
        # Enforce bounded per-user cooldown to avoid spam and stay within Meta opt-in/window policy.
        if not self.can_send_dm(recipient_id):
            logger.info("Skipping DM due to per-user cooldown: recipient_id=%s", recipient_id)
            return {
                "success": False,
                "mode": "LIVE" if self.is_configured else "SIMULATION",
                "skipped": "COOLDOWN",
                "recipient_id": recipient_id,
            }

        now = time.monotonic()
        if not self.is_configured:
            self._record_bounded(self._user_last_dm_ts, recipient_id, now)
            logger.info("[SIMULATION] Sending Direct Message to %s", recipient_id)
            return {
                "success": True,
                "mode": "SIMULATION",
                "recipient_id": recipient_id,
                "message": message,
            }

        url = f"{self.base_url}/me/messages"
        headers = {"Authorization": f"Bearer {self.access_token}"}
        payload = {
            "recipient": {"id": recipient_id},
            "message": {"text": message},
        }
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
            data = resp.json() if resp.content else {}
            if resp.status_code == 200:
                self._record_bounded(self._user_last_dm_ts, recipient_id, now)
                return {"success": True, "mode": "LIVE", "data": data}
            logger.warning("Meta DM failed: status=%s recipient_id=%s", resp.status_code, recipient_id)
            return {"success": False, "mode": "LIVE", "status_code": resp.status_code, "error": data}
        except httpx.HTTPError as exc:
            logger.error("Meta DM HTTP error for recipient_id=%s: %s", recipient_id, type(exc).__name__)
            return {"success": False, "mode": "LIVE", "error": type(exc).__name__}
