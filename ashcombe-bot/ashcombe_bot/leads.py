"""Hand-off of qualified leads to the sales team (JSON Lines file; swap for a CRM/webhook in production)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)


class JsonlLeadSink:
    def __init__(self, path: Path | str):
        self.path = Path(path)

    def __call__(self, lead: dict) -> None:
        record = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **lead}
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:  # never break the chat because the hand-off failed
            log.error("Could not store lead: %s", exc)
