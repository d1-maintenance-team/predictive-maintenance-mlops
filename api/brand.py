"""Single source of truth for the project brand constants (§13.5.3 + §14)."""

from __future__ import annotations

import json
from pathlib import Path

_BRAND_PATH = Path(__file__).resolve().parents[1] / "config" / "brand.json"
_BRAND = json.loads(_BRAND_PATH.read_text(encoding="utf-8"))

PROJECT_NAME: str = _BRAND["name"]
PROJECT_SLOGAN: str = _BRAND["slogan"]
PROJECT_SLOGAN_FR: str = _BRAND["slogan_fr"]
PROJECT_SUBTITLE_FR: str = _BRAND["subtitle"]
PROJECT_SUBTITLE_EN: str = _BRAND["subtitle_en"]
TEAM_NAMES: list[str] = list(_BRAND["team"])
INSTITUTION: str = _BRAND["institution"]
TEAM_LINE: str = f"{PROJECT_NAME} · {' · '.join(TEAM_NAMES)} · {INSTITUTION}"
