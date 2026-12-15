"""Versioned prompts for the model calls: one `vN.toml` per version, never edited after release.

Release rule: a new version replaces `RELEASED` only if its extraction eval on dev does not regress against
the released version's run (`python -m evals.compare <released run> <new run>` exits 0). Rollback is setting
`RELEASED` back to the previous version; `INVOICE_AGENT_PROMPTS=vN` overrides it for one process.
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

from pydantic import BaseModel

RELEASED = "v2"
PROMPT_VERSION_ENV = "INVOICE_AGENT_PROMPTS"

_DIR = Path(__file__).parent


class UnknownPromptVersionError(ValueError):
    """No prompt file for the requested version."""


class PromptSet(BaseModel, frozen=True):
    """One version's text; templates take `str.format` fields."""

    version: str
    read_system: str
    read: str  # {notes}, {text}
    read_notes: str  # {hints}
    locate_system: str
    locate: str  # {numbered}, {values}


def available_versions() -> list[str]:
    """Oldest first."""
    return sorted((p.stem for p in _DIR.glob("v*.toml")), key=lambda v: int(v[1:]))


def load_prompts(version: str | None = None) -> PromptSet:
    """The given version, else the env override, else `RELEASED`."""
    version = version or os.environ.get(PROMPT_VERSION_ENV) or RELEASED
    path = _DIR / f"{version}.toml"
    if not re.fullmatch(r"v\d+", version) or not path.is_file():
        raise UnknownPromptVersionError(f"prompt version {version!r} not found; have {available_versions()}")
    return PromptSet(version=version, **tomllib.loads(path.read_text(encoding="utf-8")))
