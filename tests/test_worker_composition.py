from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from navilake.workers.composition import _load_json_mapping_from_file


def test_load_json_mapping_from_file_resolves_relative_to_project_root() -> None:
    project_root = Path(__file__).resolve().parents[1]
    unique_name = f"test_profile_{uuid4().hex}.json"
    target_path = project_root / unique_name
    target_path.write_text('{"profile": {"model": "stub"}}', encoding="utf-8")
    try:
        data = _load_json_mapping_from_file(unique_name, setting_name="test_setting")
    finally:
        target_path.unlink(missing_ok=True)
    assert data == {"profile": {"model": "stub"}}
