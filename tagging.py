"""Validated authored tags and Chroma-friendly metadata projection."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

TAG_MANIFEST_NAME = "tags.json"
TAG_MANIFEST_VERSION = 3
TAG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9:_-]*$")
FILTER_TAG_PREFIXES = ("granularity:", "epistemic:", "visibility:", "subject:")


def normalize_tags(values: Any, location: str) -> list[str]:
    if not isinstance(values, list):
        raise ValueError(f"{location}: tags must be a list")
    tags = []
    seen = set()
    for value in values:
        if not isinstance(value, str):
            raise ValueError(f"{location}: tags must be strings")
        tag = value.strip().lower()
        if not TAG_PATTERN.fullmatch(tag):
            raise ValueError(
                f"{location}: invalid tag {value!r}; use lowercase letters, numbers, ':', '_' or '-'"
            )
        if tag not in seen:
            tags.append(tag)
            seen.add(tag)
    return tags


def decode_tags(value: Any, location: str) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise ValueError(f"{location}: tags must be a JSON list") from exc
    if not isinstance(value, list):
        raise ValueError(f"{location}: tags must be a JSON list")
    return normalize_tags(value, location)


def encode_tags(tags: list[str]) -> str:
    return json.dumps(tags, ensure_ascii=True, separators=(",", ":")) if tags else ""


def tag_metadata_key(tag: str) -> str:
    return "tag_" + re.sub(r"[^a-z0-9]+", "_", tag).strip("_")


def is_filter_tag(tag: str) -> bool:
    return tag.startswith(FILTER_TAG_PREFIXES)


def validate_tag_roles(tags: list[str], location: str) -> None:
    unknown_signals = [tag for tag in tags if ":" in tag and not is_filter_tag(tag)]
    if unknown_signals:
        raise ValueError(f"{location}: unknown filter tag prefixes: {unknown_signals}")


def build_tag_metadata(value: Any, location: str) -> dict[str, str | bool]:
    tags = decode_tags(value, location)
    validate_tag_roles(tags, location)
    if not tags:
        return {}
    result: dict[str, str | bool] = {"tags": encode_tags(tags)}
    keys = {}
    for tag in (tag for tag in tags if is_filter_tag(tag)):
        key = "filter_" + tag_metadata_key(tag)
        previous = keys.get(key)
        if previous is not None and previous != tag:
            raise ValueError(f"{location}: tags {previous!r} and {tag!r} map to the same metadata key")
        keys[key] = tag
        result[key] = True
    return result


def discover_tag_assignments(root: Path, documents: set[Path]) -> dict[Path, list[str]]:
    root = root.resolve()
    known_documents = {path.resolve() for path in documents}
    assignments: dict[Path, list[str]] = {}
    for manifest in sorted(root.rglob(TAG_MANIFEST_NAME)):
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{manifest}: cannot read tag instructions: {exc}") from exc
        if not isinstance(payload, dict) or set(payload) != {"version", "files"}:
            raise ValueError(f"{manifest}: expected only 'version' and 'files'")
        if payload["version"] != TAG_MANIFEST_VERSION:
            raise ValueError(f"{manifest}: unsupported tag manifest version {payload['version']!r}")
        files = payload["files"]
        if not isinstance(files, dict):
            raise ValueError(f"{manifest}: 'files' must be an object")
        for reference, instruction in files.items():
            location = f"{manifest}:{reference}"
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"{manifest}: file references must be nonempty strings")
            if not isinstance(instruction, dict) or set(instruction) != {"tags"}:
                raise ValueError(f"{location}: expected only a 'tags' list")
            manifest_root = manifest.parent.resolve()
            target = (manifest_root / Path(reference)).resolve()
            if target != manifest_root and manifest_root not in target.parents:
                raise ValueError(f"{location}: referenced source must stay below the manifest folder")
            if target not in known_documents:
                raise ValueError(f"{location}: referenced source document does not exist")
            if target in assignments:
                raise ValueError(f"{location}: source document already has tag instructions")
            tags = normalize_tags(instruction["tags"], location)
            validate_tag_roles(tags, location)
            assignments[target] = tags
    return assignments
