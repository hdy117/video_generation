"""Tests for the 51-class caption bank."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from videogen.data.captions import CLASS_NAMES, TEMPLATES, CaptionBank


def test_has_all_51_ucf101_classes() -> None:
    assert len(CLASS_NAMES) == 51
    assert CLASS_NAMES[0] == "ApplyEyeMakeup"
    assert CLASS_NAMES[6] == "BasketballDunk"
    assert CLASS_NAMES[33] == "PlayingCello"
    assert CLASS_NAMES[-1] == "WritingOnBoard"


def test_every_class_gets_canonical_phrase_plus_templates() -> None:
    bank = CaptionBank()

    for class_name in CLASS_NAMES:
        prompts = bank.prompts_for(class_name)
        assert len(prompts) >= 1 + len(TEMPLATES)
        assert len(set(prompts)) == len(prompts)
        assert all(prompt.strip() for prompt in prompts)
        assert all(prompt == prompt.strip() for prompt in prompts)


def test_templates_expand_the_canonical_phrase() -> None:
    bank = CaptionBank()
    prompts = bank.prompts_for("PlayingCello")

    assert "a person playing the cello" in prompts
    for prompt in prompts[1:]:
        assert "a person playing the cello" in prompt


def test_unknown_class_is_rejected() -> None:
    with pytest.raises(KeyError, match="UnknownClass"):
        CaptionBank().prompts_for("UnknownClass")


def test_all_prompts_covers_every_class() -> None:
    prompts_by_class = CaptionBank().all_prompts()

    assert set(prompts_by_class) == set(CLASS_NAMES)
    assert sum(len(prompts) for prompts in prompts_by_class.values()) == 51 * (
        1 + len(TEMPLATES)
    )


def test_write_json_contains_classes_templates_and_prompts(tmp_path: Path) -> None:
    path = tmp_path / "captions.json"

    CaptionBank().write_json(path, CLASS_NAMES)

    payload = json.loads(path.read_text())
    assert payload["class_names"] == list(CLASS_NAMES)
    assert payload["templates"] == list(TEMPLATES)
    assert payload["prompts"]["PlayingCello"][0] == "a person playing the cello"
