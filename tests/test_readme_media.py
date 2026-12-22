"""The README, scripts/render_readme_media.py and docs/images/readme name the same media."""

import importlib.util
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "docs" / "images" / "readme"


@pytest.fixture(scope="module")
def media():
    pytest.importorskip("playwright")
    spec = importlib.util.spec_from_file_location("render_readme_media", ROOT / "scripts/render_readme_media.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def made_by(media) -> set[str]:
    names = {f"{n}.webp" for n in [*media.SHOTS, *media.LIVE]}
    names |= {f"{n}.mp4" for n in media.CLIPS}
    return names | {f"{n}.webp" for n, c in media.CLIPS.items() if c["loop"]}


def test_readme_media_exists_and_can_be_reshot(media):
    used = set(re.findall(r"docs/images/readme/([\w.-]+\.(?:webp|mp4|png|jpg|gif))", (ROOT / "README.md").read_text()))
    assert used, "the README shows no pictures"
    assert not {n for n in used if not (MEDIA / n).is_file()}
    assert used == made_by(media)


def test_camera_moves_are_continuous(media):
    for name, c in media.CLIPS.items():
        for p in c["parts"]:
            times = media.part_times(p)
            assert times[0] == p["t0"] and times[-1] < p["t1"]
            assert all(b > a for a, b in zip(times, times[1:]))
            for t, cam in p["cams"]:
                if "off" in cam:
                    assert math.dist(media.camera_at(p["cams"], t)["off"], cam["off"]) < 1e-9, name


def test_slow_motion_adds_frames(media):
    fast = media.part("x", 0.0, 1.0, {})
    slow = media.part("x", 0.0, 1.0, {}, slow=2.0)
    assert len(media.part_times(fast)) == 24
    assert len(media.part_times(slow)) == 48
