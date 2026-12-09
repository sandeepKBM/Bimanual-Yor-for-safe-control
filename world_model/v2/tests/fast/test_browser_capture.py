"""pure parts of validate/browser_capture.py (no chrome, no server)."""
import pytest

from world_model.v2.backends.house.teleop.web import inputs as IN
from world_model.v2.runs.house.teleop.validate import browser_capture as BC


def test_all_app_key_codes_known():
    for code in list(IN.KBD_AXES) + list(IN.KBD_EVENTS) + ["Slash"]:
        ev = BC.key_event(code, True)
        assert ev["code"] == code and ev["windowsVirtualKeyCode"] > 0


def test_key_event_details():
    assert BC.key_event("KeyW", True)["key"] == "w" and BC.key_event("KeyW", True)["text"] == "w"
    assert BC.key_event("KeyW", False)["type"] == "keyUp" and "text" not in BC.key_event("KeyW", False)
    assert BC.key_event("Enter", True)["key"] == "Enter"
    with pytest.raises(ValueError):
        BC.key_params("F13")


def test_parse_size():
    assert BC.parse_size("1600x1000") == (1600, 1000)


def test_box_click_point_matches_hitbox_scaling():
    rect = dict(left=10, top=20, width=1280, height=720)             # 2x the 640x360 frame
    x, y = BC.box_click_point([100, 50, 200, 150], [640, 360], rect)
    assert (x, y) == (10 + 300, 20 + 200)


def test_frame_schedule_dup_and_drop():
    idx, dup, drop = BC.frame_schedule([0.0, 0.5, 0.52, 0.54, 2.0], 10)       # idle gap 0.54..2.0, burst at 0.5
    assert idx[0] == 0 and idx[-1] == 4 and len(idx) == 21
    assert idx[5] == 1 and idx[6] == 3 and idx[10] == 3          # latest frame <= tick
    assert dup > 0 and drop == 1                                  # frame 2 is never the latest at a tick
    assert BC.frame_schedule([], 10) == ([], 0, 0)
    idx, _, _ = BC.frame_schedule([0.0], 10, t_end=1.0)                         # trailing hold to t_end
    assert len(idx) == 11


def test_heading_cmd():
    assert BC.heading_cmd([0, 0, 0], [5, 0]) == {"KeyW"}
    assert BC.heading_cmd([0, 0, 0], [0, 5]) == {"KeyQ"}                         # goal to the left: turn CCW
    assert BC.heading_cmd([0, 0, 0], [0, -5]) == {"KeyE"}
    assert BC.heading_cmd([0, 0, 0], [0.1, 0]) == set()
    assert BC.heading_cmd([0, 0, 0], [5, 0.5]) == {"KeyW", "KeyQ"}
