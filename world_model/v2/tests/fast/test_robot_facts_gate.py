"""Gate of proposer/robot_facts.py (plan series A1, 11-20): every number the proposer's robot / skill cards state is read from its source, and its tag is written in the source.

  test_values_equal_source     each fact's value equals a fresh, independent read of its source (constants re-imported by name; MJCF ranges re-read from the file)
  test_tag_word_on_source_line the tag word (MEASURED / MODEL / ASSUMED; DATASHEET = the word OFFICIAL, robots/nero_arm/config.py MANUAL) is on the source line of the constant, or in the
                               contiguous block of at most 4 non-blank lines directly above it; MJCF joint ranges are MODEL (compiled model); a JSON card is MEASURED and has the key.
"""
import importlib
import json
import pathlib
import re

import pytest

from world_model.v2.proposer import robot_facts as RF

V2 = pathlib.Path(RF.V2)
REPO = V2.parents[1]


def _mod(path):
    return importlib.import_module("world_model.v2." + path[:-3].replace("/", "."))


def _fresh(name):
    """an independent read of fact `name` (not through the getter)."""
    src = {n: s for n, _, _, _, s in RF.FACTS}[name]
    f, const = src.split(":")
    if name.startswith("arm_joint") and name.endswith("_range_rad"):
        import mujoco
        i = int(name[len("arm_joint"):-len("_range_rad")])
        m = mujoco.MjModel.from_xml_path(str(REPO / "assets_nero" / "nero_arm_nyugrip.xml"))
        return [round(float(x), 7) for x in m.jnt_range[m.joint(f"joint{i}").id]]
    if name == "base_measured_peak_accel_by_cmd":
        p = _mod(f).BASE_ACCEL_CARD
        card = {} if p is None else json.load(open(p))["commands"]
        return {k: dict(n=v["n"], **{kind: dict(a_lin_m_s2=j["a_lin"], alpha_rad_s2=j["alpha"], w_rad_s=j["w"]) for kind, j in v["joint"].items()})
                for k, v in card.items() if v.get("usable")}
    if name == "base_command_box":
        return _mod(f).BASE_COMMAND_BOX_RULE
    m = _mod(f)
    if name == "base_route_max_segments":                  # no cap (USER 11-24) is shown to the model as "any"
        v = getattr(m, const)
        return "any" if v is None else v
    if name.startswith("arm_joint_speed"):
        return list(m.MANUAL["joint_speed_deg_s"])
    if name == "arm_payload_kg_per_arm":
        return m.MANUAL["payload_kg"]
    if name == "arm_reach_m":
        return m.MANUAL["reach_m"]
    if name == "arm_joint_torque_limit_Nm":
        return [float(m.TAU_MJCF_NM)] * 7
    if name == "base_steer_rate_max_rad_s":
        return m.Limits.__dataclass_fields__["steer_rate_max"].default
    if name in ("base_yor_max_vel", "base_yor_max_accel"):
        return [float(x) for x in getattr(m, const)]
    if name.startswith("claw_jaw_gap"):
        from world_model.v2.robots.nero_arm import nyu_gripper as N
        return round(float(m.jaw_gap_m(0.0 if name.endswith("open_m") else N.THETA_MAX_RAD)), 4)
    if name.startswith("step_") and name.endswith(("dz_m", "dx_m", "dy_m")):
        skill, arg = name.split("_")[1], name.split("_")[2]
        return list(m.STEP_SKILLS[skill][arg])
    if name == "lift_end_lateral_offset_range_m":
        return [float(min(m.DY_GRID)), float(max(m.DY_GRID))]
    if name == "room_cameras":
        return list(m.GEOM_CAMERAS)
    return getattr(m, const)


@pytest.mark.parametrize("name", [n for n, *_ in RF.FACTS])
def test_values_equal_source(name):
    got = RF.facts()[name]["value"]
    want = _fresh(name)
    assert got == want, (name, got, want)


def test_facts_shape():
    fs = RF.facts()
    assert len(fs) == len(RF.FACTS) == len({n for n, *_ in RF.FACTS})
    for n, f in fs.items():
        assert set(f) == {"value", "unit", "tag", "src"} and f["tag"] in ("MEASURED", "MODEL", "ASSUMED", "DATASHEET") and ":" in f["src"], n


def _window(path, const):
    lines = (V2 / path).read_text().splitlines()
    pat = re.compile(rf"^\s*(def\s+)?{re.escape(const)}\b\s*(:[^=]*)?(=|\()")
    for i, ln in enumerate(lines):
        if pat.match(ln):
            j = i
            while j > 0 and i - j < 4 and lines[j - 1].strip():
                j -= 1
            tail = lines[i + 1:i + 4] if ln.lstrip().startswith("def ") else []
            return "\n".join(lines[j:i + 1] + tail)
    raise AssertionError(f"{path}: no statement for {const}")


@pytest.mark.parametrize("name,tag,src", [(n, t, s) for n, _, _, t, s in RF.FACTS])
def test_tag_word_on_source_line(name, tag, src):
    path, const = src.split(":")
    if path.startswith("assets_nero/"):                      # compiled MJCF: MODEL, the joint must exist in the file
        assert tag == "MODEL" and f'name="{const}"' in (REPO / path).read_text(), name
        return
    if path.endswith(".json"):                               # a MEASURED card: the key exists
        assert tag == "MEASURED" and const in json.load(open(V2 / path)), name
        return
    word = {"DATASHEET": "OFFICIAL"}.get(tag, tag)
    win = _window(path, const)
    assert re.search(rf"\b{word}\b", win), f"{name}: tag {tag} not near {src}\n{win}"
