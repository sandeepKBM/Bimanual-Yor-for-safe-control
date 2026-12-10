"""static UI consistency tests (text parsing only; no browser, no sim).  python -m pytest -q world_model/v2/tests/fast/test_static_ui.py"""
import os
import re
import shutil
import subprocess

import pytest

from world_model.v2.backends.house.teleop.web import inputs as IN

V2 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # .../world_model/v2
STATIC = os.path.join(V2, "house", "teleop", "web", "static")      # the browser assets stay in house/teleop/web/static
HTML = open(os.path.join(STATIC, "index.html")).read()
JS = open(os.path.join(STATIC, "app.js")).read()
SERVER = open(os.path.join(V2, "runs", "house", "teleop", "web", "server.py")).read()
CODE_RE = re.compile(r"^(Key[A-Z]|Digit\d|Arrow\w+|Page\w+|Space|Escape|Enter|Backspace|Slash)$")


def _controls_codes():
    blk = JS[JS.index("// CONTROLS-BEGIN"):JS.index("// CONTROLS-END")]
    return set(re.findall(r'"([A-Za-z0-9]+)"', blk)) & {c for c in re.findall(r'"([A-Za-z0-9]+)"', blk) if CODE_RE.match(c)}


def _toggle_key():
    return re.search(r'const TOGGLE_KEY = "(\w+)"', JS).group(1)


def test_every_looked_up_id_exists():
    ids = set(re.findall(r'\bid="([^"]+)"', HTML))
    looked = set(re.findall(r'getElementById\("([^"]+)"\)', JS))
    for m in re.finditer(r'for \(const id of \[([^\]]*)\]', JS):
        looked |= set(re.findall(r'"([^"]+)"', m.group(1)))
    # ids that app.js creates itself inside innerHTML strings
    created = set(re.findall(r'\bid="([^"]+)"', "".join(re.findall(r"`[^`]*`", JS))))
    missing = looked - ids - created
    assert not missing, f"app.js looks up ids absent from index.html: {sorted(missing)}"


def test_reference_keys_exist_in_inputs():
    mapped = set(IN.KBD_AXES) | set(IN.KBD_EVENTS)
    bad = _controls_codes() - mapped
    assert not bad, f"controls reference lists keys that inputs.py does not map: {sorted(bad)}"


def test_every_mapped_key_in_reference():
    mapped = set(IN.KBD_AXES) | set(IN.KBD_EVENTS)
    missing = mapped - _controls_codes()
    assert not missing, f"mapped keys missing from the controls reference: {sorted(missing)}"


def test_toggle_key_unmapped_and_never_forwarded():
    k = _toggle_key()
    assert k not in IN.KBD_AXES and k not in IN.KBD_EVENTS
    assert k not in _controls_codes()
    # the keydown handler returns on the toggle key before held.add; keyup likewise
    kd = JS[JS.index('window.addEventListener("keydown"'):]
    assert kd.index("TOGGLE_KEY") < kd.index("held.add(e.code)")
    assert re.search(r'addEventListener\("keyup".*TOGGLE_KEY.*return;.*held\.delete', JS)
    # toggling and window blur both send an all-released input
    assert re.search(r"function toggleControls\(\) \{\s*clearAll\(\);", JS)
    assert 'window.addEventListener("blur", clearAll)' in JS


def test_input_message_unchanged():
    assert 'type: "input", src: "kbd", seq: s, t: Date.now(), keys: focus ? [...held] : [], focus' in JS


def test_pad_reference_mentions_real_pad_buttons():
    # standard-mapping names for the buttons inputs.py binds
    assert set(IN.PAD_EVENTS.values()) >= {"grasp", "release", "shield_toggle", "arm", "disarm", "camera_next", "inset_toggle", "tuck", "carry"}
    for word in ("Start", "Back", "LB", "A / B", "right stick click", "left stick click", "D-pad"):
        assert word in JS


def test_css_is_served_or_inline():
    # the server routes only / and /app.js; a linked style.css would 404, so CSS must stay inline
    links = re.findall(r'<link[^>]+href="([^"]+)"', HTML)
    served = {"/app.js"}
    for href in links:
        assert href in served or href.startswith("http"), f"{href} is not served by server.py"
    if os.path.exists(os.path.join(STATIC, "style.css")):
        assert "style.css" in HTML and 'routes.get("/style.css")' in SERVER
    assert "<style>" in HTML


def test_viz_contract_consumed():
    for tok in ("hello.viz", "tel.viz", "cmap", "tau_s", "draw_min", "ref"):
        assert tok in JS


def test_pick_query_hud():
    # pick-by-name: text box + button in the pick panel, the message both ways, ambiguous candidates click through pick_select
    for i in ("pick_q", "pick_q_go", "pick_q_out"):
        assert f'id="{i}"' in HTML and f'"{i}"' in JS
    assert HTML.index('id="pick"') < HTML.index('id="pick_q"') < HTML.index('id="lang"')
    assert 'type: "pick_query", text:' in JS and 'm.type === "pick_query_result"' in JS
    assert re.search(r'function onPickQuery.*?AMBIGUOUS.*?type: "pick_select", id: c\.id', JS, re.S)
    assert 'qi.addEventListener("focus", () => { clearAll(); })' in JS      # stop held keys before typing


def test_pick_reach_hud():
    # "Can I pick it?" button next to the pick-by-name box, the message both ways, an answer line
    for i in ("pick_q_reach", "pick_reach_out"):
        assert f'id="{i}"' in HTML and f'"{i}"' in JS
    assert HTML.index('id="pick_q_go"') < HTML.index('id="pick_q_reach"') < HTML.index('id="pick_q_out"') < HTML.index('id="pick_reach_out"') < HTML.index('id="lang"')
    assert 'type: "pick_reach", text:' in JS and 'm.type === "pick_reach_result"' in JS
    assert re.search(r'function onPickReach.*?"YES".*?"NO".*?UNKNOWN', JS, re.S)


def test_path_query_hud():
    # "Path clear?" button next to the reach button, the message both ways, an answer line below the reach answer line
    for i in ("pick_q_path", "path_out"):
        assert f'id="{i}"' in HTML and f'"{i}"' in JS
    assert HTML.index('id="pick_q_reach"') < HTML.index('id="pick_q_path"') < HTML.index('id="pick_q_out"') < HTML.index('id="pick_reach_out"') < HTML.index('id="path_out"') < HTML.index('id="lang"')
    assert 'type: "path_query", text:' in JS and 'm.type === "path_query_result"' in JS
    assert re.search(r'function onPathQuery.*?"YES".*?"NO".*?UNKNOWN.*?static map at query time', JS, re.S)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not on PATH")
def test_node_check():
    r = subprocess.run(["node", "--check", os.path.join(STATIC, "app.js")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
