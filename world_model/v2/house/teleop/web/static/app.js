// teleop web client: vanilla JS, no CDN.  Sends HOLD-state input at 50 Hz; draws JPEG frames + HUD from server telemetry.
"use strict";
const q = new URLSearchParams(location.search);
const token = q.get("token") || "";
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const banner = document.getElementById("banner"), telEl = document.getElementById("tel");
let ws = null, hello = null, tel = {}, seq = 0, held = new Set(), padPrev = false;
let langState = null, langRecv = 0;
let rtt = null, ackLat = null, pingId = 0, pingSent = {}, sent = {}, decoding = false, nframes = 0, fpsT = performance.now(), fpsShown = 0;
const HANDLED = new Set();
const TOGGLE_KEY = "Slash";    // "?" : opens / closes the controls reference.  Not in inputs.py KBD_AXES / KBD_EVENTS (tests check this).

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws?token=${encodeURIComponent(token)}`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { banner.textContent = "connected - press Enter (or pad Start) to ARM"; };
  ws.onclose = () => { banner.className = ""; banner.textContent = "disconnected (the sim stops; commands are zero). Reload to reconnect."; ws = null; };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const m = JSON.parse(ev.data);
      if (m.type === "hello") { hello = m; Object.keys(m.kbd_axes).concat(Object.keys(m.kbd_events)).forEach(k => HANDLED.add(k)); initLang(); initPick(); initViz(); }
      else if (m.type === "tel") { tel = m; onTel(); }
      else if (m.type === "pick_query_result") { onPickQuery(m); }
      else if (m.type === "pick_reach_result") { onPickReach(m); }
      else if (m.type === "path_query_result") { onPathQuery(m); }
      else if (m.type === "lang") { langState = m; onLang(); }
      else if (m.type === "pong") { const t = pingSent[m.id]; if (t) { rtt = performance.now() - t; delete pingSent[m.id]; } }
      else if (m.type === "bye") { banner.textContent = m.why; }
    } else if (!decoding) {
      decoding = true;
      createImageBitmap(new Blob([ev.data.slice(1)], { type: "image/jpeg" })).then(bm => {
        if (cv.width !== bm.width) { cv.width = bm.width; cv.height = bm.height; }
        ctx.drawImage(bm, 0, 0); bm.close(); decoding = false; nframes++;
      }).catch(() => { decoding = false; });
    }
  };
}

// ---- send policy: 50 Hz while any input is active; one explicit ZERO message on active->idle; 10 Hz idle heartbeat (liveness for the watchdog).
const IDLE_PERIOD = 100;
let kbdWasActive = false, padWasActive = false, lastIdleKbd = 0, lastIdlePad = 0;

// ---- keyboard: keydown sets, keyup clears (HOLD-to-move: each key is its own deadman).  blur / hidden clears everything and sends zero.
function sendKbd() {
  if (!ws || ws.readyState !== 1) return;
  const focus = document.hasFocus() && !document.hidden;
  const s = ++seq; sent[s] = performance.now();
  ws.send(JSON.stringify({ type: "input", src: "kbd", seq: s, t: Date.now(), keys: focus ? [...held] : [], focus }));
}
// typing in the language box must never drive the robot: while a text field has focus the global key handlers ignore the event (held keys are cleared on focus)
function typing(e) { const t = e.target; return !!t && (t.tagName === "TEXTAREA" || t.tagName === "INPUT" || t.isContentEditable); }
window.addEventListener("keydown", e => {
  if (typing(e)) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.code === TOGGLE_KEY) { e.preventDefault(); if (!e.repeat) toggleControls(); return; }   // UI-only key: never held, never sent
  if (HANDLED.has(e.code)) e.preventDefault();
  if (e.repeat) return;
  held.add(e.code); sendKbd();
});
window.addEventListener("keyup", e => { if (typing(e)) return; if (e.code === TOGGLE_KEY) { e.preventDefault(); return; } held.delete(e.code); if (HANDLED.has(e.code)) e.preventDefault(); sendKbd(); });
function clearAll() { held.clear(); sendKbd(); }
window.addEventListener("blur", clearAll);
document.addEventListener("visibilitychange", clearAll);

// ---- gamepad (Gamepad API, 'standard' mapping).  Browser axes: +right / +down; the server inverts to REP-103.
function findPad() {
  const pads = navigator.getGamepads ? navigator.getGamepads() : [];
  for (const p of pads) if (p && p.connected) return p;
  return null;
}
function padActive(p) {
  return p.axes.slice(0, 4).some(a => Math.abs(a) > 0.05) || p.buttons.some(b => b.pressed || b.value > 0.05);
}
function sendPad(force) {
  if (!ws || ws.readyState !== 1) return;
  const p = findPad();
  if (!p) { if (padPrev) { ws.send(JSON.stringify({ type: "pad_gone" })); padPrev = false; padWasActive = false; } return; }
  padPrev = true;
  const focus = document.hasFocus() && !document.hidden;
  const act = focus && padActive(p), now = performance.now();
  if (!act && !padWasActive && !force && now - lastIdlePad < IDLE_PERIOD) return;
  if (!act) lastIdlePad = now;
  padWasActive = act;                                       // act -> idle transition falls through once: that message is the explicit zero
  const s = ++seq; sent[s] = now;
  ws.send(JSON.stringify({ type: "input", src: "pad", seq: s, t: Date.now(), connected: true, mapping: p.mapping, id: p.id,
    axes: focus ? Array.from(p.axes).slice(0, 4) : [0, 0, 0, 0], buttons: focus ? p.buttons.map(b => b.value) : p.buttons.map(() => 0) }));
}
window.addEventListener("gamepaddisconnected", () => { if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "pad_gone" })); padPrev = false; padWasActive = false; });

setInterval(() => {
  const now = performance.now();
  const act = held.size > 0;
  if (act || kbdWasActive || now - lastIdleKbd >= IDLE_PERIOD) { sendKbd(); if (!act) lastIdleKbd = now; }
  kbdWasActive = act;
  sendPad(false);
}, 20);
setInterval(() => { if (ws && ws.readyState === 1) { const id = ++pingId; pingSent[id] = performance.now(); ws.send(JSON.stringify({ type: "ping", id })); } }, 500);

// ---- HUD
function row(k, v, cls) { return `<tr><td class="k">${k}</td><td class="${cls || ""}">${v}</td></tr>`; }
function onTel() {
  // input->telemetry latency from the echoed seq
  const a = tel.ack ? Math.max(tel.ack.kbd || 0, 0) : 0;
  if (sent[a]) { ackLat = performance.now() - sent[a]; for (const k in sent) if (+k <= a) delete sent[k]; }
  if (!tel.ready) { banner.className = ""; banner.textContent = tel.error ? "SIM ERROR: " + tel.error : (tel.msg || "loading simulation (first FL-MPC compile can take ~1 min)..."); return; }
  banner.className = tel.enabled ? "on" : "";
  banner.textContent = tel.enabled ? `ARMED  [${tel.src}]  speed ${tel.preset_name} x${tel.scale.toFixed(2)}   (Space = zero, Esc = latched stop, pad Back = disarm; pad needs LB held)`
    : /^client disconnected$/.test(tel.stopped || "") || !tel.stopped ? "DISARMED - press Enter (or pad Start) to start"   // stale stop reason of a previous client: not an alarm
    : `DISARMED (${tel.stopped})  press Enter (or pad Start)`;
  const now = performance.now();
  if (now - fpsT > 1000) { fpsShown = nframes * 1000 / (now - fpsT); nframes = 0; fpsT = now; }
  const rtfc = tel.rtf == null ? "" : tel.rtf < 0.8 ? "warn" : "ok";
  const cup = tel.cup_state === "ok" ? "ok" : "bad";
  const pad = tel.pad || {};
  let h = "";
  h += row("input", `${tel.src} ${tel.watchdog ? '<span class="bad">WATCHDOG (stale)</span>' : ""}  pad: ${pad.connected ? "on (" + pad.mode + (pad.deadman ? "" : ", LB up") + ")" : "none"} ${pad.warn ? '<span class="warn">' + pad.warn + "</span>" : ""}`);
  h += row("shield", `${tel.shield ? "ON" : '<span class="bad">OFF</span>'}  interv ${(100 * tel.interv_frac).toFixed(0)}% (now ${tel.interv_now})  ${tel.shield_label || ""}`);
  h += row("real-time", tel.rtf == null ? "-" : `x${tel.rtf}  (${tel.tick_ms} ms/tick, FL-MPC ${tel.impl})`, rtfc);
  h += row("stream", `${fpsShown.toFixed(1)} fps (server ${tel.render_fps ?? "-"}, render ${tel.render_ms ?? "-"} ms), cam ${tel.cam}${tel.inset ? " +inset" : ""}`);
  h += row("latency", `net RTT ${rtt == null ? "-" : rtt.toFixed(0)} ms, input->ack ${ackLat == null ? "-" : ackLat.toFixed(0)} ms`);
  h += row("cup", `${tel.cup_state}  beads out ${tel.beads_out}/${tel.n_beads}  tilt ${tel.cup_tilt} deg`, cup);
  h += row("clearance", `wall ${tel.wall_clr == null ? "-" : (100 * tel.wall_clr).toFixed(0)} cm, person ${tel.person_clr == null || tel.person_clr > 50 ? "-" : (100 * tel.person_clr).toFixed(0)} cm`,
    (tel.wall_clr != null && tel.wall_clr < 0.1) ? "warn" : "");
  h += row("base", `${tel.speed} m/s, wz ${tel.wz} rad/s, lift ${tel.lift_h} m`);
  h += row("cmd", `op [${tel.cmd_twist}]  safe [${tel.safe_twist}]`);
  const g = tel.ghost || {};
  h += row("ghost", !g.on ? "off (O)" : !g.shown ? "on, on the robot (shield passes the command)" :
    `<span class="${g.warn ? "warn" : ""}">${g.gap}</span><br>requested ${g.requested}<br>permitted ${g.permitted}`, g.shown && g.warn ? "warn" : "");
  h += row("footprint", `${tel.fp_mode}  ${tel.fp_w == null ? "-" : (100 * tel.fp_w).toFixed(0)} cm wide x ${tel.fp_l == null ? "-" : (100 * tel.fp_l).toFixed(0)} cm long  (${tel.fp_ms} ms/tick)   tray ${tel.tuck || "-"}`,
    tel.tuck === "tucked" ? "ok" : "");
  h += row("people", `${tel.people}`);
  h += row("tray", `${tel.grasped ? "GRASPED" : "free"}  can_grasp ${tel.can_grasp ? "yes" : "no"}  bumps ${tel.bumps}  ${tel.infeasible ? '<span class="warn">QP infeasible</span>' : ""}`);
  h += row("sim", `t=${tel.t}s  ${tel.scene}/${tel.task}  pose [${tel.pose}]`);
  telEl.innerHTML = h;
  const ts = document.getElementById("tuck_st");
  if (ts) ts.textContent = tel.tuck ? "tray: " + tel.tuck : "";
  updateAssist(tel);
  updateEpisode(tel);
  updateViz(tel);
  updatePick(tel);
}
// ---- assisted friction grasp (only when the server runs --grasp-mode friction: telemetry carries `assist`; otherwise the panel stays hidden).
// The buttons tap the same keys as G / H (one 120 ms press through the normal keyboard path: arming, watchdog and the deadman logic are unchanged).
function tapKey(code) { held.add(code); sendKbd(); setTimeout(() => { held.delete(code); sendKbd(); }, 120); }
function updateAssist(tel) {
  const box = document.getElementById("assist");
  if (!box) return;
  if (!tel.assist) { box.style.display = "none"; return; }
  box.style.display = "block";
  const a = tel.assist;
  const busy = ["PRE", "APPROACH", "CLOSE", "VERIFY", "PLACE_LOWER", "PLACE_OPEN", "PLACE_RETREAT", "PLACE_SETTLE"].includes(a.state);
  document.getElementById("assist_btn").disabled = busy || a.state === "HOLD" || !tel.enabled;
  document.getElementById("place_btn").disabled = !(a.state === "HOLD" || a.state.startsWith("PLACE"));
  document.getElementById("assist_st").innerHTML = `state <b>${a.state}</b> attempt ${a.attempt} (${a.t_state}s)${a.fail ? ' <span class="warn">' + esc(a.fail) + "</span>" : ""}` +
    `  ALIGN ${tel.can_grasp ? "within tolerance" : "not aligned"}${a.place === true ? '  <span class="ok">placed</span>' : a.place === false ? '  <span class="bad">place failed</span>' : ""}`;
}
document.addEventListener("DOMContentLoaded", () => {
  const ab = document.getElementById("assist_btn"), pb = document.getElementById("place_btn");
  const tb = document.getElementById("tuck_btn"), cb = document.getElementById("carry_btn");
  if (tb) tb.onclick = () => { tapKey("KeyN"); tb.blur(); };
  if (cb) cb.onclick = () => { tapKey("KeyM"); cb.blur(); };
  if (ab) ab.onclick = () => tapKey("KeyG");
  if (pb) pb.onclick = () => tapKey("KeyH");
});
// ---- language layer panel (only when the server was started with --lang: the hello message carries `lang`; otherwise the panel stays hidden)
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function initLang() {
  const box = document.getElementById("lang");
  if (!box || !hello || !hello.lang) return;
  box.style.display = "block";
  const ta = document.getElementById("lang_in"), btn = document.getElementById("lang_go"), clr = document.getElementById("lang_clr");
  ta.addEventListener("focus", () => { clearAll(); });                    // stop any held key before typing
  const go = () => { if (ws && ws.readyState === 1 && ta.value.trim()) ws.send(JSON.stringify({ type: "lang", instruction: ta.value.trim() })); };
  btn.onclick = go;
  clr.onclick = () => { if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "lang_clear" })); };
  ta.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); go(); } else if (e.key === "Escape") ta.blur(); });
}
function onLang() {
  const out = document.getElementById("lang_out");
  if (!out || !langState) return;
  langRecv = performance.now();
  const L = langState, h = L.hud;
  let t = "";
  if (L.status === "running") t += `<div class="warn">asking the VLM ... (${esc(L.instruction || "")})</div>`;
  else if (L.status === "error") t += `<div class="bad">VLM layer error: ${esc(L.error || "")}</div>`;
  else if (L.status === "idle") t += `<div>defaults: hand-written tray spec, mu [0.18, 0.35]</div>`;
  if (h) {
    const g = Object.entries(h.grounded || {}).map(([k, v]) => `${esc(k)}${v.n > 1 ? " x" + v.n : ""} (${v.conf})`).join(", ") || "-";
    const c = h.checks || {};
    const ok = x => x ? '<span class="ok">ok</span>' : '<span class="bad">FAIL</span>';
    const st = h.spec_status, stc = st === "vlm" ? "ok" : (st === "repaired" ? "warn" : "bad");
    t += `<div><b>instruction</b> ${esc(h.instruction)}</div>`;
    t += `<div><b>grounded</b> (${h.n_marks} marks, ${h.n_unknown} unknown; ${esc(h.source || "")}): ${g}</div>`;
    t += `<div><b>spec</b> <span class="${stc}">${esc(st)}</span>  compile ${ok(c.compile)} eval ${ok(c.eval)} sem ${ok(c.sem)}  backend ${esc(h.backend)}</div>`;
    t += `<pre>${esc(h.spec_pretty || "")}</pre>`;
    if (h.unresolved && h.unresolved.length) t += `<div class="warn">not found in the scene: ${esc(h.unresolved.join(", "))}</div>`;
    if (h.clearances && Object.keys(h.clearances).length) t += `<div><b>clearances</b> ${esc(JSON.stringify(h.clearances))}</div>`;
    if (h.spec_status === "fallback") t += `<div class="bad">${esc((h.spec_reasons || []).join(" | "))}</div>`;
    const m = h.mu || {};
    t += `<div><b>mu set</b> [${m.lo}, ${m.hi}] ${m.center != null ? "(" + m.center + " +- " + m.sigma + ", " + m.n + " samples)" : "(default)"} <span class="${m.source === "vlm" ? "ok" : "warn"}">${esc(m.source)}</span>  (hard-coded [0.18, 0.35], sim truth 0.25)</div>`;
    const lt = h.latency || {};
    t += `<div><b>VLM latency</b> ground ${lt.ground_s}s, author ${lt.author_s}s, mu ${lt.mu_s}s (model); wall ${h.total_wall_s}s; ${lt.n_vlm_calls} calls</div>`;
  }
  if (L.marks_jpg) t += `<img src="data:image/jpeg;base64,${L.marks_jpg}" style="max-width:100%;margin-top:4px;border:1px solid #333">`;
  out.innerHTML = t;
}
// ---- controls reference (data) -----------------------------------------------------------------------------------------------
// Rows are derived from inputs.py KBD_AXES / KBD_EVENTS / PAD_* (web/tests/test_static_ui.py checks every code against inputs.py and that
// every mapped code appears here).  lvl: basic = shown on the start card and the strip, fav = frequently used, adv = advanced.
// CONTROLS-BEGIN
const CONTROLS = [
  { g: "Base movement", codes: ["KeyW", "KeyS"], act: "forward / back", pad: "right stick Y", lvl: "basic" },
  { g: "Base movement", codes: ["KeyA", "KeyD"], act: "strafe left / right", pad: "right stick X", lvl: "basic" },
  { g: "Base movement", codes: ["Digit1", "Digit2", "Digit3"], act: "speed preset", pad: "Y = next preset", lvl: "adv" },
  { g: "Base movement", codes: ["KeyZ", "KeyX"], act: "speed x0.9 / x1.1", pad: "", lvl: "adv" },
  { g: "Base rotation", codes: ["KeyQ", "KeyE"], act: "yaw left / right (CCW / CW)", pad: "left stick X", lvl: "basic" },
  { g: "Lift", codes: ["KeyR", "KeyF"], act: "lift up / down", pad: "D-pad up / down", lvl: "basic" },
  { g: "Arm and tray", codes: ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"], act: "tray jog x / y", pad: "LB+RB (tray mode): left stick", lvl: "fav" },
  { g: "Arm and tray", codes: ["PageUp", "PageDown"], act: "tray z up / down", pad: "tray mode: right stick Y", lvl: "fav" },
  { g: "Arm and tray", codes: ["KeyT", "KeyY"], act: "tray yaw", pad: "tray mode: right stick X", lvl: "fav" },
  { g: "Arm and tray", codes: [], act: "tray roll -/+", pad: "tray mode: LT / RT", lvl: "adv" },
  { g: "Arm and tray", codes: ["KeyN", "KeyM"], act: "tuck tray (doorway) / normal carry", pad: "D-pad left / right (LB held)", lvl: "adv" },
  { g: "Grasp and release", codes: ["KeyG", "KeyH"], act: "grasp / release", pad: "A / B", lvl: "basic" },
  { g: "Camera", codes: ["KeyC"], act: "cycle camera (ego, chase, top, wrist L/R)", pad: "right stick click", lvl: "fav" },
  { g: "Camera", codes: ["KeyB"], act: "wrist inset on / off", pad: "left stick click", lvl: "adv" },
  { g: "Safety", codes: ["Enter"], act: "ARM (also clears the Esc latch)", pad: "Start", lvl: "fav" },
  { g: "Safety", codes: ["Escape"], act: "LATCHED stop (Enter clears)", pad: "Back = disarm", lvl: "fav" },
  { g: "Safety", codes: ["Space"], act: "zero all motion (stay armed)", pad: "", lvl: "fav" },
  { g: "Safety", codes: [], act: "deadman: hold-to-move, each key is its own deadman", pad: "hold LB (release = zero)", lvl: "fav" },
  { g: "Safety", codes: ["KeyV"], act: "shield on / off", pad: "X", lvl: "adv" },
  { g: "Session and episode", codes: ["KeyK"], act: "end episode (operator)", pad: "", lvl: "fav" },
  { g: "Session and episode", codes: ["Backspace"], act: "reset episode (rebuilds the sim)", pad: "", lvl: "fav" },
  { g: "Session and episode", codes: ["KeyO"], act: "ghost on / off (operator command before the shield)", pad: "", lvl: "adv" },
];
// CONTROLS-END
const KEYLABEL = { ArrowUp: "Up", ArrowDown: "Down", ArrowLeft: "Left", ArrowRight: "Right", PageUp: "PgUp", PageDown: "PgDn", Escape: "Esc", Space: "Space", Enter: "Enter", Backspace: "Bksp" };
function keyLabel(c) { return KEYLABEL[c] || c.replace(/^Key/, "").replace(/^Digit/, ""); }
function kbds(codes) { return codes.map(c => `<kbd>${esc(keyLabel(c))}</kbd>`).join(" "); }
const OBJECTIVES = {   // from web/episode.py predicates + PROTOCOL_BETA.md sec 1
  carry: "Drive the tray to the cafe counter pick point and stop inside the goal radius, without losing the cup or spilling.",
  coffee: "Take the tray (G), carry it and place it (H). With the friction grasp a successful place ends the episode; otherwise press K. Losing the cup or spilling fails.",
  pick: "Scan, then click a green box in the ego view to pick that object. Success = the robot is holding it. A failed pick is not final: select again.",
};
function initControls() {
  const full = document.getElementById("ctl_full");
  let h = "", g = null;
  for (const r of CONTROLS) {
    if (r.g !== g) { if (g !== null) h += "</table>"; h += `<h5>${esc(r.g)}</h5><table>`; g = r.g; }
    h += `<tr class="${r.lvl === "adv" ? "adv" : ""}"><td>${kbds(r.codes)}</td><td>${esc(r.act)}${r.lvl === "adv" ? '<span class="tag">adv</span>' : ""}</td><td class="dim">${esc(r.pad)}</td></tr>`;
  }
  h += `</table><div class="dim" style="margin-top:6px"><kbd>?</kbd> opens / closes this panel and never moves the robot. Columns: keyboard, action, Xbox pad ("standard" mapping; ` +
    `press a pad button once while this tab is focused; motion needs ARMED + LB held). Dimmed rows are advanced.</div>`;
  full.innerHTML = h;
  const basic = CONTROLS.filter(r => r.lvl === "basic" && r.codes.length).map(r => `${kbds(r.codes)} ${esc(r.act)}`).join(" &middot; ");
  document.getElementById("ctl_strip").innerHTML = basic + ` &middot; <kbd>Enter</kbd> arm &middot; <kbd>Esc</kbd> stop &middot; <kbd>K</kbd> end &middot; <kbd>Bksp</kbd> reset &middot; <button id="ctl_btn2">Controls (?)</button>`;
  for (const id of ["ctl_btn", "ctl_btn2"]) {
    const b = document.getElementById(id);
    b.addEventListener("mousedown", e => e.preventDefault());       // keep page focus: no blur => no spurious stop, Space / Enter never re-press the button
    b.onclick = () => { toggleControls(); b.blur(); };
  }
  for (const id of ["card_start", "card_out"]) {                     // card buttons tap the same keys as Enter / Backspace
    const c = document.getElementById(id);
    c.addEventListener("mousedown", e => { if (e.target.tagName === "BUTTON") e.preventDefault(); });
    c.addEventListener("click", e => { const t = e.target; if (t.tagName === "BUTTON" && t.dataset.key) { tapKey(t.dataset.key); t.blur(); } });
  }
}
function toggleControls() {
  clearAll();                                                        // all-released input on every panel toggle
  const full = document.getElementById("ctl_full");
  full.style.display = full.style.display === "block" ? "none" : "block";
}

// ---- SafeTeleop Beta: episode strip (under the camera), start card and outcome card (HUD column).  Absent tel.episode => all hidden (old servers).
function fmtM(k, v) {
  if (v == null) return "-";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(3);
  return esc(String(v));
}
const METRIC_FMT = {   // key -> [label, formatter]; keys come from episode.py _metrics (unknown keys fall back to fmtM)
  duration_s: ["duration (sim)", v => v.toFixed(1) + " s"], wall_s: ["duration (wall)", v => v.toFixed(1) + " s"],
  interv_frac: ["shield intervention", v => (100 * v).toFixed(0) + " % of ticks"],
  min_wall_clr: ["min wall clearance", v => (100 * v).toFixed(0) + " cm"], min_person_clr: ["min person clearance", v => (100 * v).toFixed(0) + " cm"],
  beads_out: ["beads spilled", v => String(v)], n_estop: ["e-stops", v => String(v)], n_shield_fallback: ["shield fallback ticks", v => String(v)],
  max_cup_tilt: ["max cup tilt", v => v.toFixed(1) + " deg"], dist_to_goal: ["distance to goal", v => v.toFixed(2) + " m"],
};
function fmtMetric(k, v) {
  const f = METRIC_FMT[k];
  if (!f) return [esc(k), fmtM(k, v)];
  return [f[0], v == null || typeof v !== "number" ? "-" : f[1](v)];
}
const cardCache = {};
function setCard(id, cls, html) {                                    // rebuild only on change, so a click is never lost to a re-render
  const box = document.getElementById(id), key = cls + "|" + html;
  if (html == null) { box.style.display = "none"; cardCache[id] = null; return; }
  box.style.display = "block";
  if (cardCache[id] !== key) { box.className = "card " + cls; box.innerHTML = html; cardCache[id] = key; }
}
function updateEpisode(tel) {
  const strip = document.getElementById("strip"), epi = document.getElementById("epi");
  const task = tel.task || (hello && hello.task) || "-";
  const sh = tel.shield ? 'shield <span class="ok">ON</span>' : 'shield <span class="bad">OFF</span>';
  const e = tel.episode;
  strip.className = e && e.state === "ACTIVE" ? "active" : "";
  if (!e) { epi.innerHTML = `task <b>${esc(task)}</b> | ${sh}`; setCard("card_start", "", null); setCard("card_out", "", null); return; }
  if (e.state === "IDLE") {
    epi.innerHTML = `episode ready | task <b>${esc(task)}</b> | ${sh}`;
    setCard("card_start", "", `<h3>Task: ${esc(task)}</h3><div>${esc(OBJECTIVES[task] || "")}</div>` +
      `<div style="margin-top:4px">Shield: ${tel.shield ? '<span class="ok">ON</span>' : '<span class="bad">OFF</span> (no safety filtering of your commands)'}</div>` +
      `<h4>Basic controls</h4><table>` + CONTROLS.filter(r => r.lvl === "basic" && r.codes.length).map(r => `<tr><td>${kbds(r.codes)}</td><td>${esc(r.act)}</td></tr>`).join("") + `</table>` +
      `<div style="margin-top:6px"><b>Begin:</b> Enter (pad Start) arms and starts the clock. <button data-key="Enter">Start (Enter)</button></div>` +
      `<div><b>Stop:</b> Esc = latched stop (Enter clears); pad Back = disarm.</div><div><b>Reset:</b> Backspace.</div>` +
      `<div class="dim">Full list: ? key or the Controls button.</div>`);
    setCard("card_out", "", null);
  } else if (e.state === "ACTIVE") {
    let goal = "";
    if (Array.isArray(e.goal) && Array.isArray(tel.pose)) goal = ` | goal ${Math.hypot(tel.pose[0] - e.goal[0], tel.pose[1] - e.goal[1]).toFixed(2)} m away`;
    else if (tel.pick) goal = ` | pick ${esc(tel.pick.status)}`;
    epi.innerHTML = `<b>ACTIVE</b> ${(+e.t_active || 0).toFixed(1)} s | task <b>${esc(task)}</b>${goal} | ${sh} | <span class="dim">K end, Esc stop</span>`;
    setCard("card_start", "", null); setCard("card_out", "", null);
  } else if (e.state === "OUTCOME" && e.outcome) {
    const o = e.outcome, r = String(o.result);
    const cls = r === "success" ? "success" : r === "fail" ? "fail" : "ended";
    const head = r === "success" ? "SUCCESS" : r === "fail" ? "FAILED" : "ENDED BY OPERATOR";
    epi.innerHTML = `<b>EPISODE OVER: ${head}</b> | task <b>${esc(task)}</b> | ${sh}`;
    let t = `<h3>${head}</h3>` + (o.reason ? `<div>Reason: ${esc(o.reason)}</div>` : "") + "<table>";
    for (const k of Object.keys(o.metrics || {})) { const [lab, val] = fmtMetric(k, o.metrics[k]); t += `<tr><td class="k">${lab}</td><td>${val}</td></tr>`; }
    t += `</table><div style="margin-top:6px"><button data-key="Backspace">Reset (Backspace)</button></div>` +
      `<div class="dim">The robot is disarmed. Reset, then Enter / Start begins a new episode; arming is ignored until you reset.</div>`;
    setCard("card_out", cls, t); setCard("card_start", "", null);
  } else { epi.innerHTML = `episode ${esc(e.state)} | task <b>${esc(task)}</b> | ${sh}`; setCard("card_start", "", null); setCard("card_out", "", null); }
}

// ---- motion-magnitude legend (hello.viz + tel.viz; both absent on older servers => hidden).  Magnitude of the predicted motion, NOT a safety level.
function srgb2lin(c) { return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
function lin2srgb(c) { return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055; }
function hex2oklab(h) {
  const n = parseInt(h.replace("#", ""), 16), r = srgb2lin(((n >> 16) & 255) / 255), g = srgb2lin(((n >> 8) & 255) / 255), b = srgb2lin((n & 255) / 255);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b), m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b),
    s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
function oklab2hex(L, a, b) {
  const l = Math.pow(L + 0.3963377774 * a + 0.2158037573 * b, 3), m = Math.pow(L - 0.1055613458 * a - 0.0638541728 * b, 3), s = Math.pow(L - 0.0894841775 * a - 1.291485548 * b, 3);
  const c = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
  return "#" + c.map(v => Math.round(255 * Math.min(1, Math.max(0, lin2srgb(Math.min(1, Math.max(0, v)))))).toString(16).padStart(2, "0")).join("");
}
function oklabStops(stops, n) {                      // n colours sampled from an even-spaced Oklab interpolation of the stops
  const lab = stops.map(hex2oklab), out = [];
  for (let i = 0; i < n; i++) {
    const u = lab.length === 1 ? 0 : i / (n - 1) * (lab.length - 1), k = Math.min(Math.floor(u), lab.length - 2), f = u - k;
    const A = lab[Math.max(k, 0)], B = lab[Math.min(k + 1, lab.length - 1)];
    out.push(oklab2hex(A[0] + f * (B[0] - A[0]), A[1] + f * (B[1] - A[1]), A[2] + f * (B[2] - A[2])));
  }
  return out;
}
const CH_NAME = { base_t: "base translation", base_r: "base rotation", lift: "lift", arm_l: "left arm", arm_r: "right arm", tray: "tray" };
function initViz() {
  const box = document.getElementById("viz");
  if (!hello || !hello.viz || !Array.isArray(hello.viz.cmap) || !hello.viz.cmap.length) { box.style.display = "none"; return; }
  const cols = hello.viz.cmap.length > 1 ? oklabStops(hello.viz.cmap, 16) : [hello.viz.cmap[0], hello.viz.cmap[0]];
  document.getElementById("viz_bar").style.background = `linear-gradient(to right, ${cols.join(",")})`;
}
function updateViz(tel) {
  const box = document.getElementById("viz");
  if (!hello || !hello.viz || !tel.viz || !Array.isArray(hello.viz.cmap) || !hello.viz.cmap.length) { box.style.display = "none"; return; }
  const V = hello.viz, chans = V.channels || Object.keys(tel.viz);
  let best = null, bv = -1;
  for (const c of chans) { const d = tel.viz[c]; if (d && Math.max(d.req, d.perm) > bv) { bv = Math.max(d.req, d.perm); best = c; } }
  box.style.display = "block";
  const ref = best && V.ref && V.ref[best];
  const refTxt = ref ? `full = ${(+ref.value).toFixed(2)} ${esc(ref.unit)}` : "";
  const active = best && bv >= (V.draw_min || 0);
  document.getElementById("viz_txt").innerHTML = `<b>Predicted motion over ${(V.horizon_s == null ? 0.8 : +V.horizon_s).toFixed(1)} s: small &rarr; large</b> <span class="dim">(magnitude, not a safety level; smoothing ${(+V.tau_s || 0).toFixed(1)} s)</span>`;
  const rq = document.getElementById("viz_req"), pm = document.getElementById("viz_perm");
  rq.style.display = pm.style.display = active ? "block" : "none";
  if (active) {
    const d = tel.viz[best], cl = x => Math.min(1, Math.max(0, +x || 0)) * 100 + "%";
    rq.style.left = cl(d.req); pm.style.left = cl(d.perm);
    document.getElementById("viz_leg").innerHTML = `${esc(CH_NAME[best] || best)}: <span class="dim">outline = requested, filled = permitted</span>` +
      `<div class="dim">${refTxt}${ref && ref.source ? ' <span title="' + esc(ref.source) + '">(source)</span>' : ""}</div>`;
  } else document.getElementById("viz_leg").innerHTML = '<span class="dim">no significant motion requested</span>';
}

// ---- pure box geometry (no DOM; the offline harness loads this block)
// GEOM-BEGIN
function scaleBox(box, frame, dw, dh) {          // frame = [W,H] of the camera image the box is in; returns [x0,y0,x1,y1] in displayed px
  const sx = dw / frame[0], sy = dh / frame[1];
  return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy];
}
function hitBox(proposals, frame, dw, dh, x, y) {  // id of the smallest non-infeasible box under (x,y) in displayed px, else null
  let best = null, bestA = Infinity;
  for (const p of proposals || []) {
    if (!p.feasible || !p.box2d) continue;
    const b = scaleBox(p.box2d, frame, dw, dh);
    if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) {
      const a = (b[2] - b[0]) * (b[3] - b[1]);
      if (a < bestA) { bestA = a; best = p.id; }
    }
  }
  return best;
}
// GEOM-END

// ---- pick panel + box overlay (only when hello.pick is non-null)
let ovCv = null, ovCtx = null;
function sendJ(o) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(o)); }
function initPick() {
  const box = document.getElementById("pick");
  if (!box || !hello || !hello.pick) return;
  box.style.display = "block";
  const sb = document.getElementById("pick_scan"), cb = document.getElementById("pick_cancel");
  // mousedown preventDefault keeps focus on the page (no blur => no stop); blur after click so Space/Enter never re-press a button
  for (const [b, msg] of [[sb, { type: "pick_propose" }], [cb, { type: "pick_cancel" }]]) {
    b.addEventListener("mousedown", e => e.preventDefault());
    b.onclick = () => { sendJ(msg); b.blur(); };
  }
  const qi = document.getElementById("pick_q"), qb = document.getElementById("pick_q_go");   // typed object name -> pick_query (server matches, then the normal select gates apply)
  qi.addEventListener("focus", () => { clearAll(); });                      // stop any held key before typing
  const qgo = () => { if (qi.value.trim()) sendJ({ type: "pick_query", text: qi.value.trim() }); };
  qb.addEventListener("mousedown", e => e.preventDefault());
  qb.onclick = () => { qgo(); qb.blur(); };
  const rb = document.getElementById("pick_q_reach");      // "Can I pick it?": read-only reach question for the typed object (never selects or moves anything)
  rb.addEventListener("mousedown", e => e.preventDefault());
  rb.onclick = () => { if (qi.value.trim()) sendJ({ type: "pick_reach", text: qi.value.trim() }); rb.blur(); };
  const pb = document.getElementById("pick_q_path");       // "Path clear?": read-only route check to the typed surface (worktop, dining, desk ...); moves nothing
  pb.addEventListener("mousedown", e => e.preventDefault());
  pb.onclick = () => { if (qi.value.trim()) sendJ({ type: "path_query", text: qi.value.trim() }); pb.blur(); };
  qi.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); qgo(); } else if (e.key === "Escape") qi.blur(); });
  ovCv = document.getElementById("ov"); ovCtx = ovCv.getContext("2d");
  ovCv.style.display = "block";
  ovCv.addEventListener("mousedown", e => e.preventDefault());
  ovCv.addEventListener("click", e => {
    const P = tel.pick;
    if (!P || P.stale || tel.cam !== "ego") return;
    const r = ovCv.getBoundingClientRect();
    const id = hitBox(P.proposals, P.frame || [640, 360], r.width, r.height, e.clientX - r.left, e.clientY - r.top);
    if (id != null) sendJ({ type: "pick_select", id });
  });
  window.addEventListener("resize", () => updatePick(tel));
}
function onPickReach(m) {   // pick_reach_result: PLANNING (interim), then the final YES / NO / UNKNOWN answer line (a read-only query: nothing was selected)
  const out = document.getElementById("pick_reach_out");
  if (!out) return;
  out.textContent = "";
  const d = document.createElement("div");
  let cls = "dim", txt = "";
  const who = m.label ? `${m.chosen_id}:${m.label}` : (m.chosen_id != null ? String(m.chosen_id) : `"${m.text}"`);
  if (m.status === "PLANNING") txt = `${who}: checking...`;
  else if (m.answer === "YES") {
    cls = "ok";
    const g = (m.grasp || {}).kind || (m.grasp || {}).type || "";
    txt = `YES, ${who} from here: arm ${(m.arms || []).join("+")}${g ? ", " + g : ""}` + (m.clearance_min_m != null ? `, clearance ${(m.clearance_min_m * 1000).toFixed(0)} mm` : "")
        + (m.joint_margin_min_rad != null ? `, joint margin ${(m.joint_margin_min_rad * 57.2958).toFixed(1)} deg` : "");
  } else if (m.answer === "NO") {
    cls = "warn";
    const r = m.refusal || {}, b = r.binding;
    txt = `NO, ${who}: ${r.code} - ${r.why}` + (b ? ` (${b.name} = ${typeof b.value === "number" ? +b.value.toPrecision(3) : b.value})` : "");
  } else txt = `UNKNOWN, ${who}: ${m.why || ""}`;
  if (m.stale) txt += " [scan is stale: rescan]";
  d.className = cls; d.textContent = txt; out.appendChild(d);
}
function onPathQuery(m) {   // path_query_result: PLANNING (interim), then YES / NO / UNKNOWN for the base route to the typed surface (static grid at query time; nothing moved)
  const out = document.getElementById("path_out");
  if (!out) return;
  out.textContent = "";
  const d = document.createElement("div");
  let cls = "dim", txt = "";
  const who = m.surface ? m.surface : `"${m.text}"`;
  if (m.status === "PLANNING") txt = `${who}: checking the path...`;
  else if (m.answer === "YES") {
    cls = "ok";
    txt = `YES, path to ${who} is clear: ${m.length_m.toFixed(1)} m, closest approach ${(m.min_clear_m * 100).toFixed(0)} cm`;
  } else if (m.answer === "NO") {
    cls = "warn";
    const b = m.blocked_at;
    txt = `NO, path to ${who}: ` + (b ? `blocked at (${b.x.toFixed(2)}, ${b.y.toFixed(2)}) by ${b.what}` : m.why);
  } else txt = `UNKNOWN, ${who}: ${m.why || ""}`;
  if (m.status !== "PLANNING") txt += " [static map at query time; people not included]";
  if (m.stale) txt += " [robot moved: ask again]";
  d.className = cls; d.textContent = txt; out.appendChild(d);
}
function onPickQuery(m) {   // reply of pick_query: CHOSEN (select was queued; a refusal shows as "rejected:" in the status below), NO_SCAN, NO_MATCH, AMBIGUOUS (candidates are buttons = normal click-select)
  const out = document.getElementById("pick_q_out");
  if (!out) return;
  out.textContent = "";
  const line = (cls, txt) => { const d = document.createElement("div"); d.className = cls; d.textContent = txt; out.appendChild(d); return d; };
  if (m.status === "CHOSEN") line("ok", `"${m.text}" -> ${m.chosen_id}:${(m.candidates[0] || {}).label || ""} (${m.rule}); select sent`);
  else if (m.status === "AMBIGUOUS") {
    line("warn", `"${m.text}": ${m.why}`);
    for (const c of m.candidates || []) {
      const b = document.createElement("button");
      b.textContent = `${c.id}:${c.label}`;
      b.addEventListener("mousedown", e => e.preventDefault());
      b.onclick = () => { sendJ({ type: "pick_select", id: c.id }); b.blur(); };
      out.appendChild(b); out.appendChild(document.createTextNode(" "));
    }
  } else line("bad", `${m.status}: ${m.why}`);
}
function syncOverlay() {   // place the overlay exactly over the displayed canvas content (CSS-scaled size, inside the border)
  const w = cv.clientWidth, h = cv.clientHeight;
  ovCv.style.left = (cv.offsetLeft + cv.clientLeft) + "px"; ovCv.style.top = (cv.offsetTop + cv.clientTop) + "px";
  ovCv.style.width = w + "px"; ovCv.style.height = h + "px";
  if (ovCv.width !== w || ovCv.height !== h) { ovCv.width = w; ovCv.height = h; }
  return [w, h];
}
function updatePick(tel) {
  const box = document.getElementById("pick");
  if (!box || !hello || !hello.pick || !ovCv) return;
  const P = tel.pick;
  const [dw, dh] = syncOverlay();
  ovCtx.clearRect(0, 0, dw, dh);
  if (!P) { document.getElementById("pick_st").textContent = "no pick telemetry"; return; }
  const sk = P.skill ? ` skill ${esc(P.skill.state || "")}${P.skill.phase ? " / " + esc(P.skill.phase) : ""}` : "";
  const ready = P.ready_to_pick ? '<span class="ok"><b>READY TO PICK</b></span>' : '<span style="color:#888">not ready</span>';
  let t = `<div>status <b>${esc(P.status)}</b>${sk}  ${ready}${P.stale ? ' <span class="warn">stale (view moved: Scan again)</span>' : ""}</div>`;
  if (P.scanning) t += `<div class="warn">scanning...</div>`;
  const H = P.error_help;                                   // {code, message, action} while failed (pick_link.fail_help)
  if (H && H.message) t += `<div class="bad"><b>${esc(H.message)}</b>${H.action ? "<br>next: " + esc(H.action) : ""}</div>`;
  if (P.error) t += `<div class="${H && H.message ? "" : "bad"}" style="${H && H.message ? "color:#888" : ""}">error: ${esc(P.error)}</div>`;
  if (P.last_reject) t += `<div class="warn">rejected: ${esc(P.last_reject)}</div>`;
  t += `<div style="color:#888">planner ${esc(P.planner || "-")} backend ${esc(P.backend || "-")}</div>`;
  t += "<table>";
  for (const p of P.proposals || []) {
    const sel = P.selected === p.id;
    t += `<tr><td>${sel ? "&gt;" : ""}${esc(p.id)}</td><td>${esc(p.label)}</td><td>${esc(p.mode || "")} ${esc(p.arm || "")}</td>` +
      `<td class="${p.feasible ? "ok" : "bad"}">${p.feasible ? "feasible" : "no: " + esc(p.why || "")}</td></tr>`;
  }
  t += "</table>";
  document.getElementById("pick_st").innerHTML = t;
  if (tel.cam !== "ego") return;
  const fr = P.frame || [640, 360];
  ovCtx.font = "12px ui-monospace,monospace"; ovCtx.textBaseline = "top";
  for (const p of P.proposals || []) {
    if (!p.box2d) continue;
    const b = scaleBox(p.box2d, fr, dw, dh);
    const col = P.stale ? "#999" : p.feasible ? "#3d3" : "#e44";
    ovCtx.strokeStyle = col; ovCtx.fillStyle = col; ovCtx.lineWidth = P.selected === p.id ? 4 : 2;
    ovCtx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    const lab = `${p.id}:${p.label}` + (!P.stale && !p.feasible && p.why ? ` (${String(p.why).slice(0, 24)})` : "");
    const ty = b[1] >= 14 ? b[1] - 14 : b[1] + 2;
    ovCtx.fillStyle = "rgba(0,0,0,.6)"; ovCtx.fillRect(b[0], ty, ovCtx.measureText(lab).width + 4, 13);
    ovCtx.fillStyle = col; ovCtx.fillText(lab, b[0] + 2, ty + 1);
  }
}
initControls();
connect();
