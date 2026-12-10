/**
 * Starfall — cinematic Lunar descent UI (obs-space canvas + /v1/lunar API).
 * Physics ticks over HTTP; paint runs on rAF with eased lerp for flowy motion.
 */

const API = "";

const els = {
  canvas: document.getElementById("stage"),
  overlay: document.getElementById("overlay"),
  overlayMsg: document.getElementById("overlay-msg"),
  overlaySub: document.getElementById("overlay-sub"),
  banner: document.getElementById("api-banner"),
  apiDot: document.getElementById("api-dot"),
  apiPill: document.getElementById("api-pill"),
  return: document.getElementById("stat-return"),
  steps: document.getElementById("stat-steps"),
  outcome: document.getElementById("stat-outcome"),
  livePill: document.getElementById("live-pill"),
  diffPill: document.getElementById("diff-pill"),
  modelPill: document.getElementById("model-pill"),
  caption: document.getElementById("stage-caption"),
  hudReturn: document.getElementById("hud-return"),
  hudAlt: document.getElementById("hud-alt"),
  hudVx: document.getElementById("hud-vx"),
  hudVy: document.getElementById("hud-vy"),
  hudAtt: document.getElementById("hud-att"),
  btnPlay: document.getElementById("btn-play"),
  btnPause: document.getElementById("btn-pause"),
  btnReset: document.getElementById("btn-reset"),
  btnAgain: document.getElementById("btn-again"),
  btnAgent: document.getElementById("btn-agent"),
  btnHuman: document.getElementById("btn-human"),
  btnStd: document.getElementById("btn-std"),
  btnHard: document.getElementById("btn-hard"),
  thrust: document.getElementById("thrust-pad"),
};

const ctx = els.canvas.getContext("2d");
const stars = Array.from({ length: 140 }, () => ({
  x: Math.random(),
  y: Math.random() * 0.72,
  r: Math.random() * 1.35 + 0.2,
  a: Math.random() * 0.55 + 0.15,
}));

const dust = [];

/** Obs y = lander center. Pad is ≈−0.09 (LEG_DOWN). Feet drawn to match. */
const FOOT_OBS = 0.09;

const viz = {
  x: 0,
  y: 1.2,
  angle: 0,
  vx: 0,
  vy: 0,
  action_name: "noop",
  leg_left: false,
  leg_right: false,
  pad_x1: -0.1,
  pad_x2: 0.1,
  pad_y: -FOOT_OBS,
};

const target = { ...viz };

const state = {
  sessionId: null,
  mode: "agent",
  difficulty: "hard",
  running: false,
  busy: false,
  data: null,
  humanAction: 0,
  keys: new Set(),
  timer: null,
  raf: null,
  t: 0,
  lastPaint: 0,
};

function cssVar(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

async function api(path, body) {
  const res = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
  if (!res.ok) throw new Error((await res.text()) || res.statusText);
  return res.json();
}

async function checkApi() {
  try {
    const res = await fetch(`${API}/v1/lunar/status`);
    if (!res.ok) throw new Error("bad");
    const j = await res.json();
    els.banner.hidden = true;
    els.apiDot.textContent = j.available ? "online" : "no model";
    els.apiPill.textContent = j.available ? "LINK LIVE" : "NO MODEL";
    return Boolean(j.available);
  } catch {
    els.banner.hidden = false;
    els.banner.innerHTML =
      "<strong>API offline.</strong> Run <code>python -m rlgamelab.api.app</code> → <code>http://127.0.0.1:8000/</code>";
    els.apiDot.textContent = "offline";
    els.apiPill.textContent = "OFFLINE";
    return false;
  }
}

function setOutcomeChip(outcome) {
  els.outcome.textContent = outcome;
  els.outcome.className = `chip chip--${outcome || "flying"}`;
}

function setProbs(probs) {
  for (const k of ["noop", "left", "main", "right"]) {
    const p = probs?.[k] ?? 0;
    const bar = document.getElementById(`p-${k}`);
    const lab = document.getElementById(`pv-${k}`);
    if (bar) bar.style.width = `${Math.round(p * 100)}%`;
    if (lab) lab.textContent = `${Math.round(p * 100)}%`;
  }
  document.querySelectorAll(".prob-row").forEach((row) => {
    row.classList.toggle("active", row.dataset.act === state.data?.action_name);
  });
}

function toCanvas(x, y, w, h) {
  const xMin = -1.05;
  const xMax = 1.05;
  const yMin = -0.28;
  const yMax = 1.55;
  const nx = (x - xMin) / (xMax - xMin);
  const ny = (yMax - y) / (yMax - yMin);
  return { px: nx * w, py: ny * h };
}

/** Pixels from lander center down to foot pads (matches FOOT_OBS in world). */
function footPixels(w, h, scale) {
  const a = toCanvas(0, 0, w, h);
  const b = toCanvas(0, -FOOT_OBS, w, h);
  return Math.max(10, (b.py - a.py) * 0.98);
}

function snapVizFromData(d, hard = false) {
  if (!d) return;
  const next = {
    x: d.x,
    y: d.y,
    angle: d.angle,
    vx: d.vx,
    vy: d.vy,
    action_name: d.action_name || "noop",
    leg_left: Boolean(d.leg_left),
    leg_right: Boolean(d.leg_right),
    pad_x1: d.pad_x1 ?? -0.1,
    pad_x2: d.pad_x2 ?? 0.1,
    pad_y: d.pad_y ?? 0,
  };
  Object.assign(target, next);
  if (hard || !state.data) Object.assign(viz, next);
}

function easeToward(dtMs) {
  // Higher alpha = snappier; ~12–18 Hz physics → buttery ~60 fps paint.
  const alpha = 1 - Math.exp(-dtMs / 72);
  viz.x += (target.x - viz.x) * alpha;
  viz.y += (target.y - viz.y) * alpha;
  // Shortest-path angle blend
  let da = target.angle - viz.angle;
  while (da > Math.PI) da -= Math.PI * 2;
  while (da < -Math.PI) da += Math.PI * 2;
  viz.angle += da * alpha;
  viz.vx += (target.vx - viz.vx) * alpha;
  viz.vy += (target.vy - viz.vy) * alpha;
  viz.action_name = target.action_name;
  viz.leg_left = target.leg_left;
  viz.leg_right = target.leg_right;
  viz.pad_x1 = target.pad_x1;
  viz.pad_x2 = target.pad_x2;
  viz.pad_y = target.pad_y;
}

/**
 * Local origin = lander center (obs x,y).
 * Foot pads at +footPx so they meet pad_y (−0.09) when altitude ≈ 0.
 */
function drawShip(d, scale, footPx) {
  const act = d.action_name;
  const footY = footPx;
  const hipY = footPx * 0.35;
  const bodyBot = footPx * 0.25;
  const bodyTop = -18 * scale;
  const noseY = -28 * scale;

  if (act === "main") {
    const flicker = 0.88 + Math.sin(state.t * 0.45) * 0.12 + Math.random() * 0.06;
    const grd = ctx.createLinearGradient(0, bodyBot, 0, bodyBot + 34 * scale * flicker);
    grd.addColorStop(0, "rgba(255,255,255,0.95)");
    grd.addColorStop(0.35, "rgba(120,210,255,0.9)");
    grd.addColorStop(1, "rgba(40,120,255,0)");
    ctx.fillStyle = grd;
    ctx.beginPath();
    ctx.moveTo(-7 * scale, bodyBot + 2 * scale);
    ctx.quadraticCurveTo(0, bodyBot + 38 * scale * flicker, 7 * scale, bodyBot + 2 * scale);
    ctx.closePath();
    ctx.fill();
  }
  if (act === "left" || act === "right") {
    const side = act === "left" ? 1 : -1;
    const pulse = 0.9 + 0.1 * Math.sin(state.t * 0.6);
    ctx.fillStyle = `rgba(160,220,255,${0.75 * pulse})`;
    ctx.beginPath();
    ctx.ellipse(side * 15 * scale, 2 * scale, 10 * scale * pulse, 3 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.strokeStyle = "#c5ccd6";
  ctx.lineWidth = 2.2 * scale;
  ctx.lineCap = "round";
  for (const side of [-1, 1]) {
    ctx.beginPath();
    ctx.moveTo(side * 5 * scale, hipY);
    ctx.lineTo(side * 16 * scale, footY - 1);
    ctx.lineTo(side * 12 * scale, footY - 1);
    ctx.stroke();
    ctx.fillStyle = d[side < 0 ? "leg_left" : "leg_right"] ? "#3dde9a" : "#8b93a0";
    ctx.beginPath();
    ctx.ellipse(side * 14 * scale, footY, 5 * scale, 2 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = "#2a3038";
  ctx.fillRect(-14 * scale, -2 * scale, 5 * scale, 8 * scale);
  ctx.fillRect(9 * scale, -2 * scale, 5 * scale, 8 * scale);

  const body = ctx.createLinearGradient(-12 * scale, 0, 12 * scale, 0);
  body.addColorStop(0, "#d0d5dd");
  body.addColorStop(0.45, "#ffffff");
  body.addColorStop(1, "#b8c0cc");
  ctx.fillStyle = body;
  roundRect(-9 * scale, bodyTop, 18 * scale, bodyBot - bodyTop + 2 * scale, 6 * scale);
  ctx.fill();

  const nose = ctx.createLinearGradient(0, noseY, 0, bodyTop + 4 * scale);
  nose.addColorStop(0, "#3a322c");
  nose.addColorStop(1, "#6a5e54");
  ctx.fillStyle = nose;
  ctx.beginPath();
  ctx.moveTo(0, noseY);
  ctx.quadraticCurveTo(11 * scale, bodyTop - 2 * scale, 9 * scale, bodyTop + 4 * scale);
  ctx.lineTo(-9 * scale, bodyTop + 4 * scale);
  ctx.quadraticCurveTo(-11 * scale, bodyTop - 2 * scale, 0, noseY);
  ctx.fill();

  ctx.fillStyle = "rgba(20,40,70,0.85)";
  ctx.fillRect(-5 * scale, -8 * scale, 10 * scale, 4 * scale);

  ctx.strokeStyle = "rgba(220,40,40,0.55)";
  ctx.lineWidth = 1.5 * scale;
  ctx.beginPath();
  ctx.moveTo(-8 * scale, 4 * scale);
  ctx.lineTo(8 * scale, 4 * scale);
  ctx.stroke();
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function paintFrame(now) {
  const dt = state.lastPaint ? Math.min(48, now - state.lastPaint) : 16;
  state.lastPaint = now;
  state.t += dt * 0.06;
  easeToward(dt);

  const d = viz;
  const w = els.canvas.width;
  const h = els.canvas.height;

  const sky = ctx.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, "#03060d");
  sky.addColorStop(0.45, "#0a1220");
  sky.addColorStop(0.78, "#151008");
  sky.addColorStop(1, "#1c140c");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);

  const earth = ctx.createRadialGradient(w * 0.5, h * 0.95, 10, w * 0.5, h * 1.05, w * 0.55);
  earth.addColorStop(0, "rgba(60,140,255,0.22)");
  earth.addColorStop(0.55, "rgba(30,80,160,0.08)");
  earth.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = earth;
  ctx.fillRect(0, h * 0.55, w, h * 0.45);

  for (const s of stars) {
    ctx.globalAlpha = s.a * (0.75 + 0.25 * Math.sin(state.t * 0.03 + s.x * 10));
    ctx.fillStyle = "#e8eef8";
    ctx.beginPath();
    ctx.arc(s.x * w, s.y * h, s.r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  const padY = d.pad_y ?? -FOOT_OBS;
  const padX1 = d.pad_x1 ?? -0.1;
  const padX2 = d.pad_x2 ?? 0.1;
  const ground = toCanvas(0, padY, w, h).py;

  ctx.beginPath();
  ctx.moveTo(0, h);
  ctx.lineTo(0, ground + 40);
  for (let i = 0; i <= 48; i++) {
    const ox = -1.05 + (2.1 * i) / 48;
    const { px } = toCanvas(ox, padY, w, h);
    const onPad = ox >= padX1 - 0.04 && ox <= padX2 + 0.04;
    const bump = onPad ? 0 : Math.sin(i * 1.15) * 16 + Math.cos(i * 0.55) * 9;
    ctx.lineTo(px, ground + bump);
  }
  ctx.lineTo(w, h);
  ctx.closePath();
  const dirt = ctx.createLinearGradient(0, ground - 20, 0, h);
  dirt.addColorStop(0, "#3a3228");
  dirt.addColorStop(1, "#1a1510");
  ctx.fillStyle = dirt;
  ctx.fill();

  const fullL = toCanvas(-0.2, padY, w, h).px;
  const fullR = toCanvas(0.2, padY, w, h).px;
  const zoneL = toCanvas(padX1, padY, w, h).px;
  const zoneR = toCanvas(padX2, padY, w, h).px;
  const mid = (zoneL + zoneR) / 2;
  const padW = Math.max(8, zoneR - zoneL);

  ctx.strokeStyle = "rgba(180,190,210,0.22)";
  ctx.setLineDash([5, 6]);
  ctx.strokeRect(fullL, ground - 1, fullR - fullL, 3);
  ctx.setLineDash([]);

  // Pad top edge = foot contact plane.
  const padGrad = ctx.createLinearGradient(0, ground - 2, 0, ground + 10);
  padGrad.addColorStop(0, "#5a6574");
  padGrad.addColorStop(1, "#2a313c");
  ctx.fillStyle = padGrad;
  roundRect(zoneL - 6, ground - 1, padW + 12, 11, 3);
  ctx.fill();

  ctx.strokeStyle = "rgba(80,220,180,0.9)";
  ctx.lineWidth = 2;
  ctx.strokeRect(zoneL, ground - 1, padW, 6);

  ctx.strokeStyle = "rgba(255,255,255,0.5)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(mid, ground - 12);
  ctx.lineTo(mid, ground + 8);
  ctx.moveTo(mid - 12, ground + 2);
  ctx.lineTo(mid + 12, ground + 2);
  ctx.stroke();

  for (const fx of [zoneL, zoneR]) {
    ctx.fillStyle = "#ff3b3b";
    ctx.shadowColor = "#ff3b3b";
    ctx.shadowBlur = 12;
    ctx.beginPath();
    ctx.arc(fx, ground - 16, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.fillStyle = "#d0d6e0";
    ctx.fillRect(fx - 1, ground - 14, 2, 13);
  }

  if (state.data) {
    if (d.action_name === "main" && d.y < 0.4) {
      for (let i = 0; i < 2; i++) {
        dust.push({
          x: d.x + (Math.random() - 0.5) * 0.08,
          y: padY + 0.01,
          vx: (Math.random() - 0.5) * 0.02,
          life: 18 + Math.random() * 10,
        });
      }
    }
    for (let i = dust.length - 1; i >= 0; i--) {
      const p = dust[i];
      p.x += p.vx;
      p.life -= dt / 16;
      const c = toCanvas(p.x, p.y, w, h);
      ctx.globalAlpha = Math.max(0, p.life / 28);
      ctx.fillStyle = "#c4b49a";
      ctx.beginPath();
      ctx.arc(c.px, c.py, 2.5, 0, Math.PI * 2);
      ctx.fill();
      if (p.life <= 0) dust.splice(i, 1);
    }
    ctx.globalAlpha = 1;

    const { px, py } = toCanvas(d.x, d.y, w, h);
    const scale = 1.85;
    const footPx = footPixels(w, h, scale);
    const shadowY = ground + 2;
    const lift = Math.max(0, Math.min(1, (d.y + FOOT_OBS) / 0.35));
    ctx.fillStyle = `rgba(0,0,0,${0.28 * (1 - lift * 0.5)})`;
    ctx.beginPath();
    ctx.ellipse(px, shadowY, 16 * scale * (0.7 + 0.3 * (1 - lift)), 3.2 * scale, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(d.angle);
    drawShip(d, scale, footPx);
    ctx.restore();
  }

  state.raf = requestAnimationFrame(paintFrame);
}

function updateHud(d, { snap = false } = {}) {
  state.data = d;
  snapVizFromData(d, snap);
  els.return.textContent = d.episode_return.toFixed(1);
  els.steps.textContent = String(d.steps);
  setOutcomeChip(d.outcome);
  setProbs(d.action_probs);
  els.hudReturn.textContent = d.episode_return.toFixed(1);
  els.hudAlt.textContent = d.y.toFixed(3);
  els.hudVx.textContent = d.vx.toFixed(3);
  els.hudVy.textContent = d.vy.toFixed(3);
  els.hudAtt.textContent = `${((d.angle * 180) / Math.PI).toFixed(1)}°`;
  els.diffPill.textContent = d.difficulty === "hard" ? "STORM" : "CALM";
  els.modelPill.textContent = d.hard_model_ready ? "ROBUST PPO" : "CALM PPO (retrain…)";
  els.modelPill.classList.toggle("sf-chip-dim", !d.hard_model_ready);
  if (d.outcome === "settling") {
    const n = d.settle_streak ?? 0;
    els.caption.textContent = `Contact — settling (${n}/18)`;
  } else {
    els.caption.textContent = d.note || "—";
  }
  els.livePill.textContent = state.running ? "LIVE" : d.done ? "DONE" : "READY";

  if (d.done) {
    stopLoop();
    els.overlay.classList.remove("hidden");
    const titles = {
      landed: "Precision touchdown",
      missed: "Off-pad — miss",
      crashed: "Hard impact",
      timeout: "Fuel clock",
      flying: "Complete",
      settling: "Settling",
    };
    els.overlayMsg.textContent = titles[d.outcome] || "Complete";
    els.overlaySub.textContent = `Return ${d.episode_return.toFixed(1)} · ${d.steps} steps · ${d.difficulty}`;
  } else {
    els.overlay.classList.add("hidden");
  }
}

async function resetEpisode() {
  stopLoop();
  dust.length = 0;
  const d = await api("/v1/lunar/reset", { difficulty: state.difficulty });
  state.sessionId = d.session_id;
  updateHud(d, { snap: true });
}

async function stepOnce() {
  if (!state.sessionId || state.busy || state.data?.done) return;
  state.busy = true;
  try {
    const body =
      state.mode === "human"
        ? { session_id: state.sessionId, mode: "human", action: resolveHumanAction() }
        : { session_id: state.sessionId, mode: "agent", deterministic: true };
    updateHud(await api("/v1/lunar/step", body));
  } finally {
    state.busy = false;
  }
}

function resolveHumanAction() {
  if (state.keys.has("KeyW") || state.keys.has("ArrowUp")) return 2;
  if (state.keys.has("KeyA") || state.keys.has("ArrowLeft")) return 1;
  if (state.keys.has("KeyD") || state.keys.has("ArrowRight")) return 3;
  if (state.humanAction) {
    const a = state.humanAction;
    state.humanAction = 0;
    return a;
  }
  return 0;
}

function startLoop() {
  if (state.running) return;
  state.running = true;
  els.btnPlay.disabled = true;
  els.btnPause.disabled = false;
  const tick = async () => {
    if (!state.running) return;
    await stepOnce();
    if (state.running && !state.data?.done) state.timer = setTimeout(tick, 45);
    else stopLoop();
  };
  tick();
}

function stopLoop() {
  state.running = false;
  if (state.timer) clearTimeout(state.timer);
  state.timer = null;
  els.btnPlay.disabled = false;
  els.btnPause.disabled = true;
  if (state.data) {
    els.livePill.textContent = state.data.done ? "DONE" : "READY";
  }
}

function setMode(mode) {
  state.mode = mode;
  els.btnAgent.classList.toggle("active-mode", mode === "agent");
  els.btnHuman.classList.toggle("active-mode", mode === "human");
  els.thrust.classList.toggle("human-on", mode === "human");
}

function setDifficulty(diff) {
  state.difficulty = diff;
  els.btnStd.classList.toggle("active-mode", diff === "standard");
  els.btnHard.classList.toggle("active-mode", diff === "hard");
  resetEpisode().catch(showErr);
}

els.btnPlay.addEventListener("click", async () => {
  if (!state.sessionId || state.data?.done) await resetEpisode();
  startLoop();
});
els.btnPause.addEventListener("click", stopLoop);
els.btnReset.addEventListener("click", () => resetEpisode().catch(showErr));
els.btnAgain.addEventListener("click", async () => {
  await resetEpisode();
  startLoop();
});
els.btnAgent.addEventListener("click", () => setMode("agent"));
els.btnHuman.addEventListener("click", () => setMode("human"));
els.btnStd.addEventListener("click", () => setDifficulty("standard"));
els.btnHard.addEventListener("click", () => setDifficulty("hard"));

document.querySelectorAll(".sf-thr").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.humanAction = Number(btn.dataset.act);
    if (state.mode === "human" && !state.running) stepOnce();
  });
});

window.addEventListener("keydown", (e) => {
  state.keys.add(e.code);
  if (["ArrowUp", "ArrowLeft", "ArrowRight", "Space"].includes(e.code)) e.preventDefault();
});
window.addEventListener("keyup", (e) => state.keys.delete(e.code));

function showErr(err) {
  els.banner.hidden = false;
  els.banner.innerHTML = `<strong>Error.</strong> ${String(err.message || err).slice(0, 240)}`;
}

(async function boot() {
  state.raf = requestAnimationFrame(paintFrame);
  setMode("agent");
  if (!(await checkApi())) return;
  try {
    await resetEpisode();
  } catch (err) {
    showErr(err);
  }
})();
