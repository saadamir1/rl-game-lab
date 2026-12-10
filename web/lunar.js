/**
 * Lunar Lander live test UI — talks to /v1/lunar/* (Box2D + PPO on the API).
 */

const API = ""; // same origin when served from FastAPI /demo/

const els = {
  canvas: document.getElementById("stage"),
  overlay: document.getElementById("overlay"),
  overlayMsg: document.getElementById("overlay-msg"),
  overlaySub: document.getElementById("overlay-sub"),
  banner: document.getElementById("api-banner"),
  apiDot: document.getElementById("api-dot"),
  theme: document.getElementById("theme"),
  return: document.getElementById("stat-return"),
  steps: document.getElementById("stat-steps"),
  outcome: document.getElementById("stat-outcome"),
  mode: document.getElementById("stat-mode"),
  tx: document.getElementById("t-x"),
  ty: document.getElementById("t-y"),
  tvx: document.getElementById("t-vx"),
  tvy: document.getElementById("t-vy"),
  tangle: document.getElementById("t-angle"),
  tlegs: document.getElementById("t-legs"),
  btnPlay: document.getElementById("btn-play"),
  btnPause: document.getElementById("btn-pause"),
  btnReset: document.getElementById("btn-reset"),
  btnAgain: document.getElementById("btn-again"),
  btnAgent: document.getElementById("btn-agent"),
  btnHuman: document.getElementById("btn-human"),
};

const ctx = els.canvas.getContext("2d");
const stars = Array.from({ length: 70 }, () => ({
  x: Math.random(),
  y: Math.random() * 0.72,
  r: Math.random() * 1.4 + 0.3,
  a: Math.random() * 0.5 + 0.25,
}));

const state = {
  sessionId: null,
  mode: "agent", // agent | human
  running: false,
  busy: false,
  data: null,
  humanAction: 0,
  keys: new Set(),
  timer: null,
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
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || res.statusText);
  }
  return res.json();
}

async function checkApi() {
  try {
    const res = await fetch(`${API}/v1/lunar/status`);
    if (!res.ok) throw new Error("bad status");
    const j = await res.json();
    els.banner.hidden = true;
    els.apiDot.textContent = j.available ? "online · model ready" : "online · model missing";
    els.apiDot.style.color = j.available ? cssVar("--accent", "#3dbe8c") : cssVar("--warn", "#c9a227");
    return Boolean(j.available);
  } catch {
    els.banner.hidden = false;
    els.apiDot.textContent = "offline";
    els.apiDot.style.color = cssVar("--danger", "#e45d5d");
    return false;
  }
}

function setOutcomeChip(outcome) {
  const el = els.outcome;
  el.textContent = outcome;
  el.className = `chip chip--${outcome || "flying"}`;
}

function setProbs(probs) {
  const keys = ["noop", "left", "main", "right"];
  for (const k of keys) {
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

function updateHud(d) {
  state.data = d;
  els.return.textContent = d.episode_return.toFixed(1);
  els.steps.textContent = String(d.steps);
  setOutcomeChip(d.outcome);
  els.mode.textContent = state.mode === "agent" ? "Agent" : "Human";
  els.tx.textContent = d.x.toFixed(3);
  els.ty.textContent = d.y.toFixed(3);
  els.tvx.textContent = d.vx.toFixed(3);
  els.tvy.textContent = d.vy.toFixed(3);
  els.tangle.textContent = `${((d.angle * 180) / Math.PI).toFixed(1)}°`;
  els.tlegs.textContent = `${d.leg_left ? "L" : "·"}${d.leg_right ? "R" : "·"}`;
  setProbs(d.action_probs);
  draw(d);

  if (d.done) {
    stopLoop();
    els.overlay.classList.remove("hidden");
    const titles = {
      landed: "Soft landing",
      crashed: "Crash",
      timeout: "Time limit",
      flying: "Episode over",
    };
    els.overlayMsg.textContent = titles[d.outcome] || "Episode over";
    els.overlaySub.textContent = `Return ${d.episode_return.toFixed(1)} · ${d.steps} steps · seed ${d.seed}`;
  } else {
    els.overlay.classList.add("hidden");
  }
}

function worldToCanvas(x, y, w, h) {
  // Approx LunarLander view: x∈[-1.2,1.2], y∈[0,1.4] (pad near y=0)
  const nx = (x + 1.25) / 2.5;
  const ny = 1 - y / 1.45;
  return { px: nx * w, py: Math.min(h - 8, Math.max(8, ny * h * 0.92 + h * 0.02)) };
}

function draw(d) {
  const w = els.canvas.width;
  const h = els.canvas.height;
  const bg = cssVar("--board", "#121820");
  const ink = cssVar("--ink", "#e8eef5");
  const muted = cssVar("--muted", "#9aabbc");
  const accent = cssVar("--accent", "#3dbe8c");
  const danger = cssVar("--danger", "#e45d5d");
  const warn = cssVar("--warn", "#c9a227");

  ctx.clearRect(0, 0, w, h);
  // sky
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, "#0a1018");
  g.addColorStop(0.55, bg);
  g.addColorStop(1, "#1a1510");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);

  for (const s of stars) {
    ctx.globalAlpha = s.a;
    ctx.fillStyle = ink;
    ctx.beginPath();
    ctx.arc(s.x * w, s.y * h, s.r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  // terrain
  const groundY = h * 0.88;
  ctx.fillStyle = "#2a241c";
  ctx.beginPath();
  ctx.moveTo(0, h);
  ctx.lineTo(0, groundY + 18);
  for (let i = 0; i <= 24; i++) {
    const gx = (i / 24) * w;
    const bump = Math.sin(i * 1.7) * 10 + Math.cos(i * 0.9) * 6;
    const inPad = i >= 10 && i <= 14;
    ctx.lineTo(gx, groundY + (inPad ? 0 : bump));
  }
  ctx.lineTo(w, h);
  ctx.closePath();
  ctx.fill();

  // landing pad
  const padL = worldToCanvas(-0.25, 0, w, h).px;
  const padR = worldToCanvas(0.25, 0, w, h).px;
  ctx.fillStyle = accent;
  ctx.globalAlpha = 0.85;
  ctx.fillRect(padL, groundY - 2, padR - padL, 5);
  ctx.globalAlpha = 1;
  // flags
  for (const fx of [padL, padR]) {
    ctx.strokeStyle = muted;
    ctx.beginPath();
    ctx.moveTo(fx, groundY);
    ctx.lineTo(fx, groundY - 28);
    ctx.stroke();
    ctx.fillStyle = danger;
    ctx.beginPath();
    ctx.moveTo(fx, groundY - 28);
    ctx.lineTo(fx + 12, groundY - 22);
    ctx.lineTo(fx, groundY - 16);
    ctx.closePath();
    ctx.fill();
  }

  if (!d) return;

  const { px, py } = worldToCanvas(d.x, d.y, w, h);
  const ang = d.angle;

  ctx.save();
  ctx.translate(px, py);
  ctx.rotate(ang);

  // thruster flames
  const act = d.action_name;
  if (act === "main") {
    ctx.fillStyle = warn;
    ctx.beginPath();
    ctx.moveTo(-5, 16);
    ctx.lineTo(0, 28 + Math.random() * 6);
    ctx.lineTo(5, 16);
    ctx.fill();
  }
  if (act === "left") {
    ctx.fillStyle = warn;
    ctx.fillRect(10, -2, 14, 3);
  }
  if (act === "right") {
    ctx.fillStyle = warn;
    ctx.fillRect(-24, -2, 14, 3);
  }

  // body
  ctx.fillStyle = ink;
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, -14);
  ctx.lineTo(11, 10);
  ctx.lineTo(0, 6);
  ctx.lineTo(-11, 10);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // legs
  ctx.strokeStyle = muted;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(-4, 8);
  ctx.lineTo(-14, 18);
  ctx.moveTo(4, 8);
  ctx.lineTo(14, 18);
  ctx.stroke();
  ctx.fillStyle = d.leg_left ? accent : muted;
  ctx.fillRect(-16, 17, 5, 3);
  ctx.fillStyle = d.leg_right ? accent : muted;
  ctx.fillRect(11, 17, 5, 3);

  ctx.restore();

  // HUD strip
  ctx.fillStyle = "rgba(0,0,0,0.35)";
  ctx.fillRect(0, 0, w, 28);
  ctx.fillStyle = muted;
  ctx.font = "12px Segoe UI, system-ui, sans-serif";
  ctx.fillText(
    `action ${d.action_name} · return ${d.episode_return.toFixed(1)} · seed ${d.seed}`,
    12,
    18
  );
}

async function resetEpisode() {
  stopLoop();
  const d = await api("/v1/lunar/reset", {});
  state.sessionId = d.session_id;
  updateHud(d);
  return d;
}

async function stepOnce() {
  if (!state.sessionId || state.busy || state.data?.done) return;
  state.busy = true;
  try {
    const body =
      state.mode === "human"
        ? {
            session_id: state.sessionId,
            mode: "human",
            action: resolveHumanAction(),
          }
        : { session_id: state.sessionId, mode: "agent", deterministic: true };
    const d = await api("/v1/lunar/step", body);
    updateHud(d);
  } finally {
    state.busy = false;
  }
}

function resolveHumanAction() {
  if (state.keys.has("KeyW") || state.keys.has("ArrowUp")) return 2;
  if (state.keys.has("KeyA") || state.keys.has("ArrowLeft")) return 1;
  if (state.keys.has("KeyD") || state.keys.has("ArrowRight")) return 3;
  if (state.humanAction !== 0) {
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
    if (state.running && !state.data?.done) {
      state.timer = setTimeout(tick, state.mode === "agent" ? 45 : 55);
    } else {
      stopLoop();
    }
  };
  tick();
}

function stopLoop() {
  state.running = false;
  if (state.timer) clearTimeout(state.timer);
  state.timer = null;
  els.btnPlay.disabled = false;
  els.btnPause.disabled = true;
}

function setMode(mode) {
  state.mode = mode;
  els.btnAgent.classList.toggle("active-mode", mode === "agent");
  els.btnHuman.classList.toggle("active-mode", mode === "human");
  els.mode.textContent = mode === "agent" ? "Agent" : "Human";
  document.querySelector(".lunar-thrust")?.classList.toggle("human-on", mode === "human");
}

els.theme?.addEventListener("change", () => {
  document.documentElement.setAttribute("data-theme", els.theme.value);
  if (state.data) draw(state.data);
});

els.btnPlay.addEventListener("click", async () => {
  if (!state.sessionId || state.data?.done) await resetEpisode();
  if (state.mode === "agent") startLoop();
  else startLoop();
});
els.btnPause.addEventListener("click", () => stopLoop());
els.btnReset.addEventListener("click", () => resetEpisode().catch(showErr));
els.btnAgain.addEventListener("click", async () => {
  await resetEpisode();
  startLoop();
});
els.btnAgent.addEventListener("click", () => setMode("agent"));
els.btnHuman.addEventListener("click", () => setMode("human"));

document.querySelectorAll(".thrust-btn").forEach((btn) => {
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
  els.banner.innerHTML = `<strong>Error.</strong> ${String(err.message || err).slice(0, 220)}`;
}

(async function boot() {
  draw(null);
  const ok = await checkApi();
  if (!ok) return;
  try {
    await resetEpisode();
  } catch (err) {
    showErr(err);
  }
})();
