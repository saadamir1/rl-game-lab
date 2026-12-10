/**
 * Lunar Lander live UI — obs-space canvas (matches Gymnasium state, not raw Box2D meters).
 */

const API = "";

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
  livePill: document.getElementById("live-pill"),
  diffPill: document.getElementById("diff-pill"),
  caption: document.getElementById("stage-caption"),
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
  btnStd: document.getElementById("btn-std"),
  btnHard: document.getElementById("btn-hard"),
  thrust: document.getElementById("thrust-pad"),
};

const ctx = els.canvas.getContext("2d");
const stars = Array.from({ length: 90 }, () => ({
  x: Math.random(),
  y: Math.random() * 0.78,
  r: Math.random() * 1.2 + 0.25,
  a: Math.random() * 0.45 + 0.2,
}));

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
    els.apiDot.textContent = j.available ? "online" : "model missing";
    els.apiDot.style.color = j.available ? cssVar("--accent") : cssVar("--warn");
    return Boolean(j.available);
  } catch {
    els.banner.hidden = false;
    els.banner.innerHTML =
      "<strong>API offline.</strong> Run <code>python -m rlgamelab.api.app</code> then open <code>http://127.0.0.1:8000/</code>";
    els.apiDot.textContent = "offline";
    els.apiDot.style.color = cssVar("--danger");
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

/** Map Gymnasium obs → canvas. y=0 ≈ legs on pad; pad surface ≈ -0.09. */
function toCanvas(x, y, w, h) {
  const xMin = -1.05;
  const xMax = 1.05;
  const yMin = -0.25;
  const yMax = 1.55;
  const nx = (x - xMin) / (xMax - xMin);
  const ny = (yMax - y) / (yMax - yMin);
  return { px: nx * w, py: ny * h };
}

function draw(d) {
  const w = els.canvas.width;
  const h = els.canvas.height;
  const ink = cssVar("--ink", "#e8eef5");
  const muted = cssVar("--muted", "#9aabbc");
  const accent = cssVar("--accent", "#3dbe8c");
  const danger = cssVar("--danger", "#e45d5d");
  const warn = cssVar("--warn", "#c9a227");
  const board = cssVar("--board", "#121820");

  ctx.clearRect(0, 0, w, h);
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, "#070b12");
  g.addColorStop(0.55, board);
  g.addColorStop(1, "#14100c");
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

  const padY = d?.pad_y ?? -0.09;
  const padX1 = d?.pad_x1 ?? -0.2;
  const padX2 = d?.pad_x2 ?? 0.2;
  const ground = toCanvas(0, padY, w, h).py;

  // Terrain (jagged, flat only under success pad)
  ctx.beginPath();
  ctx.moveTo(0, h);
  ctx.lineTo(0, ground + 28);
  for (let i = 0; i <= 40; i++) {
    const ox = -1.05 + (2.1 * i) / 40;
    const { px } = toCanvas(ox, padY, w, h);
    const onPad = ox >= padX1 && ox <= padX2;
    const bump = onPad ? 0 : Math.sin(i * 1.3) * 14 + Math.cos(i * 0.7) * 8;
    ctx.lineTo(px, ground + bump);
  }
  ctx.lineTo(w, h);
  ctx.closePath();
  ctx.fillStyle = "#2c261e";
  ctx.fill();

  // Full Box2D pad ghost (dashed) vs hard success zone (solid)
  const fullL = toCanvas(-0.2, padY, w, h).px;
  const fullR = toCanvas(0.2, padY, w, h).px;
  const zoneL = toCanvas(padX1, padY, w, h).px;
  const zoneR = toCanvas(padX2, padY, w, h).px;

  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(157,171,188,0.35)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(fullL, ground);
  ctx.lineTo(fullR, ground);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = accent;
  ctx.globalAlpha = 0.95;
  ctx.fillRect(zoneL, ground - 3, Math.max(4, zoneR - zoneL), 6);
  ctx.globalAlpha = 1;

  for (const fx of [zoneL, zoneR]) {
    ctx.strokeStyle = muted;
    ctx.beginPath();
    ctx.moveTo(fx, ground);
    ctx.lineTo(fx, ground - 26);
    ctx.stroke();
    ctx.fillStyle = danger;
    ctx.beginPath();
    ctx.moveTo(fx, ground - 26);
    ctx.lineTo(fx + 11, ground - 20);
    ctx.lineTo(fx, ground - 14);
    ctx.fill();
  }

  // Center guide
  const mid = toCanvas(0, padY, w, h).px;
  ctx.strokeStyle = "rgba(61,190,140,0.25)";
  ctx.setLineDash([2, 6]);
  ctx.beginPath();
  ctx.moveTo(mid, 40);
  ctx.lineTo(mid, ground - 8);
  ctx.stroke();
  ctx.setLineDash([]);

  if (!d) return;

  // Lander — feet sit on pad when y≈0 (obs leg reference)
  const { px, py } = toCanvas(d.x, d.y, w, h);
  const scale = 1.55; // larger craft so pad feels tighter
  ctx.save();
  ctx.translate(px, py);
  ctx.rotate(d.angle);

  const act = d.action_name;
  if (act === "main") {
    ctx.fillStyle = warn;
    ctx.beginPath();
    ctx.moveTo(-6 * scale, 12 * scale);
    ctx.lineTo(0, (22 + Math.random() * 5) * scale);
    ctx.lineTo(6 * scale, 12 * scale);
    ctx.fill();
  }
  if (act === "left") {
    ctx.fillStyle = warn;
    ctx.fillRect(10 * scale, -2 * scale, 12 * scale, 3 * scale);
  }
  if (act === "right") {
    ctx.fillStyle = warn;
    ctx.fillRect(-22 * scale, -2 * scale, 12 * scale, 3 * scale);
  }

  ctx.fillStyle = ink;
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, -12 * scale);
  ctx.lineTo(10 * scale, 8 * scale);
  ctx.lineTo(0, 5 * scale);
  ctx.lineTo(-10 * scale, 8 * scale);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.strokeStyle = muted;
  ctx.beginPath();
  ctx.moveTo(-3 * scale, 7 * scale);
  ctx.lineTo(-12 * scale, 14 * scale);
  ctx.moveTo(3 * scale, 7 * scale);
  ctx.lineTo(12 * scale, 14 * scale);
  ctx.stroke();
  ctx.fillStyle = d.leg_left ? accent : muted;
  ctx.fillRect(-14 * scale, 13 * scale, 5 * scale, 3 * scale);
  ctx.fillStyle = d.leg_right ? accent : muted;
  ctx.fillRect(9 * scale, 13 * scale, 5 * scale, 3 * scale);
  ctx.restore();

  ctx.fillStyle = "rgba(0,0,0,0.4)";
  ctx.fillRect(0, 0, w, 30);
  ctx.fillStyle = muted;
  ctx.font = "12px Segoe UI, system-ui, sans-serif";
  ctx.fillText(
    `${d.action_name} · return ${d.episode_return.toFixed(1)} · seed ${d.seed}`,
    14,
    19
  );
}

function updateHud(d) {
  state.data = d;
  els.return.textContent = d.episode_return.toFixed(1);
  els.steps.textContent = String(d.steps);
  setOutcomeChip(d.outcome);
  setProbs(d.action_probs);
  els.tx.textContent = d.x.toFixed(3);
  els.ty.textContent = d.y.toFixed(3);
  els.tvx.textContent = d.vx.toFixed(3);
  els.tvy.textContent = d.vy.toFixed(3);
  els.tangle.textContent = `${((d.angle * 180) / Math.PI).toFixed(1)}°`;
  els.tlegs.textContent = `${d.leg_left ? "L" : "·"}${d.leg_right ? "R" : "·"}`;
  els.diffPill.textContent = d.difficulty === "hard" ? "Hard" : "Standard";
  els.caption.textContent =
    d.outcome === "settling"
      ? "On pad — waiting for craft to settle"
      : d.note || "—";
  els.livePill.textContent = state.running ? "Live" : d.done ? "Done" : "Ready";
  draw(d);

  if (d.done) {
    stopLoop();
    els.overlay.classList.remove("hidden");
    const titles = {
      landed: "Clean landing",
      missed: "Missed tight pad",
      crashed: "Crash",
      timeout: "Timed out",
      flying: "Episode over",
      settling: "Settling",
    };
    els.overlayMsg.textContent = titles[d.outcome] || "Episode over";
    els.overlaySub.textContent = `Return ${d.episode_return.toFixed(1)} · ${d.steps} steps · ${d.difficulty}`;
  } else {
    els.overlay.classList.add("hidden");
  }
}

async function resetEpisode() {
  stopLoop();
  const d = await api("/v1/lunar/reset", { difficulty: state.difficulty });
  state.sessionId = d.session_id;
  updateHud(d);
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
  els.livePill.textContent = "Live";
  const tick = async () => {
    if (!state.running) return;
    await stepOnce();
    if (state.running && !state.data?.done) {
      state.timer = setTimeout(tick, 42);
    } else stopLoop();
  };
  tick();
}

function stopLoop() {
  state.running = false;
  if (state.timer) clearTimeout(state.timer);
  state.timer = null;
  els.btnPlay.disabled = false;
  els.btnPause.disabled = true;
  if (state.data && !state.data.done) els.livePill.textContent = "Ready";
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

els.theme?.addEventListener("change", () => {
  document.documentElement.setAttribute("data-theme", els.theme.value);
  if (state.data) draw(state.data);
});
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
  els.banner.innerHTML = `<strong>Error.</strong> ${String(err.message || err).slice(0, 240)}`;
}

(async function boot() {
  draw(null);
  setMode("agent");
  if (!(await checkApi())) return;
  try {
    await resetEpisode();
  } catch (err) {
    showErr(err);
  }
})();
