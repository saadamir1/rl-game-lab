/**
 * Smooth Pages Snake demo — free-space PPO (17-dim) via ONNX.
 * Game logic tick stays discrete; rendering uses RAF + eased interpolation.
 */

const ort = window.ort;
if (ort?.env?.wasm) {
  ort.env.wasm.wasmPaths =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
}

const GRID = 10;
/** Demo timeout — longer than train so good runs don’t “time up” early. */
const MAX_STEPS = 900;
/** Obs feature must match training (`max_steps: 300`) so ONNX stay in-distribution. */
const TRAIN_MAX_STEPS = 300;
const LOGICAL = 400; // CSS-independent canvas logical size
const DIRS = [
  [-1, 0],
  [0, 1],
  [1, 0],
  [0, -1],
];
const OPP = { 0: 2, 1: 3, 2: 0, 3: 1 };
const ACT_NAMES = ["up", "right", "down", "left"];
const OBS_DIM = 17;
const HS_KEY = "rlgl_snake_high";
const THEME_KEY = "rlgl_snake_theme";
const MUTE_KEY = "rlgl_snake_mute";
const SS_KEY = "rlgl_snake_session";
const SKIN_KEY = "rlgl_snake_skin";
const HEAD_KEY = "rlgl_snake_head";
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const FRUIT_KINDS = ["apple", "cherry", "orange", "berry"];
const SKIN_META = {
  classic: { h: 150, s: 55, l: 46 },
  neon: { h: 165, s: 85, l: 52 },
  fire: { h: 18, s: 88, l: 50 },
  ocean: { h: 200, s: 70, l: 48 },
  retro: { h: 95, s: 40, l: 42 },
  rainbow: { h: 0, s: 75, l: 50 },
};

const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const elScore = document.getElementById("score");
const elHigh = document.getElementById("high");
const elSteps = document.getElementById("steps");
const elBadge = document.getElementById("status-badge");
const elOverlay = document.getElementById("overlay");
const elOverlayMsg = document.getElementById("overlay-msg");
const elOverlaySub = document.getElementById("overlay-sub");
const elSpeed = document.getElementById("speed");
const elProbs = document.getElementById("probs");
const elProbsTitle = document.getElementById("probs-title");
const elBrain = document.getElementById("brain");
const elBrainMeta = document.getElementById("brain-meta");
const btnAgent = document.getElementById("btn-agent");
const btnHuman = document.getElementById("btn-human");
const btnPause = document.getElementById("btn-pause");
const btnReset = document.getElementById("btn-reset");
const btnAgain = document.getElementById("btn-again");
const elTheme = document.getElementById("theme");
const elSkin = document.getElementById("skin");
const elHeadStyle = document.getElementById("head-style");
const elOptRainbow = document.getElementById("opt-rainbow");
const btnMute = document.getElementById("btn-mute");
const btnShare = document.getElementById("btn-share");
const BRAIN_KEY = "rlgl_snake_brain";
const elSsGames = document.getElementById("ss-games");
const elSsBest = document.getElementById("ss-best");
const elSsAvg = document.getElementById("ss-avg");
const elSsWall = document.getElementById("ss-wall");
const elSsBody = document.getElementById("ss-body");
const elSsTimeout = document.getElementById("ss-timeout");
const elSsLast = document.getElementById("ss-last");
const elSsLastRow = document.getElementById("ss-last-row");
const elSsEnds = document.getElementById("ss-ends");
const elKpiApples = document.getElementById("kpi-apples");
const elKpiBest = document.getElementById("kpi-best");
const elModePill = document.getElementById("mode-pill");

let session = null;
let mode = "idle"; // idle | agent | human
let paused = false;
let playing = false; // false during ready countdown
let countdownEnds = 0;
/** Human turn queue (max 2) — industry input buffer; reject vs last queued. */
let dirQueue = [];
let rafId = 0;
let lastTs = 0;
/**
 * Fixed-step phase in [0, 1): progress of the current cell slide.
 * On step: keep remainder (phase -= 1) so speed stays constant — no hitch/jerk.
 */
let phase = 0;
let tickBusy = false;
let shakeUntil = 0;
let eatBurst = 0;
let eatAt = null;
let highScore = Number(localStorage.getItem(HS_KEY) || 0);
let lastProbs = [0.25, 0.25, 0.25, 0.25];
/** Prefetch: promise in flight + settled result for sync agent steps (no await hitch). */
let prefetchPromise = null;
/** undefined = in flight, null = failed, object = ready */
let prefetchDone = undefined;
let prefetchGen = 0;
/** Measured ONNX latency — agent step period never goes below this (smooth at high speed). */
let lastInferMs = 50;
let tipFlight = null;
let probsUiAt = 0;
let probsUiTimer = 0;
let probsUiPending = null;
let audioCtx = null;
let muted = localStorage.getItem(MUTE_KEY) === "1";
let confetti = [];
let eatBits = [];
let sessionMode = "idle";
let fruitKind = "apple";
let fruitPop = 0;
let deathFade = 0;
let dispScore = 0;
let dispHigh = highScore;
let skinId = localStorage.getItem(SKIN_KEY) || "classic";
let headStyle = localStorage.getItem(HEAD_KEY) || "eyes";
/** @type {{ default?: string, brains: Array<Record<string, unknown>> } | null} */
let brainCatalog = null;
let brainId = localStorage.getItem(BRAIN_KEY) || "final";

const sessionStats = loadSessionStats();

function currentBrain() {
  const list = brainCatalog?.brains || [];
  return list.find((b) => b.id === brainId) || list[0] || null;
}

function renderBrainMeta() {
  if (!elBrainMeta) return;
  const b = currentBrain();
  if (!b) {
    elBrainMeta.textContent = "Loading brains…";
    return;
  }
  const apples = b.mean_apples != null ? Number(b.mean_apples).toFixed(1) : "—";
  const steps = b.mean_steps != null ? Math.round(Number(b.mean_steps)) : "—";
  const short = `${apples} apples${steps === "—" ? "" : ` · ~${steps} steps`}`;
  const full =
    b.body_pct == null && b.wall_pct == null && b.timeout_pct == null
      ? b.greedy_action_agree != null
        ? `${short} · greedy ${(Number(b.greedy_action_agree) * 100).toFixed(0)}%`
        : short
      : `${short} · body ${b.body_pct ?? "—"}% / wall ${b.wall_pct ?? "—"}% / timeout ${b.timeout_pct ?? "—"}%`;
  elBrainMeta.textContent = short;
  elBrainMeta.title = (b.blurb ? `${b.blurb} · ` : "") + full;
}

function fillBrainSelect() {
  if (!elBrain || !brainCatalog?.brains?.length) return;
  elBrain.innerHTML = "";
  for (const b of brainCatalog.brains) {
    const opt = document.createElement("option");
    opt.value = String(b.id);
    opt.textContent = String(b.label || b.id);
    elBrain.appendChild(opt);
  }
  if (![...elBrain.options].some((o) => o.value === brainId)) {
    brainId = String(brainCatalog.default || brainCatalog.brains[0].id);
  }
  elBrain.value = brainId;
  renderBrainMeta();
}

async function loadBrainSession(id) {
  const list = brainCatalog?.brains || [];
  const b = list.find((x) => x.id === id) || list[0];
  if (!b?.onnx) throw new Error("No brain ONNX");
  const url = `./models/${b.onnx}`;
  const next = await ort.InferenceSession.create(url, {
    executionProviders: ["wasm"],
  });
  session = next;
  brainId = String(b.id);
  localStorage.setItem(BRAIN_KEY, brainId);
  prefetchPromise = null;
  prefetchDone = undefined;
  prefetchGen += 1;
  renderBrainMeta();
  if (mode === "agent" || mode === "human") {
    void refreshAgentTip();
    if (mode === "agent") kickPrefetch();
  }
}

function setStatus(kind, label) {
  if (elBadge) {
    elBadge.className = `sf-dot status-badge--${kind}`;
    elBadge.textContent = String(label || "").toUpperCase();
  }
  if (elModePill) {
    const modeLab =
      kind === "agent"
        ? "AGENT"
        : kind === "human"
          ? "YOU"
          : kind === "paused"
            ? "HOLD"
            : kind === "dead"
              ? "END"
              : "IDLE";
    elModePill.textContent = modeLab;
    elModePill.className =
      kind === "agent" || kind === "human"
        ? "sf-chip"
        : "sf-chip sf-chip-dim";
  }
  syncPilotButtons();
}

function syncPilotButtons() {
  if (btnAgent) btnAgent.classList.toggle("active-mode", mode === "agent");
  if (btnHuman) btnHuman.classList.toggle("active-mode", mode === "human");
}

function unlockSkins() {
  const unlocked = highScore >= 20 || sessionStats.best >= 20;
  if (elOptRainbow) elOptRainbow.disabled = !unlocked;
  if (unlocked && elOptRainbow) elOptRainbow.textContent = "Rainbow";
}

function skinHueBase() {
  if (skinId === "rainbow") return (state.score * 18) % 360;
  const meta = SKIN_META[skinId] || SKIN_META.classic;
  return (meta.h + state.score * 7) % 360;
}

/** Opaque skin color. t=0 tail → t=1 head. No alpha (avoids blotchy overlaps). */
function skinTone(t, { outline = false, highlight = false } = {}) {
  const meta = SKIN_META[skinId] || SKIN_META.classic;
  const u = Math.max(0, Math.min(1, t));
  let h = skinHueBase();
  if (skinId === "rainbow") h = (h + u * 120) % 360;
  const s = Math.min(95, meta.s + (mode === "agent" ? 10 : 0));
  let l = meta.l - (1 - u) * 14 + (mode === "agent" ? 4 : 0);
  if (outline) l = Math.max(10, l - 24);
  if (highlight) l = Math.min(78, l + 18);
  return `hsl(${h} ${s}% ${l}%)`;
}

function segColor(i, n, alpha = 1) {
  const t = n <= 1 ? 1 : i / (n - 1);
  if (alpha >= 0.999) return skinTone(t);
  const meta = SKIN_META[skinId] || SKIN_META.classic;
  let h = skinHueBase();
  if (skinId === "rainbow") h = (h + t * 120) % 360;
  const s = Math.min(95, meta.s + (mode === "agent" ? 10 : 0));
  const l = meta.l - (1 - t) * 14 + (mode === "agent" ? 4 : 0);
  return `hsla(${h} ${s}% ${l}% / ${alpha})`;
}

/** Single continuous path through centers with rounded corners. */
function buildSnakePath(pts, cornerR) {
  const path = new Path2D();
  if (pts.length < 2) return path;
  path.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length - 1; i++) {
    const prev = pts[i - 1];
    const cur = pts[i];
    const next = pts[i + 1];
    const d1 = Math.hypot(cur.x - prev.x, cur.y - prev.y);
    const d2 = Math.hypot(next.x - cur.x, next.y - cur.y);
    const r = Math.min(cornerR, d1 * 0.45, d2 * 0.45);
    if (r < 0.5 || d1 < 1e-6 || d2 < 1e-6) {
      path.lineTo(cur.x, cur.y);
      continue;
    }
    const before = {
      x: cur.x - ((cur.x - prev.x) / d1) * r,
      y: cur.y - ((cur.y - prev.y) / d1) * r,
    };
    const after = {
      x: cur.x + ((next.x - cur.x) / d2) * r,
      y: cur.y + ((next.y - cur.y) / d2) * r,
    };
    path.lineTo(before.x, before.y);
    path.quadraticCurveTo(cur.x, cur.y, after.x, after.y);
  }
  const last = pts[pts.length - 1];
  path.lineTo(last.x, last.y);
  return path;
}

function bodyGradient(pts, kind) {
  const a = pts[0];
  const b = pts[pts.length - 1];
  const g = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
  if (skinId === "rainbow") {
    g.addColorStop(0, skinTone(0, kind));
    g.addColorStop(0.35, skinTone(0.35, kind));
    g.addColorStop(0.7, skinTone(0.7, kind));
    g.addColorStop(1, skinTone(1, kind));
  } else {
    g.addColorStop(0, skinTone(0, kind));
    g.addColorStop(1, skinTone(1, kind));
  }
  return g;
}

function animateCounters() {
  if (reduceMotion) {
    dispScore = state.score;
    dispHigh = highScore;
  } else {
    dispScore += (state.score - dispScore) * 0.28;
    dispHigh += (highScore - dispHigh) * 0.28;
    if (Math.abs(dispScore - state.score) < 0.05) dispScore = state.score;
    if (Math.abs(dispHigh - highScore) < 0.05) dispHigh = highScore;
  }
  const nextScore = String(Math.round(dispScore));
  const nextHigh = String(Math.round(dispHigh));
  if (elScore) {
    if (elScore.textContent !== nextScore) {
      elScore.textContent = nextScore;
      if (!reduceMotion) {
        elScore.classList.remove("pop");
        void elScore.offsetWidth;
        elScore.classList.add("pop");
      }
    }
  }
  if (elKpiApples) elKpiApples.textContent = nextScore;
  if (elHigh) elHigh.textContent = nextHigh;
  if (elKpiBest) elKpiBest.textContent = nextHigh;
}

function loadSessionStats() {
  try {
    const raw = sessionStorage.getItem(SS_KEY);
    if (raw) return JSON.parse(raw);
  } catch {
    /* ignore */
  }
  return {
    games: 0,
    applesSum: 0,
    best: 0,
    wall: 0,
    body: 0,
    timeout: 0,
    won: 0,
    last: "",
  };
}

function saveSessionStats() {
  try {
    sessionStorage.setItem(SS_KEY, JSON.stringify(sessionStats));
  } catch {
    /* ignore */
  }
}

function renderSessionStats() {
  if (elSsGames) elSsGames.textContent = String(sessionStats.games);
  if (elSsBest) elSsBest.textContent = String(sessionStats.best);
  if (elSsAvg)
    elSsAvg.textContent =
      sessionStats.games > 0
        ? (sessionStats.applesSum / sessionStats.games).toFixed(1)
        : "—";
  if (elSsWall) elSsWall.textContent = String(sessionStats.wall);
  if (elSsBody) elSsBody.textContent = String(sessionStats.body);
  if (elSsTimeout) elSsTimeout.textContent = String(sessionStats.timeout);
  if (elSsEnds) {
    elSsEnds.textContent = `wall ${sessionStats.wall} · body ${sessionStats.body} · timeout ${sessionStats.timeout}`;
  }
  const last = sessionStats.last || "";
  if (elSsLast) elSsLast.textContent = last;
  if (elSsLastRow) elSsLastRow.hidden = !last;
}

function themeColor(name, fallback) {
  const v = getComputedStyle(document.documentElement)
    .getPropertyValue(name)
    .trim();
  return v || fallback;
}

/**
 * Snake audio — restrained UI / board palette (not arcade toy beeps).
 * Soft plucks, muffled impacts, quiet confirms.
 */
let masterGain = null;
let noiseCache = null;

function ensureAudio() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    audioCtx = new AC();
    masterGain = audioCtx.createGain();
    masterGain.gain.value = 0.5;
    masterGain.connect(audioCtx.destination);
  }
  if (audioCtx?.state === "suspended") void audioCtx.resume();
}

function bus() {
  ensureAudio();
  return masterGain;
}

function makeNoise(seconds = 0.8) {
  if (!audioCtx) return null;
  if (noiseCache && noiseCache.duration >= seconds - 0.01) return noiseCache;
  const n = Math.floor(audioCtx.sampleRate * seconds);
  const buf = audioCtx.createBuffer(1, n, audioCtx.sampleRate);
  const data = buf.getChannelData(0);
  let last = 0;
  for (let i = 0; i < n; i++) {
    const white = Math.random() * 2 - 1;
    last = (last + 0.025 * white) / 1.025;
    data[i] = last * 3.2;
  }
  noiseCache = buf;
  return buf;
}

function envGain(g, peak, attack, hold, release, t0) {
  g.gain.cancelScheduledValues(t0);
  g.gain.setValueAtTime(0.0001, t0);
  g.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak), t0 + attack);
  g.gain.setValueAtTime(Math.max(0.0002, peak), t0 + attack + hold);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + attack + hold + release);
}

/** Soft board tick when a run starts. */
function sfxReady() {
  if (muted || !bus()) return;
  try {
    const t0 = audioCtx.currentTime;
    const o = audioCtx.createOscillator();
    const f = audioCtx.createBiquadFilter();
    const g = audioCtx.createGain();
    o.type = "sine";
    o.frequency.setValueAtTime(180, t0);
    o.frequency.exponentialRampToValueAtTime(240, t0 + 0.12);
    f.type = "lowpass";
    f.frequency.value = 600;
    envGain(g, 0.045, 0.015, 0.04, 0.12, t0);
    o.connect(f);
    f.connect(g);
    g.connect(masterGain);
    o.start(t0);
    o.stop(t0 + 0.22);
  } catch {
    /* ignore */
  }
}

/** Apple pickup — short filtered pluck + tiny grit (score lifts pitch gently). */
function sfxEat(score = 0) {
  if (muted || !bus()) return;
  try {
    const t0 = audioCtx.currentTime;
    const lift = Math.min(8, score) * 8;
    const o = audioCtx.createOscillator();
    const f = audioCtx.createBiquadFilter();
    const g = audioCtx.createGain();
    o.type = "triangle";
    o.frequency.setValueAtTime(280 + lift, t0);
    o.frequency.exponentialRampToValueAtTime(190 + lift * 0.5, t0 + 0.11);
    f.type = "lowpass";
    f.frequency.setValueAtTime(1400, t0);
    f.frequency.exponentialRampToValueAtTime(420, t0 + 0.1);
    envGain(g, 0.06, 0.004, 0.02, 0.1, t0);
    o.connect(f);
    f.connect(g);
    g.connect(masterGain);
    o.start(t0);
    o.stop(t0 + 0.16);

    const buf = makeNoise(0.5);
    if (!buf) return;
    const dust = audioCtx.createBufferSource();
    dust.buffer = buf;
    const hp = audioCtx.createBiquadFilter();
    hp.type = "bandpass";
    hp.frequency.value = 1800;
    hp.Q.value = 3;
    const dg = audioCtx.createGain();
    envGain(dg, 0.028, 0.002, 0.01, 0.05, t0);
    dust.connect(hp);
    hp.connect(dg);
    dg.connect(masterGain);
    dust.start(t0);
    dust.stop(t0 + 0.08);
  } catch {
    /* ignore */
  }
}

/** New high — quiet confirm, not a jingle. */
function sfxHighScore() {
  if (muted || !bus()) return;
  try {
    const t0 = audioCtx.currentTime;
    const o = audioCtx.createOscillator();
    const f = audioCtx.createBiquadFilter();
    const g = audioCtx.createGain();
    o.type = "sine";
    o.frequency.setValueAtTime(360, t0);
    o.frequency.exponentialRampToValueAtTime(440, t0 + 0.22);
    f.type = "bandpass";
    f.frequency.value = 400;
    f.Q.value = 2.5;
    envGain(g, 0.04, 0.02, 0.08, 0.28, t0);
    o.connect(f);
    f.connect(g);
    g.connect(masterGain);
    o.start(t0);
    o.stop(t0 + 0.42);
  } catch {
    /* ignore */
  }
}

function sfxWall() {
  if (muted || !bus()) return;
  try {
    const t0 = audioCtx.currentTime;
    const buf = makeNoise(0.6);
    if (!buf) return;
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    const lp = audioCtx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.setValueAtTime(520, t0);
    lp.frequency.exponentialRampToValueAtTime(140, t0 + 0.28);
    const g = audioCtx.createGain();
    envGain(g, 0.1, 0.004, 0.03, 0.28, t0);
    src.connect(lp);
    lp.connect(g);
    g.connect(masterGain);
    src.start(t0);
    src.stop(t0 + 0.4);

    const thud = audioCtx.createOscillator();
    const tg = audioCtx.createGain();
    thud.type = "sine";
    thud.frequency.setValueAtTime(88, t0);
    thud.frequency.exponentialRampToValueAtTime(42, t0 + 0.22);
    envGain(tg, 0.09, 0.005, 0.04, 0.22, t0);
    thud.connect(tg);
    tg.connect(masterGain);
    thud.start(t0);
    thud.stop(t0 + 0.32);
  } catch {
    /* ignore */
  }
}

function sfxBody() {
  if (muted || !bus()) return;
  try {
    const t0 = audioCtx.currentTime;
    const buf = makeNoise(0.5);
    if (!buf) return;
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    const bp = audioCtx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.value = 700;
    bp.Q.value = 1.6;
    const g = audioCtx.createGain();
    envGain(g, 0.085, 0.003, 0.025, 0.2, t0);
    src.connect(bp);
    bp.connect(g);
    g.connect(masterGain);
    src.start(t0);
    src.stop(t0 + 0.3);

    const o = audioCtx.createOscillator();
    const og = audioCtx.createGain();
    o.type = "triangle";
    o.frequency.setValueAtTime(160, t0);
    o.frequency.exponentialRampToValueAtTime(70, t0 + 0.18);
    envGain(og, 0.055, 0.004, 0.03, 0.18, t0);
    o.connect(og);
    og.connect(masterGain);
    o.start(t0);
    o.stop(t0 + 0.28);
  } catch {
    /* ignore */
  }
}

function sfxTimeout() {
  if (muted || !bus()) return;
  try {
    const t0 = audioCtx.currentTime;
    const o = audioCtx.createOscillator();
    const f = audioCtx.createBiquadFilter();
    const g = audioCtx.createGain();
    o.type = "sine";
    o.frequency.setValueAtTime(160, t0);
    o.frequency.exponentialRampToValueAtTime(70, t0 + 0.55);
    f.type = "lowpass";
    f.frequency.setValueAtTime(480, t0);
    f.frequency.exponentialRampToValueAtTime(100, t0 + 0.5);
    envGain(g, 0.05, 0.03, 0.1, 0.4, t0);
    o.connect(f);
    f.connect(g);
    g.connect(masterGain);
    o.start(t0);
    o.stop(t0 + 0.65);
  } catch {
    /* ignore */
  }
}

/** Board clear — restrained resolve, not a fanfare. */
function sfxWon() {
  if (muted || !bus()) return;
  try {
    const t0 = audioCtx.currentTime;
    const play = (freq, delay, peak) => {
      const o = audioCtx.createOscillator();
      const f = audioCtx.createBiquadFilter();
      const g = audioCtx.createGain();
      const t = t0 + delay;
      o.type = "sine";
      o.frequency.value = freq;
      f.type = "lowpass";
      f.frequency.value = 900;
      envGain(g, peak, 0.02, 0.1, 0.35, t);
      o.connect(f);
      f.connect(g);
      g.connect(masterGain);
      o.start(t);
      o.stop(t + 0.55);
    };
    play(220, 0, 0.05);
    play(330, 0.14, 0.045);
  } catch {
    /* ignore */
  }
}

function sfxEnd(reason) {
  if (reason === "won") sfxWon();
  else if (reason === "time up") sfxTimeout();
  else if (reason === "body") sfxBody();
  else sfxWall();
}

function sfxMuteClick() {
  if (!bus()) return;
  try {
    const t0 = audioCtx.currentTime;
    const buf = makeNoise(0.4);
    if (!buf) return;
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    const f = audioCtx.createBiquadFilter();
    f.type = "bandpass";
    f.frequency.value = 1600;
    f.Q.value = 5;
    const g = audioCtx.createGain();
    envGain(g, 0.03, 0.002, 0.008, 0.035, t0);
    src.connect(f);
    f.connect(g);
    g.connect(masterGain);
    src.start(t0);
    src.stop(t0 + 0.07);
  } catch {
    /* ignore */
  }
}

function spawnConfetti() {
  const n = 28;
  for (let i = 0; i < n; i++) {
    confetti.push({
      x: LOGICAL * (0.2 + Math.random() * 0.6),
      y: LOGICAL * (0.15 + Math.random() * 0.2),
      vx: (Math.random() - 0.5) * 4.5,
      vy: -2 - Math.random() * 3.5,
      life: 1,
      hue: 90 + Math.random() * 80,
    });
  }
}

function drawConfetti() {
  if (!confetti.length) return;
  const next = [];
  for (const p of confetti) {
    p.x += p.vx;
    p.y += p.vy;
    p.vy += 0.12;
    p.life -= 0.018;
    if (p.life <= 0) continue;
    ctx.globalAlpha = Math.max(0, p.life);
    ctx.fillStyle = `hsl(${p.hue} 70% 60%)`;
    ctx.fillRect(p.x, p.y, 3.5, 3.5);
    next.push(p);
  }
  ctx.globalAlpha = 1;
  confetti = next;
}

function applyTheme(name) {
  const t = name === "forest" || name === "neon" ? name : "slate";
  document.documentElement.setAttribute("data-theme", t);
  localStorage.setItem(THEME_KEY, t);
  if (elTheme) elTheme.value = t;
}

function syncMuteBtn() {
  if (!btnMute) return;
  btnMute.innerHTML = muted
    ? '<span class="ico" aria-hidden="true">🔇</span>'
    : '<span class="ico" aria-hidden="true">♪</span>';
  btnMute.title = muted ? "Sound off" : "Sound on";
  btnMute.setAttribute("aria-pressed", muted ? "true" : "false");
}

const state = {
  snake: [],
  prevSnake: [],
  direction: 1,
  food: [0, 0],
  steps: 0,
  score: 0,
  alive: true,
  endReason: "",
};

elHigh.textContent = String(highScore);

function cell() {
  return LOGICAL / GRID;
}

function tickMs() {
  // speed 1..10 → ~280ms .. ~55ms
  const s = Number(elSpeed.value) || 5;
  let ms = 300 - (s - 1) * 27;
  // Agent: never step faster than ONNX can prefetch — overlapping wasm = main-thread jank
  if (mode === "agent") {
    const need = Math.max(80, Math.min(150, lastInferMs * 1.65 + 24));
    ms = Math.max(ms, need);
  }
  return ms;
}

function lastQueuedDir() {
  return dirQueue.length ? dirQueue[dirQueue.length - 1] : state.direction;
}

function consumeHumanDir() {
  return dirQueue.length ? dirQueue.shift() : state.direction;
}

function setupHiDPI() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  canvas.width = Math.round(LOGICAL * dpr);
  canvas.height = Math.round(LOGICAL * dpr);
  canvas.style.width = "100%";
  canvas.style.height = "auto";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function randInt(n) {
  return Math.floor(Math.random() * n);
}

function spawnFood() {
  const occupied = new Set(state.snake.map(([y, x]) => `${y},${x}`));
  const free = [];
  for (let y = 0; y < GRID; y++) {
    for (let x = 0; x < GRID; x++) {
      if (!occupied.has(`${y},${x}`)) free.push([y, x]);
    }
  }
  state.food = free.length
    ? free[randInt(free.length)]
    : state.snake[state.snake.length - 1];
  // Cosmetic only — score/obs still treat every fruit as one apple
  fruitKind = Math.random() < 0.08 ? "golden" : FRUIT_KINDS[randInt(FRUIT_KINDS.length)];
  fruitPop = reduceMotion ? 0 : 1;
}

function cloneSnake(s) {
  return s.map(([y, x]) => [y, x]);
}

function hideOverlay() {
  elOverlay.classList.add("hidden");
}

function showOverlay(msg, sub = "") {
  elOverlayMsg.textContent = msg;
  if (elOverlaySub) elOverlaySub.textContent = sub;
  elOverlay.classList.remove("hidden");
}

function resetGame() {
  const mid = Math.floor(GRID / 2);
  state.snake = [
    [mid, mid - 1],
    [mid, mid],
    [mid, mid + 1],
  ];
  state.prevSnake = cloneSnake(state.snake);
  state.direction = 1;
  state.steps = 0;
  state.score = 0;
  state.alive = true;
  state.endReason = "";
  phase = 0;
  eatBurst = 0;
  eatAt = null;
  deathFade = 0;
  eatBits = [];
  fruitPop = 0;
  prefetchPromise = null;
  prefetchDone = undefined;
  prefetchGen += 1;
  tipFlight = null;
  dirQueue = [];
  paused = false;
  btnPause.textContent = "Pause";
  hideOverlay();
  canvas.classList.remove("shake");
  dispScore = 0;
  if (elSteps) elSteps.textContent = "0";
  spawnFood();
  setProbs([0.25, 0.25, 0.25, 0.25], -1);
}

function inBounds(y, x) {
  return y >= 0 && y < GRID && x >= 0 && x < GRID;
}

function floodCount(startY, startX, blocked) {
  const key0 = `${startY},${startX}`;
  if (!inBounds(startY, startX) || blocked.has(key0)) return 0;
  const seen = new Set([key0]);
  const q = [[startY, startX]];
  while (q.length) {
    const [y, x] = q.shift();
    for (const [dy, dx] of DIRS) {
      const ny = y + dy;
      const nx = x + dx;
      const k = `${ny},${nx}`;
      if (!inBounds(ny, nx) || blocked.has(k) || seen.has(k)) continue;
      seen.add(k);
      q.push([ny, nx]);
    }
  }
  return seen.size;
}

function freeSpacePerAction() {
  const [hy, hx] = state.snake[state.snake.length - 1];
  const body = state.snake.map(([y, x]) => [y, x]);
  const bodySet = new Set(body.map(([y, x]) => `${y},${x}`));
  const cells = GRID * GRID || 1;
  const out = new Float32Array(4);
  for (let i = 0; i < 4; i++) {
    const [dy, dx] = DIRS[i];
    const ny = hy + dy;
    const nx = hx + dx;
    const nxtKey = `${ny},${nx}`;
    if (!inBounds(ny, nx) || bodySet.has(nxtKey)) {
      out[i] = 0;
      continue;
    }
    const newBody = new Set(bodySet);
    newBody.add(nxtKey);
    const eating = ny === state.food[0] && nx === state.food[1];
    if (!eating) {
      const [ty, tx] = body[0];
      newBody.delete(`${ty},${tx}`);
    }
    newBody.delete(nxtKey);
    out[i] = floodCount(ny, nx, newBody) / cells;
  }
  return out;
}

function tailDistanceFrac() {
  const [hy, hx] = state.snake[state.snake.length - 1];
  const [ty, tx] = state.snake[0];
  const g = GRID - 1 || 1;
  return (Math.abs(hy - ty) + Math.abs(hx - tx)) / (2 * g);
}

function vectorObs() {
  const [hy, hx] = state.snake[state.snake.length - 1];
  const body = new Set(state.snake.map(([y, x]) => `${y},${x}`));
  const danger = new Float32Array(4);
  for (let i = 0; i < 4; i++) {
    const [dy, dx] = DIRS[i];
    const ny = hy + dy;
    const nx = hx + dx;
    if (!inBounds(ny, nx) || body.has(`${ny},${nx}`)) danger[i] = 1;
  }
  const direction = new Float32Array(4);
  direction[state.direction] = 1;
  const [fy, fx] = state.food;
  const g = GRID - 1 || 1;
  return Float32Array.from([
    ...danger,
    ...direction,
    (fx - hx) / g,
    (fy - hy) / g,
    state.snake.length / (GRID * GRID),
    Math.max(0, TRAIN_MAX_STEPS - Math.min(state.steps, TRAIN_MAX_STEPS)) /
      TRAIN_MAX_STEPS,
    ...freeSpacePerAction(),
    tailDistanceFrac(),
  ]);
}

/** Bar morph time tracks step period — slow speed → longer, flowy easing. */
function syncProbEase() {
  if (!elProbs) return;
  const ms = Math.round(Math.min(520, Math.max(160, tickMs() * 0.78)));
  elProbs.style.setProperty("--prob-ms", `${ms}ms`);
}

function flushProbsUi(probs, chosen, mutedFlag) {
  syncProbEase();
  if (elProbs) elProbs.classList.toggle("muted", mutedFlag);
  document.querySelectorAll(".top-move").forEach((n) => n.remove());
  for (let i = 0; i < 4; i++) {
    const name = ACT_NAMES[i];
    const pct = mutedFlag ? 0 : Math.round(probs[i] * 100);
    const bar = document.getElementById(`p-${name}`);
    const lab = document.getElementById(`pv-${name}`);
    const row = document.querySelector(`.prob-row[data-act="${name}"]`);
    // Target width = exact %; CSS eases the fill so it does not snap
    if (bar) bar.style.width = mutedFlag ? "0%" : `${pct}%`;
    if (lab) lab.textContent = mutedFlag ? "—" : `${pct}%`;
    if (row) row.classList.toggle("active", !mutedFlag && i === chosen);
  }
  // TOP chip beside direction name (Left / Up…), never on the % column
  if (!mutedFlag && chosen >= 0) {
    const row = document.querySelector(`.prob-row[data-act="${ACT_NAMES[chosen]}"]`);
    const dirLabel = row?.querySelector(":scope > span");
    if (dirLabel) {
      const badge = document.createElement("i");
      badge.className = "top-move";
      badge.textContent = "top";
      dirLabel.appendChild(badge);
    }
  }
}

/** Throttle DOM bar updates — at high speed, per-step style writes cause turn jank. */
function setProbs(probs, chosen, { muted = false } = {}) {
  lastProbs = probs;
  const now = performance.now();
  if (!muted && now - probsUiAt < 48) {
    probsUiPending = { probs, chosen, muted };
    if (!probsUiTimer) {
      probsUiTimer = setTimeout(() => {
        probsUiTimer = 0;
        probsUiAt = performance.now();
        if (probsUiPending) {
          flushProbsUi(
            probsUiPending.probs,
            probsUiPending.chosen,
            probsUiPending.muted,
          );
          probsUiPending = null;
        }
      }, 48);
    }
    return;
  }
  probsUiAt = now;
  probsUiPending = null;
  flushProbsUi(probs, chosen, muted);
}

function bumpHighScore() {
  if (state.score <= highScore) return false;
  highScore = state.score;
  localStorage.setItem(HS_KEY, String(highScore));
  unlockSkins();
  return true;
}

function recordSessionEnd(reason) {
  sessionStats.games += 1;
  sessionStats.applesSum += state.score;
  sessionStats.best = Math.max(sessionStats.best, state.score);
  if (reason === "wall") sessionStats.wall += 1;
  else if (reason === "body") sessionStats.body += 1;
  else if (reason === "time up") sessionStats.timeout += 1;
  else if (reason === "won") sessionStats.won += 1;
  const who = sessionMode === "agent" ? "Agent" : "You";
  const how =
    reason === "wall"
      ? "hit a wall"
      : reason === "body"
        ? "hit the body"
        : reason === "time up"
          ? "timed out"
          : reason === "won"
            ? "cleared the board"
            : "finished";
  sessionStats.last = `${who}: ${state.score} apples · ${how}`;
  saveSessionStats();
  renderSessionStats();
}

function endGame(reason) {
  state.alive = false;
  state.endReason = reason;
  playing = false;
  deathFade = reduceMotion ? 0 : 1;
  setStatus("dead", reason === "won" ? "Cleared" : "Dead");
  const isNewHs = bumpHighScore();
  recordSessionEnd(reason);
  if (!reduceMotion) {
    shakeUntil = performance.now() + 380;
    canvas.classList.remove("shake");
    void canvas.offsetWidth;
    canvas.classList.add("shake");
  }
  const label =
    reason === "won"
      ? "Board cleared!"
      : reason === "time up"
        ? "Time up"
        : reason === "wall"
          ? "Hit wall"
          : reason === "body"
            ? "Hit body"
            : "Game over";
  showOverlay(label, `${state.score} apples · Play again`);
  sfxEnd(reason);
  if (isNewHs) {
    spawnConfetti();
    sfxHighScore();
  }
}

function collisionKind(cell) {
  const [y, x] = cell;
  if (!inBounds(y, x)) return "wall";
  if (state.snake.some(([sy, sx]) => sy === y && sx === x)) return "body";
  return null;
}

function logicStep(action) {
  if (!state.alive) return;
  state.prevSnake = cloneSnake(state.snake);
  if (action !== OPP[state.direction]) state.direction = action;
  const [hy, hx] = state.snake[state.snake.length - 1];
  const [dy, dx] = DIRS[state.direction];
  const head = [hy + dy, hx + dx];
  state.steps += 1;

  const hit = collisionKind(head);
  if (hit) {
    endGame(hit);
    return;
  }

  state.snake.push(head);
  if (head[0] === state.food[0] && head[1] === state.food[1]) {
    state.score += 1;
    elScore.textContent = String(state.score);
    const isNewHs = bumpHighScore();
    eatBurst = 1;
    eatAt = [head[0], head[1]];
    sfxEat(state.score);
    spawnEatBits(head[1], head[0], fruitKind === "golden"); // brief, decays fast
    if (isNewHs) {
      spawnConfetti();
      sfxHighScore();
    }
    if (state.snake.length >= GRID * GRID) {
      endGame("won");
    } else {
      spawnFood();
    }
  } else {
    state.snake.shift();
  }

  if (state.alive && state.steps >= MAX_STEPS) {
    endGame("time up");
  }

  elSteps.textContent = String(state.steps);
}

async function queryAgentProbs() {
  if (!session) return null;
  const obs = vectorObs();
  const tensor = new ort.Tensor("float32", obs, [1, OBS_DIM]);
  const out = await session.run({ obs: tensor });
  const key = Object.keys(out)[0];
  const data = Array.from(out[key].data);
  let action;
  let probs;
  if (data.length === 4) {
    probs = data;
    action = probs.indexOf(Math.max(...probs));
  } else {
    action = Number(data[0]);
    probs = [0, 0, 0, 0];
    probs[action] = 1;
  }
  return { action, probs };
}

function kickPrefetch() {
  if (!session || !state.alive) {
    prefetchPromise = null;
    prefetchDone = null;
    return;
  }
  // Single-flight: never stack wasm runs (high-speed jank source)
  if (prefetchDone === undefined && prefetchPromise) return;

  const gen = ++prefetchGen;
  prefetchDone = undefined;
  const t0 = performance.now();
  prefetchPromise = queryAgentProbs()
    .then((r) => {
      lastInferMs = Math.max(8, performance.now() - t0);
      if (gen !== prefetchGen) return null;
      prefetchDone = r;
      return r;
    })
    .catch(() => {
      lastInferMs = Math.max(8, performance.now() - t0);
      if (gen !== prefetchGen) return null;
      prefetchDone = null;
      return null;
    });
}

/** Sync take — only if prefetch already settled. Avoids await microtask stall. */
function takeAgentActionSync() {
  if (prefetchDone === undefined) return null; // still running
  const result = prefetchDone;
  prefetchDone = undefined;
  prefetchPromise = null;
  if (!result) {
    setProbs([0, 0, 0, 0], -1, { muted: true });
    return 0;
  }
  setProbs(result.probs, result.action, { muted: false });
  return result.action;
}

async function takeAgentActionAsync() {
  let result = null;
  if (prefetchPromise) {
    result = await prefetchPromise;
  } else {
    const t0 = performance.now();
    result = await queryAgentProbs().catch(() => null);
    lastInferMs = Math.max(8, performance.now() - t0);
  }
  prefetchPromise = null;
  prefetchDone = undefined;
  if (!result) {
    setProbs([0, 0, 0, 0], -1, { muted: true });
    return 0;
  }
  setProbs(result.probs, result.action, { muted: false });
  return result.action;
}

function tipProbsAsync() {
  if (!session) {
    setProbs([0, 0, 0, 0], -1, { muted: true });
    return;
  }
  // Single-flight — stacking tips at high speed stalls the main thread
  if (tipFlight) return;
  tipFlight = queryAgentProbs()
    .then((tip) => {
      if (!tip) setProbs([0, 0, 0, 0], -1, { muted: true });
      else setProbs(tip.probs, tip.action, { muted: false });
    })
    .catch(() => setProbs([0, 0, 0, 0], -1, { muted: true }))
    .finally(() => {
      tipFlight = null;
    });
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

/**
 * Orthogonal draw path (tail → head). Body corners stay on grid cell
 * centers; only the head tip and tail tip slide. Avoids diagonal “shear”
 * at turns that independent per-joint lerp causes.
 */
function snakeDrawPoints(t) {
  const cur = state.snake;
  const prev = state.prevSnake;
  const n = cur.length;
  if (!n) return [];
  if (!prev.length || t >= 1) {
    return cur.map(([y, x]) => ({ x, y }));
  }

  const pts = [];
  const oldHead = prev[prev.length - 1];
  const newHead = cur[n - 1];

  if (cur.length > prev.length) {
    // Grew: keep full previous body (tail stays put) + extend head — flowing, not a freeze
    for (let i = 0; i < prev.length; i++) {
      pts.push({ x: prev[i][1], y: prev[i][0] });
    }
    pts.push({
      x: lerp(oldHead[1], newHead[1], t),
      y: lerp(oldHead[0], newHead[0], t),
    });
    return pts;
  }

  // Normal move: retract old tail, hold body on cur grid, extend head
  const oldTail = prev[0];
  const newTail = cur[0];
  pts.push({
    x: lerp(oldTail[1], newTail[1], t),
    y: lerp(oldTail[0], newTail[0], t),
  });
  for (let i = 0; i < n - 1; i++) {
    pts.push({ x: cur[i][1], y: cur[i][0] });
  }
  pts.push({
    x: lerp(oldHead[1], newHead[1], t),
    y: lerp(oldHead[0], newHead[0], t),
  });
  return pts;
}

function spawnEatBits(fx, fy, golden) {
  if (reduceMotion) return;
  eatBits = []; // only the latest eat burst
  const c = cell();
  const cx = fx * c + c / 2;
  const cy = fy * c + c / 2;
  const n = golden ? 8 : 5;
  for (let i = 0; i < n; i++) {
    const a = Math.random() * Math.PI * 2;
    const sp = 0.9 + Math.random() * 1.4;
    eatBits.push({
      x: cx,
      y: cy,
      vx: Math.cos(a) * sp,
      vy: Math.sin(a) * sp,
      life: 1,
      golden,
    });
  }
}

function drawEatBits() {
  const next = [];
  for (const p of eatBits) {
    p.x += p.vx;
    p.y += p.vy;
    p.life -= reduceMotion ? 1 : 0.1;
    if (p.life <= 0) continue;
    ctx.globalAlpha = Math.max(0, p.life);
    ctx.fillStyle = p.golden ? "#f0d56a" : "#e45d5d";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 1.8, 0, Math.PI * 2);
    ctx.fill();
    next.push(p);
  }
  ctx.globalAlpha = 1;
  eatBits = next;
}

function drawApple(fx, fy, pulse) {
  const c = cell();
  const cx = fx * c + c / 2;
  const cy = fy * c + c / 2;
  const pop = fruitPop > 0 ? 0.15 * fruitPop : 0;
  const wobble = reduceMotion ? 0 : Math.sin(pulse) * 0.08;
  const r = c * (0.3 + pop) * (1 + wobble * 0.5);
  const colors = {
    apple: "#e45d5d",
    cherry: "#d63b5c",
    orange: "#e89a3a",
    berry: "#7b5cff",
    golden: "#f0d56a",
  };
  if (fruitKind === "golden" && !reduceMotion) {
    ctx.beginPath();
    ctx.fillStyle = "rgba(240, 213, 106, 0.22)";
    ctx.arc(cx, cy, r * 1.7, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.beginPath();
  ctx.fillStyle = colors[fruitKind] || colors.apple;
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.fillStyle = "#3dbe8c";
  const leafA = reduceMotion ? -0.5 : -0.5 + Math.sin(pulse * 0.7) * 0.25;
  ctx.ellipse(cx + r * 0.25, cy - r * 0.85, r * 0.35, r * 0.2, leafA, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#6b4a2e";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx, cy - r * 0.55);
  ctx.lineTo(cx + r * 0.15, cy - r * 1.05);
  ctx.stroke();
  if (fruitPop > 0) fruitPop = Math.max(0, fruitPop - 0.08);
}

function drawSnake(t, now) {
  const n = state.snake.length;
  if (!n) return;
  const c = cell();
  const gridPts = snakeDrawPoints(t);
  const pts = [];
  for (const p of gridPts) {
    const px = p.x * c + c / 2;
    const py = p.y * c + c / 2;
    const last = pts[pts.length - 1];
    if (last && Math.hypot(px - last.x, py - last.y) < 0.5) continue;
    pts.push({ x: px, y: py });
  }
  if (pts.length < 1) return;

  const fade = state.alive ? 1 : Math.max(0, deathFade);
  if (!state.alive && deathFade > 0) {
    deathFade = Math.max(0, deathFade - (reduceMotion ? 1 : 0.03));
  }
  if (fade <= 0.01) return;

  const head = pts[pts.length - 1];
  // Industry canvas snake: one constant-width stroke, round caps = soft tail (no taper)
  const bodyW = c * 0.56;
  const cornerR = c * 0.4;
  const path = buildSnakePath(pts, cornerR);

  ctx.save();
  ctx.globalAlpha = fade;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (pts.length >= 2) {
    ctx.strokeStyle = bodyGradient(pts, { outline: true });
    ctx.lineWidth = bodyW + c * 0.12;
    ctx.stroke(path);

    ctx.strokeStyle = bodyGradient(pts, {});
    ctx.lineWidth = bodyW;
    ctx.stroke(path);

    ctx.strokeStyle = bodyGradient(pts, { highlight: true });
    ctx.lineWidth = Math.max(2, bodyW * 0.26);
    ctx.stroke(path);
  } else {
    ctx.beginPath();
    ctx.fillStyle = skinTone(1, { outline: true });
    ctx.arc(head.x, head.y, bodyW * 0.55, 0, Math.PI * 2);
    ctx.fill();
  }

  // Head on top — soft glow only here
  if (!reduceMotion) {
    ctx.beginPath();
    ctx.fillStyle = skinTone(1);
    ctx.globalAlpha = fade * 0.22;
    ctx.arc(head.x, head.y, bodyW * 0.85, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = fade;
  }
  ctx.beginPath();
  ctx.fillStyle = skinTone(1, { outline: true });
  ctx.arc(head.x, head.y, bodyW * 0.55, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.fillStyle = skinTone(1);
  ctx.arc(head.x, head.y, bodyW * 0.46, 0, Math.PI * 2);
  ctx.fill();

  const [dy, dx] = DIRS[state.direction];
  const ex = head.x + dx * c * 0.12;
  const ey = head.y + dy * c * 0.12;
  const ox = -dy * c * 0.14;
  const oy = dx * c * 0.14;

  if (headStyle === "shades") {
    ctx.fillStyle = "rgb(15,20,25)";
    ctx.fillRect(ex - c * 0.2, ey - c * 0.08, c * 0.4, c * 0.12);
  } else if (headStyle === "hat") {
    ctx.fillStyle = "rgb(40,30,20)";
    ctx.fillRect(head.x - c * 0.22, head.y - c * 0.48, c * 0.44, c * 0.12);
    ctx.fillRect(head.x - c * 0.14, head.y - c * 0.62, c * 0.28, c * 0.16);
  } else {
    ctx.fillStyle = "rgb(15,20,25)";
    ctx.beginPath();
    ctx.arc(ex + ox, ey + oy, c * 0.07, 0, Math.PI * 2);
    ctx.arc(ex - ox, ey - oy, c * 0.07, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "rgb(255,255,255)";
    ctx.beginPath();
    ctx.arc(ex + ox + dx * 1.5, ey + oy + dy * 1.5, c * 0.03, 0, Math.PI * 2);
    ctx.arc(ex - ox + dx * 1.5, ey - oy + dy * 1.5, c * 0.03, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

/** Eat FX only — short ring + dots at the bite cell, not on the head forever. */
function drawEatFx() {
  if (eatBurst <= 0 || !eatAt) {
    eatBurst = 0;
    eatAt = null;
    return;
  }
  const c = cell();
  const [eby, ebx] = eatAt;
  const cx = ebx * c + c / 2;
  const cy = eby * c + c / 2;
  const a = eatBurst;
  ctx.strokeStyle = `rgba(228, 93, 93, ${0.55 * a})`;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, c * (0.22 + (1 - a) * 0.28), 0, Math.PI * 2);
  ctx.stroke();
  eatBurst = Math.max(0, eatBurst - (reduceMotion ? 1 : 0.14));
  if (eatBurst <= 0) {
    eatBurst = 0;
    eatAt = null;
  }
}

function draw(now) {
  const c = cell();
  const board = themeColor("--board", "#121820");
  ctx.fillStyle = board;
  ctx.fillRect(0, 0, LOGICAL, LOGICAL);

  // Subtle checkerboard
  const a = themeColor("--line", "#2a3542");
  for (let y = 0; y < GRID; y++) {
    for (let x = 0; x < GRID; x++) {
      if ((x + y) % 2 === 0) continue;
      ctx.fillStyle = a;
      ctx.globalAlpha = 0.22;
      ctx.fillRect(x * c, y * c, c, c);
    }
  }
  ctx.globalAlpha = 1;

  const t = tickBusy ? 1 : Math.min(1, Math.max(0, phase));
  const pulse = now / 220;
  drawApple(state.food[1], state.food[0], pulse);
  drawSnake(t, now);
  drawEatFx();
  drawEatBits();
  drawConfetti();
  animateCounters();

  if (now < shakeUntil) {
    ctx.fillStyle = "rgba(228, 93, 93, 0.08)";
    ctx.fillRect(0, 0, LOGICAL, LOGICAL);
  }
}

function humanStep() {
  if (elProbsTitle) elProbsTitle.textContent = "Next move";
  tipProbsAsync();
  logicStep(consumeHumanDir());
}

function finishAgentStep(action) {
  if (!state.alive || mode !== "agent") return;
  logicStep(action);
  if (phase >= 1) phase -= 1;
  else phase = 0;
  if (state.alive) kickPrefetch();
}

/** Prefer sync step when ONNX prefetch is ready — zero pause between cells. */
function agentStep() {
  if (tickBusy || !session) return;
  if (elProbsTitle) elProbsTitle.textContent = "Next move";

  const syncAction = takeAgentActionSync();
  if (syncAction !== null) {
    finishAgentStep(syncAction);
    return;
  }

  // Rare: prefetch still in flight — hold slide end until it lands
  tickBusy = true;
  void takeAgentActionAsync()
    .then((action) => {
      if (!state.alive || mode !== "agent") return;
      finishAgentStep(action);
    })
    .catch((err) => {
      console.error(err);
      setStatus("dead", "Error");
      mode = "idle";
      playing = false;
    })
    .finally(() => {
      tickBusy = false;
    });
}

function frame(ts) {
  rafId = requestAnimationFrame(frame);
  if (!lastTs) lastTs = ts;
  const dt = Math.min(50, ts - lastTs);
  lastTs = ts;

  if (countdownEnds && mode !== "idle" && state.alive) {
    if (ts < countdownEnds) {
      const left = Math.max(1, Math.ceil((countdownEnds - ts) / 1000));
      showOverlay(String(left), "Get ready");
      btnAgain.classList.add("hidden");
      playing = false;
      setStatus(mode === "agent" ? "agent" : "human", "Ready");
    } else {
      countdownEnds = 0;
      playing = true;
      hideOverlay();
      btnAgain.classList.remove("hidden");
      phase = 0;
      dirQueue = [];
      setStatus(mode === "agent" ? "agent" : "human", mode === "agent" ? "Agent" : "You");
      if (mode === "agent") kickPrefetch();
    }
  }

  // Fixed timestep + remainder keep (industry). Constant cell speed. No boost/snap.
  if (state.alive && playing && !paused && mode !== "idle" && !tickBusy) {
    const period = tickMs();
    phase += dt / period;
    while (phase >= 1 && state.alive && playing && !paused && !tickBusy) {
      if (mode === "human") {
        phase -= 1;
        humanStep();
      } else if (mode === "agent") {
        // Hold visual at end of slide (t=1) until ONNX returns; then phase -= 1
        void agentStep();
        break;
      } else {
        break;
      }
    }
  }

  draw(ts);
}

function startLoop() {
  if (!rafId) {
    lastTs = 0;
    rafId = requestAnimationFrame(frame);
  }
}

async function refreshAgentTip() {
  if (!session || !state.alive) {
    setProbs([0, 0, 0, 0], -1, { muted: true });
    return;
  }
  const tip = await queryAgentProbs();
  if (tip) setProbs(tip.probs, tip.action, { muted: false });
  else setProbs([0, 0, 0, 0], -1, { muted: true });
}

function syncTouchPad() {
  const pad = document.getElementById("touch-pad");
  if (!pad) return;
  const human = mode === "human";
  pad.classList.toggle("touch-pad--off", !human);
  document.body.classList.toggle("sn-manual", human);
  const keys = document.getElementById("play-hint");
  if (keys) keys.hidden = !human;
}

function setMode(next, statusText) {
  mode = next;
  sessionMode = next;
  paused = false;
  playing = false;
  // Locked: 1.5s ready (055a5aa) — do not put 3s / 3-2-1 back
  countdownEnds = performance.now() + 1500;
  ensureAudio();
  sfxReady();
  btnPause.textContent = "Pause";
  resetGame();
  if (elProbsTitle) elProbsTitle.textContent = "Next move";
  setProbs([0, 0, 0, 0], -1, { muted: true });
  syncPilotButtons();
  setStatus(next === "agent" ? "agent" : "human", "Ready");
  showOverlay("2", "Get ready");
  btnAgain.classList.add("hidden");
  syncTouchPad();
  startLoop();
  void refreshAgentTip();
}

btnAgent.addEventListener("click", () => setMode("agent", "agent"));
btnHuman.addEventListener("click", () => setMode("human", "human"));
btnPause.addEventListener("click", () => {
  if (mode === "idle" || !state.alive || countdownEnds) return;
  paused = !paused;
  btnPause.textContent = paused ? "Resume" : "Pause";
  if (paused) setStatus("paused", "Paused");
  else setStatus(mode === "agent" ? "agent" : "human", mode === "agent" ? "Agent" : "You");
});
btnReset.addEventListener("click", () => {
  const keep = mode === "idle" ? "agent" : mode;
  setMode(keep, keep);
});
btnAgain.addEventListener("click", () => {
  const keep = mode === "idle" ? "agent" : mode;
  setMode(keep, keep);
});

/**
 * Buffer a turn (max 2). Compare reverse vs last queued dir — not only
 * current facing — so quick up-then-left works (Aurelia / browser-Snake pattern).
 * Never changes speed or snaps the slide.
 */
function queueHumanAction(act) {
  if (mode === "idle") {
    setMode("human", "human");
    // fall through after mode starts (countdown); queue for after ready
  }
  if (mode !== "human" && mode !== "idle") return;
  const last = lastQueuedDir();
  if (act === OPP[last]) return;
  if (act === last) return;
  if (dirQueue.length >= 2) return;
  dirQueue.push(act);
}

window.addEventListener("keydown", (e) => {
  const map = {
    ArrowUp: 0,
    KeyW: 0,
    ArrowRight: 1,
    KeyD: 1,
    ArrowDown: 2,
    KeyS: 2,
    ArrowLeft: 3,
    KeyA: 3,
  };
  if (e.code === "Space") {
    e.preventDefault();
    btnPause.click();
    return;
  }
  if (map[e.code] !== undefined) {
    e.preventDefault();
    queueHumanAction(map[e.code]);
  }
});

// Mobile: swipe on board (industry HTML5 Snake) + on-screen pad
let touchX = 0;
let touchY = 0;
canvas.addEventListener(
  "touchstart",
  (e) => {
    const t = e.changedTouches[0];
    touchX = t.clientX;
    touchY = t.clientY;
    e.preventDefault();
  },
  { passive: false },
);
canvas.addEventListener(
  "touchmove",
  (e) => {
    e.preventDefault();
  },
  { passive: false },
);
canvas.addEventListener(
  "touchend",
  (e) => {
    const t = e.changedTouches[0];
    const dx = t.clientX - touchX;
    const dy = t.clientY - touchY;
    e.preventDefault();
    if (Math.hypot(dx, dy) < 28) return;
    queueHumanAction(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 1 : 3) : dy > 0 ? 2 : 0);
  },
  { passive: false },
);

const elTouchPad = document.getElementById("touch-pad");
if (elTouchPad) {
  elTouchPad.classList.add("touch-pad--off"); // idle until Play yourself
  elTouchPad.addEventListener("pointerdown", (e) => {
    const btn = e.target.closest("button[data-dir]");
    if (!btn) return;
    e.preventDefault();
    const act = Number(btn.getAttribute("data-dir"));
    if (Number.isFinite(act)) queueHumanAction(act);
  });
}

if (elSpeed) {
  elSpeed.addEventListener("input", () => syncProbEase());
}

window.addEventListener("resize", setupHiDPI);

if (elTheme) {
  elTheme.addEventListener("change", () => applyTheme(elTheme.value));
}
if (elSkin) {
  elSkin.addEventListener("change", () => {
    if (elSkin.value === "rainbow" && elOptRainbow?.disabled) {
      elSkin.value = skinId;
      return;
    }
    skinId = elSkin.value;
    localStorage.setItem(SKIN_KEY, skinId);
  });
}
if (elHeadStyle) {
  elHeadStyle.addEventListener("change", () => {
    headStyle = elHeadStyle.value;
    localStorage.setItem(HEAD_KEY, headStyle);
  });
}
if (btnMute) {
  btnMute.addEventListener("click", () => {
    muted = !muted;
    localStorage.setItem(MUTE_KEY, muted ? "1" : "0");
    syncMuteBtn();
    if (!muted) {
      ensureAudio();
      sfxMuteClick();
    }
  });
}
if (btnShare) {
  btnShare.addEventListener("click", async () => {
    const text = `Snake ONNX · high score ${highScore} · free-space PPO (RL Game Lab)`;
    try {
      if (navigator.share) {
        await navigator.share({ title: "RL Game Lab Snake", text });
      } else if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
        btnShare.title = "Copied";
        btnShare.innerHTML = '<span class="ico" aria-hidden="true">✓</span>';
        setTimeout(() => {
          btnShare.title = "Share high score";
          btnShare.innerHTML = '<span class="ico" aria-hidden="true">↗</span>';
        }, 1200);
      }
    } catch {
      /* user cancel / deny */
    }
  });
}

if (elBrain) {
  elBrain.addEventListener("change", () => {
    const id = elBrain.value;
    setStatus("idle", "Loading brain");
    btnAgent.disabled = true;
    btnHuman.disabled = true;
    loadBrainSession(id)
      .then(() => {
        setStatus("idle", "Ready");
        btnAgent.disabled = false;
        btnHuman.disabled = false;
        if (mode === "agent" || mode === "human") resetGame();
      })
      .catch((err) => {
        console.error(err);
        setStatus("dead", "Brain missing");
      });
  });
}

async function boot() {
  applyTheme(localStorage.getItem(THEME_KEY) || "slate");
  syncMuteBtn();
  renderSessionStats();
  setupHiDPI();
  setStatus("idle", "Loading");
  unlockSkins();
  if (elSkin && SKIN_META[skinId]) elSkin.value = skinId;
  if (elHeadStyle) elHeadStyle.value = headStyle;
  startLoop();
  resetGame();
  draw(performance.now());
  try {
    const catRes = await fetch("./models/brains.json", { cache: "no-store" });
    if (!catRes.ok) throw new Error(`brains.json ${catRes.status}`);
    brainCatalog = await catRes.json();
    fillBrainSelect();
    await loadBrainSession(brainId);
    setStatus("idle", "Ready");
    btnAgent.disabled = false;
    btnHuman.disabled = false;
  } catch (err) {
    console.error(err);
    setStatus("dead", "Model missing");
    btnAgent.disabled = true;
  }
}

btnAgent.disabled = true;
btnHuman.disabled = true;
boot();
