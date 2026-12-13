/**
 * Starfall — cinematic Lunar descent.
 * Pages-first: ONNX + Planck in-tab (like Snake). Optional FastAPI when online.
 */
import { createBrowserSession, loadBrowserBrain } from "./lunar_browser.js";

const API = "";
/** Matches Gymnasium LEG_DOWN/SCALE normalized by VIEWPORT_H/(2·SCALE). */
const FOOT_OBS = 0.09;
const MUTE_KEY = "rlgl_starfall_mute";
const browserPlay = createBrowserSession();
/** @type {"browser" | "api"} */
let playBackend = "browser";

/**
 * Starfall audio — lander / vacuum craft palette (not Snake arcade beeps).
 * Filtered noise plume + sub rumble; contact thuds; hollow misses.
 */
let audioCtx = null;
let masterGain = null;
let muted = localStorage.getItem(MUTE_KEY) === "1";
/** @type {null | { noise: AudioBufferSourceNode, rumble: OscillatorNode, rumble2: OscillatorNode, gain: GainNode, filter: BiquadFilterNode }} */
let mainEngine = null;
let rcsAt = 0;
let noiseCache = null;

/** Verified stress drop — Storm agent lands (seed 41, ret ~115). */
const SHOWCASE_DROP = { x: -0.4, y: 1.1, angle: 0.25 };
const SHOWCASE_SEED = 41;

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
  windPill: document.getElementById("wind-pill"),
  modelPill: document.getElementById("model-pill"),
  caption: document.getElementById("stage-caption"),
  hudReturn: document.getElementById("hud-return"),
  hudAlt: document.getElementById("hud-alt"),
  hudVx: document.getElementById("hud-vx"),
  hudVy: document.getElementById("hud-vy"),
  hudAtt: document.getElementById("hud-att"),
  hudStreak: document.getElementById("hud-streak"),
  fuelBar: document.getElementById("fuel-bar"),
  fuelLab: document.getElementById("fuel-lab"),
  btnPlay: document.getElementById("btn-play"),
  btnPause: document.getElementById("btn-pause"),
  btnReset: document.getElementById("btn-reset"),
  btnAgain: document.getElementById("btn-again"),
  btnAgentReplay: document.getElementById("btn-agent-replay"),
  btnAgent: document.getElementById("btn-agent"),
  btnHuman: document.getElementById("btn-human"),
  btnStd: document.getElementById("btn-std"),
  btnHard: document.getElementById("btn-hard"),
  btnPlace: document.getElementById("btn-place"),
  btnNormal: document.getElementById("btn-normal"),
  btnShowcase: document.getElementById("btn-showcase"),
  btnDuel: document.getElementById("btn-duel"),
  btnMute: document.getElementById("btn-mute"),
  thrust: document.getElementById("thrust-pad"),
  keysHint: document.getElementById("keys-hint"),
};

function ensureAudio() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    audioCtx = new AC();
    masterGain = audioCtx.createGain();
    masterGain.gain.value = 0.55;
    masterGain.connect(audioCtx.destination);
  }
  if (audioCtx?.state === "suspended") void audioCtx.resume();
}

function bus() {
  ensureAudio();
  return masterGain;
}

function makeNoiseBuffer(seconds = 1.5) {
  if (!audioCtx) return null;
  if (noiseCache && noiseCache.duration >= seconds - 0.01) return noiseCache;
  const n = Math.floor(audioCtx.sampleRate * seconds);
  const buf = audioCtx.createBuffer(1, n, audioCtx.sampleRate);
  const data = buf.getChannelData(0);
  let last = 0;
  for (let i = 0; i < n; i++) {
    // Brown-ish noise — denser plume, less hissy arcade white.
    const white = Math.random() * 2 - 1;
    last = (last + 0.02 * white) / 1.02;
    data[i] = last * 3.5;
  }
  noiseCache = buf;
  return buf;
}

function envGain(node, peak, attack, hold, release, t0) {
  node.gain.cancelScheduledValues(t0);
  node.gain.setValueAtTime(0.0001, t0);
  node.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak), t0 + attack);
  node.gain.setValueAtTime(Math.max(0.0002, peak), t0 + attack + hold);
  node.gain.exponentialRampToValueAtTime(0.0001, t0 + attack + hold + release);
}

function stopMainEngine(fade = 0.08) {
  if (!mainEngine || !audioCtx) {
    mainEngine = null;
    return;
  }
  const t0 = audioCtx.currentTime;
  try {
    mainEngine.gain.gain.cancelScheduledValues(t0);
    mainEngine.gain.gain.setValueAtTime(Math.max(0.0001, mainEngine.gain.gain.value), t0);
    mainEngine.gain.gain.exponentialRampToValueAtTime(0.0001, t0 + fade);
    const eng = mainEngine;
    setTimeout(() => {
      try {
        eng.noise.stop();
        eng.rumble.stop();
        eng.rumble2.stop();
      } catch {
        /* ignore */
      }
    }, fade * 1000 + 40);
  } catch {
    /* ignore */
  }
  mainEngine = null;
}

function startMainEngine() {
  if (muted || mainEngine || !bus()) return;
  const t0 = audioCtx.currentTime;
  const buf = makeNoiseBuffer(2);
  if (!buf) return;

  const noise = audioCtx.createBufferSource();
  noise.buffer = buf;
  noise.loop = true;

  const filter = audioCtx.createBiquadFilter();
  filter.type = "bandpass";
  filter.frequency.value = 280;
  filter.Q.value = 0.7;

  const rumble = audioCtx.createOscillator();
  rumble.type = "sine";
  rumble.frequency.value = 48;
  const rumble2 = audioCtx.createOscillator();
  rumble2.type = "triangle";
  rumble2.frequency.value = 72;

  const gain = audioCtx.createGain();
  gain.gain.value = 0.0001;

  noise.connect(filter);
  filter.connect(gain);
  rumble.connect(gain);
  rumble2.connect(gain);
  gain.connect(masterGain);

  gain.gain.exponentialRampToValueAtTime(0.085, t0 + 0.12);
  noise.start(t0);
  rumble.start(t0);
  rumble2.start(t0);
  mainEngine = { noise, rumble, rumble2, gain, filter };
}

/** Side RCS — short high-pressure jet, not a beep. */
function sfxRcs(side) {
  if (muted || !bus()) return;
  const now = performance.now();
  if (now - rcsAt < 55) return;
  rcsAt = now;
  const t0 = audioCtx.currentTime;
  const buf = makeNoiseBuffer(1);
  if (!buf) return;
  const src = audioCtx.createBufferSource();
  src.buffer = buf;
  const hp = audioCtx.createBiquadFilter();
  hp.type = "highpass";
  hp.frequency.value = side === "left" ? 900 : 1100;
  const bp = audioCtx.createBiquadFilter();
  bp.type = "bandpass";
  bp.frequency.value = side === "left" ? 1400 : 1650;
  bp.Q.value = 2.2;
  const g = audioCtx.createGain();
  envGain(g, 0.055, 0.008, 0.02, 0.09, t0);
  src.connect(hp);
  hp.connect(bp);
  bp.connect(g);
  g.connect(masterGain);
  src.start(t0);
  src.stop(t0 + 0.14);
}

function syncMuteBtn() {
  if (!els.btnMute) return;
  els.btnMute.innerHTML = muted
    ? '<span class="ico" aria-hidden="true">🔇</span>'
    : '<span class="ico" aria-hidden="true">♪</span>';
  els.btnMute.title = muted ? "Sound off" : "Sound on";
  els.btnMute.setAttribute("aria-pressed", muted ? "true" : "false");
}

/** Soft systems-arm — low sweep, no chirpy game cue. */
function sfxEngage() {
  if (muted || !bus()) return;
  const t0 = audioCtx.currentTime;
  const o = audioCtx.createOscillator();
  const f = audioCtx.createBiquadFilter();
  const g = audioCtx.createGain();
  o.type = "sine";
  o.frequency.setValueAtTime(62, t0);
  o.frequency.exponentialRampToValueAtTime(118, t0 + 0.28);
  f.type = "lowpass";
  f.frequency.setValueAtTime(220, t0);
  f.frequency.exponentialRampToValueAtTime(480, t0 + 0.25);
  envGain(g, 0.07, 0.04, 0.12, 0.22, t0);
  o.connect(f);
  f.connect(g);
  g.connect(masterGain);
  o.start(t0);
  o.stop(t0 + 0.45);
}

function sfxTouchdown() {
  if (muted || !bus()) return;
  const t0 = audioCtx.currentTime;
  // Body contact — deep thud
  const thud = audioCtx.createOscillator();
  const tg = audioCtx.createGain();
  thud.type = "sine";
  thud.frequency.setValueAtTime(95, t0);
  thud.frequency.exponentialRampToValueAtTime(38, t0 + 0.35);
  envGain(tg, 0.14, 0.01, 0.05, 0.45, t0);
  thud.connect(tg);
  tg.connect(masterGain);
  thud.start(t0);
  thud.stop(t0 + 0.55);

  // Dust / grit on pad
  const buf = makeNoiseBuffer(1);
  if (!buf) return;
  const dust = audioCtx.createBufferSource();
  dust.buffer = buf;
  const lf = audioCtx.createBiquadFilter();
  lf.type = "lowpass";
  lf.frequency.value = 340;
  const dg = audioCtx.createGain();
  envGain(dg, 0.05, 0.02, 0.08, 0.4, t0 + 0.04);
  dust.connect(lf);
  lf.connect(dg);
  dg.connect(masterGain);
  dust.start(t0 + 0.04);
  dust.stop(t0 + 0.6);

  // Quiet confirmation tone (narrow, distant — not a victory jingle)
  const ping = audioCtx.createOscillator();
  const pf = audioCtx.createBiquadFilter();
  const pg = audioCtx.createGain();
  ping.type = "sine";
  ping.frequency.value = 520;
  pf.type = "bandpass";
  pf.frequency.value = 520;
  pf.Q.value = 8;
  envGain(pg, 0.028, 0.01, 0.05, 0.55, t0 + 0.18);
  ping.connect(pf);
  pf.connect(pg);
  pg.connect(masterGain);
  ping.start(t0 + 0.18);
  ping.stop(t0 + 0.85);
}

function sfxImpact() {
  if (muted || !bus()) return;
  const t0 = audioCtx.currentTime;
  const buf = makeNoiseBuffer(1.2);
  if (!buf) return;

  const boom = audioCtx.createBufferSource();
  boom.buffer = buf;
  const lp = audioCtx.createBiquadFilter();
  lp.type = "lowpass";
  lp.frequency.setValueAtTime(900, t0);
  lp.frequency.exponentialRampToValueAtTime(120, t0 + 0.45);
  const bg = audioCtx.createGain();
  envGain(bg, 0.16, 0.005, 0.04, 0.55, t0);
  boom.connect(lp);
  lp.connect(bg);
  bg.connect(masterGain);
  boom.start(t0);
  boom.stop(t0 + 0.7);

  const sub = audioCtx.createOscillator();
  const sg = audioCtx.createGain();
  sub.type = "sine";
  sub.frequency.setValueAtTime(70, t0);
  sub.frequency.exponentialRampToValueAtTime(28, t0 + 0.5);
  envGain(sg, 0.12, 0.005, 0.06, 0.5, t0);
  sub.connect(sg);
  sg.connect(masterGain);
  sub.start(t0);
  sub.stop(t0 + 0.6);

  // Brief structural crack (filtered noise, not square beep)
  const crack = audioCtx.createBufferSource();
  crack.buffer = buf;
  const hp = audioCtx.createBiquadFilter();
  hp.type = "bandpass";
  hp.frequency.value = 2200;
  hp.Q.value = 4;
  const cg = audioCtx.createGain();
  envGain(cg, 0.07, 0.002, 0.015, 0.12, t0 + 0.02);
  crack.connect(hp);
  hp.connect(cg);
  cg.connect(masterGain);
  crack.start(t0 + 0.02);
  crack.stop(t0 + 0.2);
}

function sfxMissed() {
  if (muted || !bus()) return;
  const t0 = audioCtx.currentTime;
  const o = audioCtx.createOscillator();
  const f = audioCtx.createBiquadFilter();
  const g = audioCtx.createGain();
  o.type = "triangle";
  o.frequency.setValueAtTime(210, t0);
  o.frequency.exponentialRampToValueAtTime(95, t0 + 0.9);
  f.type = "bandpass";
  f.frequency.setValueAtTime(400, t0);
  f.frequency.exponentialRampToValueAtTime(160, t0 + 0.85);
  f.Q.value = 1.4;
  envGain(g, 0.055, 0.05, 0.15, 0.7, t0);
  o.connect(f);
  f.connect(g);
  g.connect(masterGain);
  o.start(t0);
  o.stop(t0 + 1.0);
}

function sfxFuelClock() {
  if (muted || !bus()) return;
  const t0 = audioCtx.currentTime;
  const o = audioCtx.createOscillator();
  const f = audioCtx.createBiquadFilter();
  const g = audioCtx.createGain();
  o.type = "sine";
  o.frequency.setValueAtTime(140, t0);
  o.frequency.exponentialRampToValueAtTime(55, t0 + 0.7);
  f.type = "lowpass";
  f.frequency.setValueAtTime(500, t0);
  f.frequency.exponentialRampToValueAtTime(90, t0 + 0.65);
  envGain(g, 0.06, 0.03, 0.1, 0.55, t0);
  o.connect(f);
  f.connect(g);
  g.connect(masterGain);
  o.start(t0);
  o.stop(t0 + 0.8);
}

function sfxOutcome(outcome) {
  stopMainEngine(0.05);
  if (outcome === "landed") sfxTouchdown();
  else if (outcome === "crashed") sfxImpact();
  else if (outcome === "missed") sfxMissed();
  else if (outcome === "timeout") sfxFuelClock();
}

function sfxThrust(actionName) {
  if (muted || !state.running) {
    stopMainEngine();
    return;
  }
  if (actionName === "main") {
    startMainEngine();
    if (mainEngine?.filter && audioCtx) {
      const t0 = audioCtx.currentTime;
      // Slight plume shimmer with altitude feel via data if present
      const alt = state.data?.y ?? 0.5;
      const hz = 220 + Math.min(180, alt * 90);
      mainEngine.filter.frequency.setTargetAtTime(hz, t0, 0.08);
    }
    return;
  }
  stopMainEngine(0.06);
  if (actionName === "left") sfxRcs("left");
  else if (actionName === "right") sfxRcs("right");
}

/** Quiet relay click when unmuting — not a toy blip. */
function sfxMuteClick() {
  if (!bus()) return;
  const t0 = audioCtx.currentTime;
  const buf = makeNoiseBuffer(0.5);
  if (!buf) return;
  const src = audioCtx.createBufferSource();
  src.buffer = buf;
  const f = audioCtx.createBiquadFilter();
  f.type = "bandpass";
  f.frequency.value = 1800;
  f.Q.value = 6;
  const g = audioCtx.createGain();
  envGain(g, 0.035, 0.002, 0.01, 0.04, t0);
  src.connect(f);
  f.connect(g);
  g.connect(masterGain);
  src.start(t0);
  src.stop(t0 + 0.08);
}

const ctx = els.canvas.getContext("2d");
/** Multi-hue starfield — cool/warm dots + a few bright flares (not flat white). */
const stars = Array.from({ length: 220 }, () => {
  const kind = Math.random();
  return {
    x: Math.random(),
    y: Math.random() * 0.78,
    r: kind > 0.97 ? Math.random() * 1.8 + 1.1 : Math.random() * 1.1 + 0.15,
    a: Math.random() * 0.65 + 0.2,
    hue: kind > 0.7 ? 28 + Math.random() * 25 : 190 + Math.random() * 40,
    bright: kind > 0.97,
  };
});
/** Soft nebula blobs (screen-space fractions). */
const nebulae = [
  { x: 0.18, y: 0.22, r: 0.42, c0: "rgba(70,40,120,0.22)", c1: "rgba(20,10,40,0)" },
  { x: 0.78, y: 0.18, r: 0.36, c0: "rgba(30,70,130,0.18)", c1: "rgba(10,20,40,0)" },
  { x: 0.55, y: 0.38, r: 0.28, c0: "rgba(90,35,55,0.12)", c1: "rgba(20,8,12,0)" },
];

const dust = [];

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
  /** Held on-screen thruster (pointer down) — click alone was only 1 physics frame. */
  heldThrust: null,
  keys: new Set(),
  timer: null,
  raf: null,
  t: 0,
  lastPaint: 0,
  placeMode: false,
  drop: null,
  hover: null,
  streak: 0,
  /** Last armed drop — for Duel agent replay. */
  lastDrop: null,
  duelArmed: false,
  pendingSeed: null,
};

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
  // Pages-first: always play in-tab (ONNX + Planck). API is optional status only.
  playBackend = "browser";
  els.banner.hidden = true;
  els.apiDot.textContent = "browser";
  els.apiPill.textContent = "ONNX";
  try {
    const res = await fetch(`${API}/v1/lunar/status`);
    if (res.ok) {
      const j = await res.json();
      if (j.available) {
        els.apiDot.textContent = "browser (+api)";
      }
    }
  } catch {
    /* static Pages — fine */
  }
  return true;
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

function fromCanvas(px, py, w, h) {
  const xMin = -1.05;
  const xMax = 1.05;
  const yMin = -0.28;
  const yMax = 1.55;
  const x = xMin + (px / w) * (xMax - xMin);
  const y = yMax - (py / h) * (yMax - yMin);
  return { x, y };
}

/** Pixels from lander center down to the foot *contact tip* (bottom of pads). */
function footTipPx(w, h) {
  const a = toCanvas(0, 0, w, h);
  const b = toCanvas(0, -FOOT_OBS, w, h);
  return Math.max(12, b.py - a.py);
}

/**
 * Visual center so feet never sink through the deck.
 * Physics can compress slightly below y=0 — we pin the draw pose to the pad.
 */
function drawPose(d) {
  const padY = d.pad_y ?? -FOOT_OBS;
  const contacting = d.leg_left || d.leg_right;
  const nearDeck = d.y < 0.08;
  let y = d.y;
  if (contacting || (nearDeck && Math.abs(d.vy) < 0.25 && Math.abs(d.vx) < 0.35)) {
    // Upright rest: center at 0, feet tip at padY (−FOOT_OBS).
    // With tilt, keep the lower foot on/above the deck.
    const tipDrop = FOOT_OBS * Math.cos(d.angle);
    const minY = padY + tipDrop;
    if (y < minY) y = minY;
  }
  return { x: d.x, y, angle: d.angle };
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
    pad_y: d.pad_y ?? -FOOT_OBS,
  };
  Object.assign(target, next);
  if (hard || !state.data) Object.assign(viz, next);
}

function easeToward(dtMs) {
  const alpha = 1 - Math.exp(-dtMs / 72);
  viz.x += (target.x - viz.x) * alpha;
  viz.y += (target.y - viz.y) * alpha;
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

function roundRect(x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

/**
 * Local origin = lander center. Foot *tips* at +footTip (canvas +y = down).
 * Pads sit ON the tip — no half-ellipse buried under the deck.
 * Look: SpaceX Starship cues — stainless barrel, black heat tiles, steel flaps.
 * (Not a licensed replica; proportioned for Lunar Lander contact geometry.)
 */
function drawShip(d, scale, footTip, ghost = false) {
  const act = ghost ? "noop" : d.action_name;
  const bodyBot = footTip * 0.18;
  const bodyTop = -22 * scale;
  const noseY = -36 * scale;
  const hipY = footTip * 0.22;
  const tipY = footTip;
  const padH = Math.max(2.0, 2.2 * scale);
  const bw = 7.2 * scale;
  const bellBot = bodyBot + 6.5 * scale;

  if (ghost) ctx.globalAlpha = 0.42;

  if (act === "main") {
    const flicker = 0.88 + Math.sin(state.t * 0.55) * 0.08 + Math.random() * 0.06;
    const len = 42 * scale * flicker;
    ctx.save();
    ctx.shadowColor = "rgba(120,180,255,0.75)";
    ctx.shadowBlur = 16 * scale;
    const outer = ctx.createLinearGradient(0, bellBot, 0, bellBot + len);
    outer.addColorStop(0, "rgba(200,230,255,0.5)");
    outer.addColorStop(0.2, "rgba(90,160,255,0.55)");
    outer.addColorStop(0.45, "rgba(255,140,60,0.45)");
    outer.addColorStop(1, "rgba(40,60,120,0)");
    ctx.fillStyle = outer;
    ctx.beginPath();
    ctx.moveTo(-6.5 * scale, bellBot);
    ctx.quadraticCurveTo(0, bellBot + len * 1.08, 6.5 * scale, bellBot);
    ctx.closePath();
    ctx.fill();
    ctx.shadowBlur = 0;
    const core = ctx.createLinearGradient(0, bellBot, 0, bellBot + len * 0.65);
    core.addColorStop(0, "rgba(255,255,255,0.98)");
    core.addColorStop(0.4, "rgba(180,220,255,0.85)");
    core.addColorStop(1, "rgba(80,140,255,0)");
    ctx.fillStyle = core;
    ctx.beginPath();
    ctx.moveTo(-2.2 * scale, bellBot);
    ctx.quadraticCurveTo(0, bellBot + len * 0.7, 2.2 * scale, bellBot);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }
  if (act === "left" || act === "right") {
    const side = act === "left" ? 1 : -1;
    const pulse = 0.9 + 0.1 * Math.sin(state.t * 0.75);
    const fx = side * (bw + 6 * scale);
    const fy = bodyTop + 10 * scale;
    ctx.save();
    ctx.shadowColor = "rgba(160,200,255,0.65)";
    ctx.shadowBlur = 8 * scale;
    const rcs = ctx.createRadialGradient(fx, fy, 0, fx, fy, 8 * scale * pulse);
    rcs.addColorStop(0, "rgba(255,255,255,0.95)");
    rcs.addColorStop(0.4, "rgba(140,190,255,0.55)");
    rcs.addColorStop(1, "rgba(60,100,180,0)");
    ctx.fillStyle = rcs;
    ctx.beginPath();
    ctx.ellipse(fx, fy, 8 * scale * pulse, 2.4 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  for (const side of [-1, 1]) {
    const fx = side * 13.2 * scale;
    ctx.strokeStyle = ghost ? "rgba(180,190,200,0.55)" : "#8a929c";
    ctx.lineWidth = 1.7 * scale;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(side * 4.2 * scale, hipY);
    ctx.lineTo(fx, tipY - padH);
    ctx.stroke();
    ctx.strokeStyle = ghost ? "rgba(140,150,160,0.45)" : "#5a626c";
    ctx.lineWidth = 1.05 * scale;
    ctx.beginPath();
    ctx.moveTo(side * 3.2 * scale, bodyBot - 2 * scale);
    ctx.lineTo(fx * 0.78, tipY - padH - 5 * scale);
    ctx.stroke();
    const lit = !ghost && d[side < 0 ? "leg_left" : "leg_right"];
    ctx.fillStyle = lit ? "#3E6AE1" : ghost ? "rgba(120,128,140,0.55)" : "#6a727c";
    ctx.beginPath();
    ctx.ellipse(fx, tipY - padH, 4.6 * scale, padH, 0, 0, Math.PI * 2);
    ctx.fill();
    if (lit) {
      ctx.strokeStyle = "rgba(120,160,255,0.7)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  for (const ox of [-4.2, 0, 4.2]) {
    const bell = ctx.createLinearGradient(ox * scale - 3, bodyBot, ox * scale + 3, bellBot);
    bell.addColorStop(0, "#3a4048");
    bell.addColorStop(0.5, "#1a1e24");
    bell.addColorStop(1, "#0a0c10");
    ctx.fillStyle = bell;
    ctx.beginPath();
    ctx.moveTo((ox - 2.2) * scale, bodyBot + 0.5 * scale);
    ctx.lineTo((ox - 3.4) * scale, bellBot);
    ctx.quadraticCurveTo(ox * scale, bellBot + 1.8 * scale, (ox + 3.4) * scale, bellBot);
    ctx.lineTo((ox + 2.2) * scale, bodyBot + 0.5 * scale);
    ctx.closePath();
    ctx.fill();
  }

  const drawFlap = (side, y0, y1, out) => {
    ctx.beginPath();
    ctx.moveTo(side * bw * 0.92, y0);
    ctx.lineTo(side * (bw + out), y0 + 2 * scale);
    ctx.lineTo(side * (bw + out * 0.85), y1);
    ctx.lineTo(side * bw * 0.95, y1 - 1 * scale);
    ctx.closePath();
    const fg = ctx.createLinearGradient(side * bw, y0, side * (bw + out), y1);
    fg.addColorStop(0, "#c8ced6");
    fg.addColorStop(0.5, "#9aa3ae");
    fg.addColorStop(1, "#5a626c");
    ctx.fillStyle = ghost ? "rgba(150,160,170,0.4)" : fg;
    ctx.fill();
    ctx.strokeStyle = "rgba(30,35,40,0.35)";
    ctx.lineWidth = 0.8;
    ctx.stroke();
  };
  drawFlap(-1, bodyBot - 4 * scale, bodyBot + 2 * scale, 7.5 * scale);
  drawFlap(1, bodyBot - 4 * scale, bodyBot + 2 * scale, 7.5 * scale);

  const steel = ctx.createLinearGradient(-bw, 0, bw, 0);
  steel.addColorStop(0, "#6a727c");
  steel.addColorStop(0.22, "#d0d5dc");
  steel.addColorStop(0.45, "#f2f4f7");
  steel.addColorStop(0.62, "#b8c0c8");
  steel.addColorStop(1, "#5a626c");
  ctx.fillStyle = steel;
  roundRect(-bw, bodyTop, bw * 2, bodyBot - bodyTop, 1.2 * scale);
  ctx.fill();
  ctx.strokeStyle = "rgba(20,24,28,0.45)";
  ctx.lineWidth = 1;
  roundRect(-bw, bodyTop, bw * 2, bodyBot - bodyTop, 1.2 * scale);
  ctx.stroke();

  ctx.strokeStyle = "rgba(40,48,56,0.28)";
  ctx.lineWidth = 0.85;
  const rings = 5;
  for (let i = 1; i < rings; i++) {
    const yy = bodyTop + ((bodyBot - bodyTop) * i) / rings;
    ctx.beginPath();
    ctx.moveTo(-bw + 0.5, yy);
    ctx.lineTo(bw - 0.5, yy);
    ctx.stroke();
  }

  if (!ghost) {
    ctx.save();
    ctx.beginPath();
    roundRect(-bw, bodyTop, bw * 0.95, bodyBot - bodyTop, 1.2 * scale);
    ctx.clip();
    const tile = ctx.createLinearGradient(-bw, bodyTop, 0, bodyBot);
    tile.addColorStop(0, "#1a1a1c");
    tile.addColorStop(0.5, "#2a2a2e");
    tile.addColorStop(1, "#121214");
    ctx.fillStyle = tile;
    ctx.fillRect(-bw, bodyTop, bw * 0.95, bodyBot - bodyTop);
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.lineWidth = 0.6;
    for (let row = 0; row < 10; row++) {
      for (let col = 0; col < 4; col++) {
        const tx = -bw + 1.5 * scale + col * 3.2 * scale + (row % 2) * 1.5 * scale;
        const ty = bodyTop + 2 * scale + row * 3.6 * scale;
        ctx.strokeRect(tx, ty, 2.8 * scale, 3.0 * scale);
      }
    }
    ctx.restore();
  }

  drawFlap(-1, bodyTop + 2 * scale, bodyTop + 12 * scale, 5.5 * scale);
  drawFlap(1, bodyTop + 2 * scale, bodyTop + 12 * scale, 5.5 * scale);

  const nose = ctx.createLinearGradient(-bw, noseY, bw, bodyTop);
  nose.addColorStop(0, "#8a929c");
  nose.addColorStop(0.4, "#e8ecf0");
  nose.addColorStop(1, "#6a727c");
  ctx.fillStyle = nose;
  ctx.beginPath();
  ctx.moveTo(0, noseY);
  ctx.quadraticCurveTo(bw * 1.05, bodyTop + 1 * scale, bw, bodyTop + 3 * scale);
  ctx.lineTo(-bw, bodyTop + 3 * scale);
  ctx.quadraticCurveTo(-bw * 1.05, bodyTop + 1 * scale, 0, noseY);
  ctx.fill();
  if (!ghost) {
    ctx.fillStyle = "rgba(18,18,20,0.92)";
    ctx.beginPath();
    ctx.moveTo(-1.5 * scale, noseY + 2 * scale);
    ctx.lineTo(-bw * 0.85, bodyTop + 3 * scale);
    ctx.lineTo(-bw * 0.15, bodyTop + 3 * scale);
    ctx.closePath();
    ctx.fill();
  }

  if (ghost) ctx.globalAlpha = 1;
}

/** FAA L-810(F)-class: ~30 flashes/min, brief flash, both sides sync. */
function padBeaconLit(nowMs) {
  const period = 2000;
  const onMs = 220;
  return nowMs % period < onMs;
}

function paintFrame(now) {
  const dt = state.lastPaint ? Math.min(48, now - state.lastPaint) : 16;
  state.lastPaint = now;
  state.t += dt * 0.06;
  easeToward(dt);

  const d = viz;
  const w = els.canvas.width;
  const h = els.canvas.height;

  // Deep space → dusty limb (horizon airglow / surface light)
  const sky = ctx.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, "#010208");
  sky.addColorStop(0.35, "#070b18");
  sky.addColorStop(0.62, "#12101a");
  sky.addColorStop(0.82, "#2a2014");
  sky.addColorStop(1, "#3a2a18");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);

  for (const n of nebulae) {
    const nx = n.x * w;
    const ny = n.y * h;
    const nr = n.r * Math.max(w, h);
    const ng = ctx.createRadialGradient(nx, ny, 0, nx, ny, nr);
    ng.addColorStop(0, n.c0);
    ng.addColorStop(1, n.c1);
    ctx.fillStyle = ng;
    ctx.fillRect(0, 0, w, h * 0.75);
  }

  // Distant gas giant (limb light)
  const pxPlanet = w * 0.82;
  const pyPlanet = h * 0.2;
  const pr = Math.min(w, h) * 0.11;
  const planet = ctx.createRadialGradient(
    pxPlanet - pr * 0.35,
    pyPlanet - pr * 0.25,
    pr * 0.1,
    pxPlanet,
    pyPlanet,
    pr,
  );
  planet.addColorStop(0, "rgba(180,200,230,0.55)");
  planet.addColorStop(0.45, "rgba(70,100,150,0.35)");
  planet.addColorStop(0.78, "rgba(25,35,60,0.25)");
  planet.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = planet;
  ctx.beginPath();
  ctx.arc(pxPlanet, pyPlanet, pr, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "rgba(160,180,220,0.12)";
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.ellipse(pxPlanet, pyPlanet, pr * 1.55, pr * 0.22, -0.35, 0, Math.PI * 2);
  ctx.stroke();

  // Soft earthshine / limb glow near horizon
  const earth = ctx.createRadialGradient(w * 0.5, h * 0.92, 8, w * 0.5, h * 1.02, w * 0.6);
  earth.addColorStop(0, "rgba(90,150,220,0.14)");
  earth.addColorStop(0.5, "rgba(40,90,160,0.06)");
  earth.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = earth;
  ctx.fillRect(0, h * 0.5, w, h * 0.5);

  for (const s of stars) {
    const tw = 0.72 + 0.28 * Math.sin(state.t * 0.035 + s.x * 12 + s.y * 7);
    ctx.globalAlpha = s.a * tw;
    if (s.bright) {
      ctx.save();
      ctx.shadowColor = `hsla(${s.hue},70%,75%,0.9)`;
      ctx.shadowBlur = 8;
      ctx.fillStyle = `hsla(${s.hue},55%,92%,1)`;
      ctx.beginPath();
      ctx.arc(s.x * w, s.y * h, s.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    } else {
      ctx.fillStyle = `hsla(${s.hue},40%,88%,1)`;
      ctx.beginPath();
      ctx.arc(s.x * w, s.y * h, s.r, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1;

  const padY = d.pad_y ?? -FOOT_OBS;
  const padX1 = d.pad_x1 ?? -0.1;
  const padX2 = d.pad_x2 ?? 0.1;
  const ground = toCanvas(0, padY, w, h).py;

  // Regolith — rocky silhouette; flat under precision zone for contact plane.
  ctx.beginPath();
  ctx.moveTo(0, h);
  ctx.lineTo(0, ground + 48);
  for (let i = 0; i <= 72; i++) {
    const ox = -1.05 + (2.1 * i) / 72;
    const { px } = toCanvas(ox, padY, w, h);
    const onPad = ox >= padX1 - 0.05 && ox <= padX2 + 0.05;
    const bump = onPad
      ? 0
      : Math.sin(i * 1.12) * 16 + Math.cos(i * 0.52) * 9 + Math.sin(i * 2.4) * 4;
    ctx.lineTo(px, ground + bump);
  }
  ctx.lineTo(w, h);
  ctx.closePath();
  const dirt = ctx.createLinearGradient(0, ground - 20, 0, h);
  dirt.addColorStop(0, "#6a5a48");
  dirt.addColorStop(0.2, "#4a3e32");
  dirt.addColorStop(0.5, "#2a241c");
  dirt.addColorStop(1, "#0c0a08");
  ctx.fillStyle = dirt;
  ctx.fill();

  // Rim light on ridge + crater scars (cosmetic only)
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(0, ground + 48);
  for (let i = 0; i <= 72; i++) {
    const ox = -1.05 + (2.1 * i) / 72;
    const { px } = toCanvas(ox, padY, w, h);
    const onPad = ox >= padX1 - 0.05 && ox <= padX2 + 0.05;
    const bump = onPad
      ? 0
      : Math.sin(i * 1.12) * 16 + Math.cos(i * 0.52) * 9 + Math.sin(i * 2.4) * 4;
    ctx.lineTo(px, ground + bump);
  }
  ctx.strokeStyle = "rgba(200,180,140,0.22)";
  ctx.lineWidth = 1.4;
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = "rgba(20,16,12,0.35)";
  for (const cr of [
    { ox: -0.72, ry: 18, rx: 28 },
    { ox: 0.58, ry: 14, rx: 22 },
    { ox: -0.35, ry: 10, rx: 16 },
  ]) {
    const c = toCanvas(cr.ox, padY, w, h);
    const onPad = cr.ox >= padX1 - 0.05 && cr.ox <= padX2 + 0.05;
    if (onPad) continue;
    ctx.beginPath();
    ctx.ellipse(c.px, ground + 22, cr.rx, cr.ry * 0.35, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Surface speckles
  ctx.fillStyle = "rgba(180,160,120,0.12)";
  for (let i = 0; i < 40; i++) {
    const ox = -1 + (2 * ((i * 47) % 97)) / 97;
    if (ox >= padX1 - 0.08 && ox <= padX2 + 0.08) continue;
    const c = toCanvas(ox, padY, w, h);
    ctx.fillRect(c.px, ground + 8 + ((i * 13) % 40), 1.5, 1.5);
  }

  const fullL = toCanvas(-0.2, padY, w, h).px;
  const fullR = toCanvas(0.2, padY, w, h).px;
  const zoneL = toCanvas(padX1, padY, w, h).px;
  const zoneR = toCanvas(padX2, padY, w, h).px;
  const mid = (zoneL + zoneR) / 2;
  const padW = Math.max(10, zoneR - zoneL);
  const slab = 14;

  // Wide soft pad outline (Gym default ±0.20)
  ctx.strokeStyle = "rgba(180,190,210,0.2)";
  ctx.setLineDash([4, 5]);
  ctx.lineWidth = 1;
  ctx.strokeRect(fullL, ground, fullR - fullL, 2);
  ctx.setLineDash([]);

  // Raised pad — weathered metal / concrete
  const slabSide = ctx.createLinearGradient(0, ground, 0, ground + slab + 4);
  slabSide.addColorStop(0, "#2a3038");
  slabSide.addColorStop(1, "#0e1218");
  ctx.fillStyle = slabSide;
  roundRect(zoneL - 8, ground, padW + 16, slab + 4, 3);
  ctx.fill();

  const topFace = ctx.createLinearGradient(0, ground - 1, 0, ground + 5);
  topFace.addColorStop(0, "#8a94a4");
  topFace.addColorStop(0.4, "#5a6575");
  topFace.addColorStop(1, "#3a4452");
  ctx.fillStyle = topFace;
  roundRect(zoneL - 6, ground, padW + 12, 5, 2);
  ctx.fill();

  // Hazard chevrons on deck
  ctx.fillStyle = "rgba(220,180,40,0.35)";
  for (let i = 0; i < 3; i++) {
    const tx = zoneL + 6 + i * (padW / 3);
    ctx.fillRect(tx, ground + 1, padW / 8, 3);
  }

  // Precision LED ring on the TOP face only
  ctx.strokeStyle = "rgba(62,106,225,0.95)";
  ctx.lineWidth = 2;
  ctx.strokeRect(zoneL, ground + 0.5, padW, 4);

  // Center mark on deck
  ctx.strokeStyle = "rgba(255,255,255,0.55)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(mid, ground - 10);
  ctx.lineTo(mid, ground + 10);
  ctx.moveTo(mid - 11, ground + 2.5);
  ctx.lineTo(mid + 11, ground + 2.5);
  ctx.stroke();

  // Approach beacons — FAA L-810(F)-class ~30 FPM, sync flash (not steady red)
  const beaconOn = padBeaconLit(now);
  for (const fx of [zoneL - 2, zoneR + 2]) {
    const pole = ctx.createLinearGradient(fx, ground - 22, fx, ground);
    pole.addColorStop(0, "#9aa3ae");
    pole.addColorStop(1, "#3a4048");
    ctx.fillStyle = pole;
    ctx.fillRect(fx - 1.2, ground - 22, 2.4, 22);
    // Dark fixture always visible
    ctx.fillStyle = "#2a1010";
    ctx.beginPath();
    ctx.arc(fx, ground - 24, 3.8, 0, Math.PI * 2);
    ctx.fill();
    if (beaconOn) {
      ctx.fillStyle = "#ff2a2a";
      ctx.shadowColor = "rgba(255,40,40,0.95)";
      ctx.shadowBlur = 18;
      ctx.beginPath();
      ctx.arc(fx, ground - 24, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.fillStyle = "rgba(255,220,220,0.85)";
      ctx.beginPath();
      ctx.arc(fx, ground - 24, 1.2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = "rgba(80,20,20,0.85)";
      ctx.beginPath();
      ctx.arc(fx, ground - 24, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const scale = 1.85;
  const tip = footTipPx(w, h);

  // Ghost drop target
  if (state.placeMode && (state.hover || state.drop)) {
    const g = state.drop || state.hover;
    if (g) {
      const gp = toCanvas(g.x, g.y, w, h);
      ctx.save();
      ctx.translate(gp.px, gp.py);
      ctx.rotate(g.angle || 0);
      drawShip({ leg_left: false, leg_right: false }, scale, tip, true);
      ctx.restore();
      ctx.strokeStyle = "rgba(80,220,180,0.55)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(gp.px, gp.py);
      const padPt = toCanvas(g.x, padY, w, h);
      ctx.lineTo(padPt.px, padPt.py);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  if (state.data) {
    const pose = drawPose(d);
    if (d.action_name === "main" && pose.y < 0.45) {
      for (let i = 0; i < 2; i++) {
        dust.push({
          x: pose.x + (Math.random() - 0.5) * 0.07,
          y: padY + 0.008,
          vx: (Math.random() - 0.5) * 0.018,
          life: 16 + Math.random() * 10,
        });
      }
    }
    for (let i = dust.length - 1; i >= 0; i--) {
      const p = dust[i];
      p.x += p.vx;
      p.life -= dt / 16;
      const c = toCanvas(p.x, p.y, w, h);
      ctx.globalAlpha = Math.max(0, p.life / 26);
      ctx.fillStyle = "#c4b49a";
      ctx.beginPath();
      ctx.arc(c.px, c.py, 2.2, 0, Math.PI * 2);
      ctx.fill();
      if (p.life <= 0) dust.splice(i, 1);
    }
    ctx.globalAlpha = 1;

    const { px, py } = toCanvas(pose.x, pose.y, w, h);
    const lift = Math.max(0, Math.min(1, (pose.y + FOOT_OBS) / 0.4));
    ctx.fillStyle = `rgba(0,0,0,${0.3 * (1 - lift * 0.55)})`;
    ctx.beginPath();
    ctx.ellipse(px, ground + 1.5, 15 * scale * (0.65 + 0.35 * (1 - lift)), 2.8 * scale, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(pose.angle);
    drawShip(d, scale, tip, false);
    ctx.restore();
  }

  state.raf = requestAnimationFrame(paintFrame);
}

function updateFuel(d) {
  const maxS = d.max_episode_steps || 1000;
  const left = Math.max(0, maxS - d.steps);
  const pct = Math.max(0, Math.min(100, (left / maxS) * 100));
  if (els.fuelBar) els.fuelBar.style.width = `${pct}%`;
  if (els.fuelLab) els.fuelLab.textContent = `FUEL ${left}`;
  els.fuelBar?.classList.toggle("sf-fuel-low", pct < 18);
}

function updateHud(d, { snap = false } = {}) {
  const wasDone = state.data?.done;
  state.data = d;
  snapVizFromData(d, snap);
  els.return.textContent = d.episode_return.toFixed(1);
  els.steps.textContent = String(d.steps);
  setOutcomeChip(d.outcome);
  setProbs(d.action_probs);
  els.hudReturn.textContent = d.episode_return.toFixed(1);
  const agl = Math.max(0, d.y);
  els.hudAlt.textContent = agl.toFixed(3);
  els.hudVx.textContent = d.vx.toFixed(3);
  els.hudVy.textContent = d.vy.toFixed(3);
  els.hudAtt.textContent = `${((d.angle * 180) / Math.PI).toFixed(1)}°`;
  if (els.hudStreak) els.hudStreak.textContent = String(state.streak);
  els.diffPill.textContent = d.difficulty === "hard" ? "STORM" : "CALM";
  els.modelPill.textContent = d.hard_model_ready ? "ROBUST" : "CALM PPO";
  els.modelPill.classList.toggle("sf-chip-dim", !d.hard_model_ready);
  updateFuel(d);

  const wind = Number(d.wind_power || 0);
  if (els.windPill) {
    const showWind = d.difficulty === "hard" && wind > 0.05;
    els.windPill.hidden = !showWind;
    if (showWind) els.windPill.textContent = `WIND ${wind.toFixed(0)}`;
  }

  if (state.placeMode && state.drop) {
    els.caption.textContent = `Drop set · Engage`;
  } else if (d.outcome === "settling") {
    els.caption.textContent = `Settling ${d.settle_streak ?? 0}/18`;
  } else {
    els.caption.textContent = d.difficulty === "hard" ? "Storm" : "Calm";
  }
  els.livePill.textContent = state.running ? "LIVE" : d.done ? "DONE" : "READY";

  if (!d.done && state.running) sfxThrust(d.action_name);

  if (d.done) {
    stopLoop();
    if (!wasDone) {
      if (d.outcome === "landed") state.streak += 1;
      else state.streak = 0;
      if (els.hudStreak) els.hudStreak.textContent = String(state.streak);
      sfxOutcome(d.outcome);
    }
    els.overlay.classList.remove("hidden");
    els.overlay.dataset.outcome = d.outcome;
    const titles = {
      landed: "TOUCHDOWN",
      missed: "OFF PAD",
      crashed: "IMPACT",
      timeout: "FUEL CLOCK",
      flying: "COMPLETE",
      settling: "SETTLING",
    };
    els.overlayMsg.textContent = titles[d.outcome] || "COMPLETE";
    const profile = d.difficulty === "hard" ? "Storm" : "Calm";
    els.overlaySub.textContent = `Return ${d.episode_return.toFixed(1)} · ${d.steps} steps · ${profile} · streak ${state.streak}`;
    const canReplay = Boolean(state.lastDrop) && state.mode === "human";
    if (els.btnAgentReplay) els.btnAgentReplay.hidden = !canReplay;
  } else {
    els.overlay.classList.add("hidden");
    delete els.overlay.dataset.outcome;
    if (els.btnAgentReplay) els.btnAgentReplay.hidden = true;
  }
}

async function resetEpisode(opts = {}) {
  stopLoop();
  dust.length = 0;
  const body = { difficulty: state.difficulty };
  if (opts.seed != null) body.seed = opts.seed;
  else if (state.pendingSeed != null) body.seed = state.pendingSeed;
  const drop = opts.drop || (opts.useDrop ? state.drop : null);
  if (drop) {
    body.start_x = drop.x;
    body.start_y = drop.y;
    body.start_angle = drop.angle || 0;
    state.lastDrop = { ...drop };
  } else if (state.mode === "human") {
    body.calm_spawn = true;
  }
  const d =
    playBackend === "api"
      ? await api("/v1/lunar/reset", body)
      : await browserPlay.reset(body);
  state.sessionId = d.session_id;
  state.pendingSeed = null;
  updateHud(d, { snap: true });
  return d;
}

function tickDelayMs() {
  const d = state.data;
  if (!d) return 45;
  // Soft slow-mo on final approach / settle.
  if (d.outcome === "settling" || d.y < 0.22) return 90;
  if (d.y < 0.4) return 65;
  return 45;
}

async function stepOnce() {
  if (!state.sessionId || state.busy || state.data?.done) return;
  state.busy = true;
  try {
    const body =
      state.mode === "human"
        ? { session_id: state.sessionId, mode: "human", action: resolveHumanAction() }
        : { session_id: state.sessionId, mode: "agent", deterministic: true };
    const d =
      playBackend === "api"
        ? await api("/v1/lunar/step", body)
        : await browserPlay.step(body);
    updateHud(d);
  } finally {
    state.busy = false;
  }
}

function resolveHumanAction() {
  // Keyboard (hold) — Space = main (classic lander mapping; was missing before).
  if (
    state.keys.has("KeyW") ||
    state.keys.has("ArrowUp") ||
    state.keys.has("Space")
  ) {
    return 2;
  }
  if (state.keys.has("KeyA") || state.keys.has("ArrowLeft")) return 1;
  if (state.keys.has("KeyD") || state.keys.has("ArrowRight")) return 3;
  if (state.keys.has("KeyS") || state.keys.has("ArrowDown")) return 0;
  // On-screen pad: hold wins; one-shot click still works for a single step.
  if (state.heldThrust != null) return state.heldThrust;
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
  ensureAudio();
  sfxEngage();
  els.btnPlay.disabled = true;
  els.btnPause.disabled = false;
  const tick = async () => {
    if (!state.running) return;
    await stepOnce();
    if (state.running && !state.data?.done) state.timer = setTimeout(tick, tickDelayMs());
    else stopLoop();
  };
  tick();
}

function stopLoop() {
  state.running = false;
  if (state.timer) clearTimeout(state.timer);
  state.timer = null;
  stopMainEngine(0.1);
  els.btnPlay.disabled = false;
  els.btnPause.disabled = true;
  if (state.data) els.livePill.textContent = state.data.done ? "DONE" : "READY";
}

function setMode(mode, { reset = true } = {}) {
  state.mode = mode;
  els.btnAgent.classList.toggle("active-mode", mode === "agent");
  els.btnHuman.classList.toggle("active-mode", mode === "human");
  els.thrust?.classList.toggle("human-on", mode === "human");
  document.body.classList.toggle("sf-manual", mode === "human");
  state.heldThrust = null;
  if (els.keysHint) els.keysHint.hidden = mode !== "human";
  if (mode === "human") {
    els.caption.textContent = "Manual";
    if (reset) resetEpisode().catch(showErr);
  }
}

function setDifficulty(diff) {
  state.difficulty = diff;
  els.btnStd.classList.toggle("active-mode", diff === "standard");
  els.btnHard.classList.toggle("active-mode", diff === "hard");
  state.drop = null;
  resetEpisode().catch(showErr);
}

function setPlaceMode(on) {
  state.placeMode = on;
  els.btnPlace?.classList.toggle("active-mode", on);
  els.btnNormal?.classList.toggle("active-mode", !on);
  els.canvas.style.cursor = on ? "crosshair" : "default";
  if (!on) {
    state.hover = null;
    state.drop = null;
  }
  if (state.data) updateHud(state.data);
}

function canvasObsFromEvent(ev) {
  const rect = els.canvas.getBoundingClientRect();
  const px = ((ev.clientX - rect.left) / rect.width) * els.canvas.width;
  const py = ((ev.clientY - rect.top) / rect.height) * els.canvas.height;
  const { x, y } = fromCanvas(px, py, els.canvas.width, els.canvas.height);
  return {
    x: Math.max(-0.85, Math.min(0.85, x)),
    y: Math.max(0.25, Math.min(1.4, y)),
    angle: 0,
  };
}

els.canvas.addEventListener("mousemove", (ev) => {
  if (!state.placeMode || state.running) return;
  state.hover = canvasObsFromEvent(ev);
});
els.canvas.addEventListener("mouseleave", () => {
  if (state.placeMode) state.hover = null;
});
els.canvas.addEventListener("click", (ev) => {
  if (!state.placeMode || state.running) return;
  state.drop = canvasObsFromEvent(ev);
  els.caption.textContent = "Drop set · Engage";
});

async function runShowcase() {
  setPlaceMode(false);
  setMode("agent", { reset: false });
  state.difficulty = "hard";
  els.btnHard.classList.add("active-mode");
  els.btnStd.classList.remove("active-mode");
  state.drop = { ...SHOWCASE_DROP };
  state.lastDrop = { ...SHOWCASE_DROP };
  await resetEpisode({ seed: SHOWCASE_SEED, drop: SHOWCASE_DROP });
  els.caption.textContent = "Showcase";
  startLoop();
}

async function armDuel() {
  setPlaceMode(false);
  state.difficulty = "hard";
  els.btnHard.classList.add("active-mode");
  els.btnStd.classList.remove("active-mode");
  setMode("human", { reset: false });
  state.drop = { ...SHOWCASE_DROP };
  state.lastDrop = { ...SHOWCASE_DROP };
  state.duelArmed = true;
  await resetEpisode({ seed: SHOWCASE_SEED, drop: SHOWCASE_DROP });
  els.caption.textContent = "Duel · then Agent · R";
}

async function agentReplayDrop() {
  if (!state.lastDrop) return;
  setMode("agent", { reset: false });
  state.difficulty = "hard";
  els.btnHard.classList.add("active-mode");
  els.btnStd.classList.remove("active-mode");
  await resetEpisode({ seed: SHOWCASE_SEED, drop: state.lastDrop });
  els.caption.textContent = "Agent replay";
  startLoop();
}

els.btnPlay.addEventListener("click", async () => {
  const useDrop = state.placeMode && state.drop;
  if (!state.sessionId || state.data?.done || useDrop || state.duelArmed) {
    await resetEpisode({
      useDrop: Boolean(useDrop || state.duelArmed),
      drop: state.duelArmed ? state.lastDrop : undefined,
    });
    state.duelArmed = false;
  }
  startLoop();
});
els.btnPause.addEventListener("click", stopLoop);
els.btnReset.addEventListener("click", () => {
  state.drop = null;
  state.duelArmed = false;
  resetEpisode().catch(showErr);
});
async function launchAgain() {
  await resetEpisode({
    useDrop: Boolean(state.placeMode && state.drop),
    drop: state.placeMode && state.drop ? state.drop : state.lastDrop && state.mode === "agent" ? state.lastDrop : undefined,
  });
  startLoop();
}

els.btnAgain.addEventListener("click", () => {
  launchAgain().catch(showErr);
});
els.btnAgentReplay?.addEventListener("click", () => agentReplayDrop().catch(showErr));
els.btnAgent.addEventListener("click", () => setMode("agent"));
els.btnHuman.addEventListener("click", () => setMode("human"));
els.btnStd.addEventListener("click", () => setDifficulty("standard"));
els.btnHard.addEventListener("click", () => setDifficulty("hard"));
els.btnPlace?.addEventListener("click", () => setPlaceMode(true));
els.btnNormal?.addEventListener("click", () => setPlaceMode(false));
els.btnShowcase?.addEventListener("click", () => runShowcase().catch(showErr));
els.btnDuel?.addEventListener("click", () => armDuel().catch(showErr));
els.btnMute?.addEventListener("click", () => {
  muted = !muted;
  localStorage.setItem(MUTE_KEY, muted ? "1" : "0");
  syncMuteBtn();
  if (muted) stopMainEngine(0.05);
  else {
    ensureAudio();
    sfxMuteClick();
  }
});
syncMuteBtn();

document.querySelectorAll(".sf-thr").forEach((btn) => {
  const readAct = () => Number(btn.dataset.act);
  const press = (e) => {
    e.preventDefault();
    if (state.mode !== "human") return;
    state.heldThrust = readAct();
    state.humanAction = state.heldThrust;
    if (!state.running) stepOnce();
  };
  const release = () => {
    if (state.heldThrust === readAct()) state.heldThrust = null;
  };
  btn.addEventListener("pointerdown", press);
  btn.addEventListener("pointerup", release);
  btn.addEventListener("pointerleave", release);
  btn.addEventListener("pointercancel", release);
});

window.addEventListener("keydown", (e) => {
  if (state.data?.done && !state.running && !state.busy) {
    if (e.code === "Enter" || e.code === "NumpadEnter") {
      e.preventDefault();
      launchAgain().catch(showErr);
      return;
    }
    if ((e.code === "KeyR" || e.key === "r") && state.lastDrop && state.mode === "human") {
      e.preventDefault();
      agentReplayDrop().catch(showErr);
      return;
    }
  }
  state.keys.add(e.code);
  if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"].includes(e.code)) {
    e.preventDefault();
  }
});
window.addEventListener("keyup", (e) => state.keys.delete(e.code));
window.addEventListener("blur", () => {
  state.keys.clear();
  state.heldThrust = null;
});

function showErr(err) {
  els.banner.hidden = false;
  els.banner.innerHTML = `<strong>Error.</strong> ${String(err.message || err).slice(0, 240)}`;
}

(async function boot() {
  state.raf = requestAnimationFrame(paintFrame);
  setMode("agent", { reset: false });
  setPlaceMode(false);
  if (els.keysHint) els.keysHint.hidden = true;
  await checkApi();
  try {
    if (playBackend === "browser") {
      els.caption.textContent = "Loading ONNX…";
      await loadBrowserBrain();
      els.caption.textContent = "Pages · ONNX";
    }
    await resetEpisode();
  } catch (err) {
    showErr(err);
  }
})();
