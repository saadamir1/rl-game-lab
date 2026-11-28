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

const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const elScore = document.getElementById("score");
const elHigh = document.getElementById("high");
const elSteps = document.getElementById("steps");
const elStatus = document.getElementById("status");
const elOverlay = document.getElementById("overlay");
const elOverlayMsg = document.getElementById("overlay-msg");
const elSpeed = document.getElementById("speed");
const elProbs = document.getElementById("probs");
const elProbsTitle = document.getElementById("probs-title");
const btnAgent = document.getElementById("btn-agent");
const btnHuman = document.getElementById("btn-human");
const btnPause = document.getElementById("btn-pause");
const btnReset = document.getElementById("btn-reset");
const btnAgain = document.getElementById("btn-again");
const elTheme = document.getElementById("theme");
const btnMute = document.getElementById("btn-mute");
const btnShare = document.getElementById("btn-share");
const elSsGames = document.getElementById("ss-games");
const elSsBest = document.getElementById("ss-best");
const elSsAvg = document.getElementById("ss-avg");
const elSsWall = document.getElementById("ss-wall");
const elSsBody = document.getElementById("ss-body");
const elSsTimeout = document.getElementById("ss-timeout");
const elSsLast = document.getElementById("ss-last");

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
let sessionMode = "idle";

const sessionStats = loadSessionStats();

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
  if (!elSsGames) return;
  elSsGames.textContent = String(sessionStats.games);
  elSsBest.textContent = String(sessionStats.best);
  elSsAvg.textContent =
    sessionStats.games > 0
      ? (sessionStats.applesSum / sessionStats.games).toFixed(1)
      : "—";
  elSsWall.textContent = String(sessionStats.wall);
  elSsBody.textContent = String(sessionStats.body);
  elSsTimeout.textContent = String(sessionStats.timeout);
  if (elSsLast) elSsLast.textContent = sessionStats.last || "No games yet.";
}

function themeColor(name, fallback) {
  const v = getComputedStyle(document.documentElement)
    .getPropertyValue(name)
    .trim();
  return v || fallback;
}

function ensureAudio() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) audioCtx = new AC();
  }
  if (audioCtx?.state === "suspended") void audioCtx.resume();
}

function beep(freq, dur = 0.06, type = "sine", gain = 0.04) {
  if (muted) return;
  try {
    ensureAudio();
    if (!audioCtx) return;
    const t0 = audioCtx.currentTime;
    const o = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    o.type = type;
    o.frequency.value = freq;
    g.gain.value = gain;
    g.gain.exponentialRampToValueAtTime(0.001, t0 + dur);
    o.connect(g);
    g.connect(audioCtx.destination);
    o.start(t0);
    o.stop(t0 + dur + 0.02);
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
  btnMute.textContent = muted ? "Sound off" : "Sound on";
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
}

function cloneSnake(s) {
  return s.map(([y, x]) => [y, x]);
}

function hideOverlay() {
  elOverlay.classList.add("hidden");
}

function showOverlay(msg) {
  elOverlayMsg.textContent = msg;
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
  prefetchPromise = null;
  prefetchDone = undefined;
  prefetchGen += 1;
  tipFlight = null;
  dirQueue = [];
  paused = false;
  btnPause.textContent = "Pause";
  hideOverlay();
  canvas.classList.remove("shake");
  elScore.textContent = "0";
  elSteps.textContent = "0";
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

function flushProbsUi(probs, chosen, mutedFlag) {
  if (elProbs) elProbs.classList.toggle("muted", mutedFlag);
  for (let i = 0; i < 4; i++) {
    const name = ACT_NAMES[i];
    const pct = mutedFlag ? 0 : Math.round(probs[i] * 100);
    const bar = document.getElementById(`p-${name}`);
    const lab = document.getElementById(`pv-${name}`);
    const row = document.querySelector(`.prob-row[data-act="${name}"]`);
    if (bar) bar.style.width = mutedFlag ? "0%" : `${Math.max(2, pct)}%`;
    if (lab) lab.textContent = mutedFlag ? "—" : `${pct}%`;
    if (row) row.classList.toggle("active", !mutedFlag && i === chosen);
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
  elHigh.textContent = String(highScore);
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
  elStatus.textContent = reason;
  const isNewHs = bumpHighScore();
  recordSessionEnd(reason);
  shakeUntil = performance.now() + 380;
  canvas.classList.remove("shake");
  void canvas.offsetWidth;
  canvas.classList.add("shake");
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
  showOverlay(`${label} · ${state.score} apples`);
  if (reason === "won") beep(660, 0.1, "triangle", 0.05);
  else if (reason === "time up") beep(220, 0.12, "sine", 0.035);
  else beep(140, 0.14, "sawtooth", 0.03);
  if (isNewHs) {
    spawnConfetti();
    beep(523, 0.08, "sine", 0.045);
    setTimeout(() => beep(659, 0.1, "sine", 0.045), 90);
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
    beep(480 + Math.min(8, state.score) * 12, 0.05, "sine", 0.035);
    if (isNewHs) {
      spawnConfetti();
      beep(620, 0.08, "triangle", 0.04);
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

function drawApple(fx, fy, pulse) {
  const c = cell();
  const cx = fx * c + c / 2;
  const cy = fy * c + c / 2;
  const r = (c * 0.32) * (1 + 0.08 * Math.sin(pulse));
  ctx.beginPath();
  ctx.fillStyle = "#e45d5d";
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fill();
  // leaf
  ctx.beginPath();
  ctx.fillStyle = "#3dbe8c";
  ctx.ellipse(cx + r * 0.25, cy - r * 0.85, r * 0.35, r * 0.2, -0.5, 0, Math.PI * 2);
  ctx.fill();
  // stem
  ctx.strokeStyle = "#6b4a2e";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx, cy - r * 0.55);
  ctx.lineTo(cx + r * 0.15, cy - r * 1.05);
  ctx.stroke();
}

function drawSnake(t, now) {
  const n = state.snake.length;
  if (!n) return;
  const c = cell();
  const gridPts = snakeDrawPoints(t);
  // Deduplicate near-identical points (tail sits on first body cell at t=1)
  const pts = [];
  for (const p of gridPts) {
    const px = p.x * c + c / 2;
    const py = p.y * c + c / 2;
    const last = pts[pts.length - 1];
    if (last && Math.hypot(px - last.x, py - last.y) < 0.5) continue;
    pts.push({ x: px, y: py });
  }
  if (pts.length < 1) return;

  // Orthogonal path with quadratic fillets at turns (flows at high speed)
  const drawPath = () => {
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    if (pts.length === 2) {
      ctx.lineTo(pts[1].x, pts[1].y);
      return;
    }
    for (let i = 1; i < pts.length - 1; i++) {
      const a = pts[i - 1];
      const b = pts[i];
      const cpt = pts[i + 1];
      const d1 = Math.hypot(b.x - a.x, b.y - a.y);
      const d2 = Math.hypot(cpt.x - b.x, cpt.y - b.y);
      const fillet = Math.min(c * 0.42, d1 * 0.5, d2 * 0.5);
      const g1 = d1 > 1e-6 ? fillet / d1 : 0;
      const g2 = d2 > 1e-6 ? fillet / d2 : 0;
      const p1 = { x: b.x - (b.x - a.x) * g1, y: b.y - (b.y - a.y) * g1 };
      const p2 = { x: b.x + (cpt.x - b.x) * g2, y: b.y + (cpt.y - b.y) * g2 };
      ctx.lineTo(p1.x, p1.y);
      ctx.quadraticCurveTo(b.x, b.y, p2.x, p2.y);
    }
    ctx.lineTo(pts[pts.length - 1].x, pts[pts.length - 1].y);
  };
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#246b4c";
  ctx.lineWidth = c * 0.78;
  drawPath();
  ctx.stroke();
  ctx.strokeStyle = "#3dbe8c";
  ctx.lineWidth = c * 0.52;
  drawPath();
  ctx.stroke();

  // Head disc + eyes
  const head = pts[pts.length - 1];
  ctx.beginPath();
  ctx.fillStyle = "#4ad29a";
  ctx.arc(head.x, head.y, c * 0.4, 0, Math.PI * 2);
  ctx.fill();
  const [dy, dx] = DIRS[state.direction];
  const ex = head.x + dx * c * 0.12;
  const ey = head.y + dy * c * 0.12;
  const ox = -dy * c * 0.14;
  const oy = dx * c * 0.14;
  ctx.fillStyle = "#0f1419";
  ctx.beginPath();
  ctx.arc(ex + ox, ey + oy, c * 0.07, 0, Math.PI * 2);
  ctx.arc(ex - ox, ey - oy, c * 0.07, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#fff";
  ctx.beginPath();
  ctx.arc(ex + ox + dx * 1.5, ey + oy + dy * 1.5, c * 0.03, 0, Math.PI * 2);
  ctx.arc(ex - ox + dx * 1.5, ey - oy + dy * 1.5, c * 0.03, 0, Math.PI * 2);
  ctx.fill();

  if (eatBurst > 0 && eatAt) {
    const [eby, ebx] = eatAt;
    const cx = ebx * c + c / 2;
    const cy = eby * c + c / 2;
    ctx.strokeStyle = `rgba(228, 93, 93, ${eatBurst})`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, c * (0.3 + (1 - eatBurst) * 0.5), 0, Math.PI * 2);
    ctx.stroke();
    eatBurst = Math.max(0, eatBurst - 0.04);
  }
}

function draw(now) {
  const c = cell();
  ctx.fillStyle = themeColor("--board", "#121820");
  ctx.fillRect(0, 0, LOGICAL, LOGICAL);

  // subtle grid
  ctx.strokeStyle = "rgba(28, 38, 48, 0.9)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= GRID; i++) {
    ctx.beginPath();
    ctx.moveTo(i * c, 0);
    ctx.lineTo(i * c, LOGICAL);
    ctx.moveTo(0, i * c);
    ctx.lineTo(LOGICAL, i * c);
    ctx.stroke();
  }

  // Hold at end of slide while an agent step is awaiting ONNX
  const t = tickBusy ? 1 : Math.min(1, Math.max(0, phase));
  const pulse = now / 220;
  drawApple(state.food[1], state.food[0], pulse);
  drawSnake(t, now);
  drawConfetti();

  if (now < shakeUntil) {
    ctx.fillStyle = "rgba(228, 93, 93, 0.08)";
    ctx.fillRect(0, 0, LOGICAL, LOGICAL);
  }
}

function humanStep() {
  if (elProbsTitle) elProbsTitle.textContent = "Agent would play";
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
  if (elProbsTitle) elProbsTitle.textContent = "Agent action probs";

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
      elStatus.textContent = "error";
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
      showOverlay(`Get ready… ${left}`);
      btnAgain.classList.add("hidden");
      playing = false;
    } else {
      countdownEnds = 0;
      playing = true;
      hideOverlay();
      btnAgain.classList.remove("hidden");
      elStatus.textContent = mode;
      phase = 0;
      dirQueue = [];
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

function setMode(next, statusText) {
  mode = next;
  sessionMode = next;
  paused = false;
  playing = false;
  countdownEnds = performance.now() + 1500;
  ensureAudio();
  beep(320, 0.04, "sine", 0.025);
  btnPause.textContent = "Pause";
  resetGame();
  if (elProbsTitle) {
    elProbsTitle.textContent =
      next === "human" ? "Agent would play" : "Agent action probs";
  }
  setProbs([0, 0, 0, 0], -1, { muted: true });
  elStatus.textContent = "get ready";
  showOverlay("Get ready… 2");
  btnAgain.classList.add("hidden");
  startLoop();
  void refreshAgentTip();
}

btnAgent.addEventListener("click", () => setMode("agent", "agent"));
btnHuman.addEventListener("click", () => setMode("human", "human"));
btnPause.addEventListener("click", () => {
  if (mode === "idle" || !state.alive || countdownEnds) return;
  paused = !paused;
  btnPause.textContent = paused ? "Resume" : "Pause";
  elStatus.textContent = paused ? "paused" : mode;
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

// Swipe controls (mobile)
let touchX = 0;
let touchY = 0;
canvas.addEventListener(
  "touchstart",
  (e) => {
    const t = e.changedTouches[0];
    touchX = t.clientX;
    touchY = t.clientY;
  },
  { passive: true },
);
canvas.addEventListener(
  "touchend",
  (e) => {
    const t = e.changedTouches[0];
    const dx = t.clientX - touchX;
    const dy = t.clientY - touchY;
    if (Math.hypot(dx, dy) < 24) return;
    queueHumanAction(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 1 : 3) : dy > 0 ? 2 : 0);
  },
  { passive: true },
);

window.addEventListener("resize", setupHiDPI);

if (elTheme) {
  elTheme.addEventListener("change", () => applyTheme(elTheme.value));
}
if (btnMute) {
  btnMute.addEventListener("click", () => {
    muted = !muted;
    localStorage.setItem(MUTE_KEY, muted ? "1" : "0");
    syncMuteBtn();
    if (!muted) {
      ensureAudio();
      beep(400, 0.05, "sine", 0.03);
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
        btnShare.textContent = "Copied";
        setTimeout(() => {
          btnShare.textContent = "Share score";
        }, 1200);
      }
    } catch {
      /* user cancel / deny */
    }
  });
}

async function boot() {
  applyTheme(localStorage.getItem(THEME_KEY) || "slate");
  syncMuteBtn();
  renderSessionStats();
  setupHiDPI();
  elStatus.textContent = "loading model…";
  startLoop();
  resetGame();
  draw(performance.now());
  try {
    session = await ort.InferenceSession.create("./models/snake_ppo.onnx", {
      executionProviders: ["wasm"],
    });
    elStatus.textContent = "ready — press Watch agent";
    btnAgent.disabled = false;
    btnHuman.disabled = false;
  } catch (err) {
    console.error(err);
    elStatus.textContent = "model missing — run export";
    btnAgent.disabled = true;
  }
}

btnAgent.disabled = true;
btnHuman.disabled = true;
boot();
