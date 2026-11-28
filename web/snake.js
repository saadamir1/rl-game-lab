/**
 * Browser Snake matching Python SnakeEnv vector_fs obs (17-dim) + ONNX PPO.
 * 12 base features + 4 flood-fill free-space fractions + 1 tail distance.
 */

// onnxruntime-web (classic script) → window.ort; pin WASM to CDN for Pages
const ort = window.ort;
if (ort?.env?.wasm) {
  ort.env.wasm.wasmPaths =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
}

const GRID = 10;
const MAX_STEPS = 300;
const CELL = 40;
const DIRS = [
  [-1, 0],
  [0, 1],
  [1, 0],
  [0, -1],
];
const OPP = { 0: 2, 1: 3, 2: 0, 3: 1 };

const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const elScore = document.getElementById("score");
const elSteps = document.getElementById("steps");
const elStatus = document.getElementById("status");
const btnAgent = document.getElementById("btn-agent");
const btnHuman = document.getElementById("btn-human");
const btnReset = document.getElementById("btn-reset");

let session = null;
let mode = "agent"; // agent | human | dead
let timer = null;
let humanAction = null;

const state = {
  snake: [],
  direction: 1,
  food: [0, 0],
  steps: 0,
  score: 0,
  alive: true,
};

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
  if (!free.length) {
    state.food = state.snake[state.snake.length - 1];
    return;
  }
  state.food = free[randInt(free.length)];
}

function resetGame() {
  const mid = Math.floor(GRID / 2);
  state.snake = [
    [mid, mid - 1],
    [mid, mid],
    [mid, mid + 1],
  ];
  state.direction = 1;
  state.steps = 0;
  state.score = 0;
  state.alive = true;
  spawnFood();
  humanAction = null;
  elScore.textContent = "0";
  elSteps.textContent = "0";
  draw();
}

const OBS_DIM = 17;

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

/** Free-space fraction after taking each action (matches SnakeEnv._free_space_per_action). */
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
    newBody.delete(nxtKey); // head cell free for flood start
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

/** Same 17-dim features as Python SnakeEnv obs_mode=vector_fs */
function vectorObs() {
  const [hy, hx] = state.snake[state.snake.length - 1];
  const body = new Set(state.snake.map(([y, x]) => `${y},${x}`));
  const danger = new Float32Array(4);
  for (let i = 0; i < 4; i++) {
    const [dy, dx] = DIRS[i];
    const ny = hy + dy;
    const nx = hx + dx;
    if (ny < 0 || ny >= GRID || nx < 0 || nx >= GRID || body.has(`${ny},${nx}`)) {
      danger[i] = 1;
    }
  }
  const direction = new Float32Array(4);
  direction[state.direction] = 1;
  const [fy, fx] = state.food;
  const g = GRID - 1 || 1;
  const foodDx = (fx - hx) / g;
  const foodDy = (fy - hy) / g;
  const lengthFrac = state.snake.length / (GRID * GRID);
  const stepsLeft = Math.max(0, MAX_STEPS - state.steps) / MAX_STEPS;
  return Float32Array.from([
    ...danger,
    ...direction,
    foodDx,
    foodDy,
    lengthFrac,
    stepsLeft,
    ...freeSpacePerAction(),
    tailDistanceFrac(),
  ]);
}

function isCollision(cell) {
  const [y, x] = cell;
  if (y < 0 || y >= GRID || x < 0 || x >= GRID) return true;
  return state.snake.some(([sy, sx]) => sy === y && sx === x);
}

function step(action) {
  if (!state.alive) return;
  if (action !== OPP[state.direction]) state.direction = action;
  const [hy, hx] = state.snake[state.snake.length - 1];
  const [dy, dx] = DIRS[state.direction];
  const head = [hy + dy, hx + dx];
  state.steps += 1;

  if (isCollision(head)) {
    state.alive = false;
    elStatus.textContent = "dead";
    stopLoop();
    draw();
    return;
  }

  state.snake.push(head);
  if (head[0] === state.food[0] && head[1] === state.food[1]) {
    state.score += 1;
    elScore.textContent = String(state.score);
    if (state.snake.length >= GRID * GRID) {
      state.alive = false;
      elStatus.textContent = "won";
      stopLoop();
    } else {
      spawnFood();
    }
  } else {
    state.snake.shift();
  }

  if (state.alive && state.steps >= MAX_STEPS) {
    state.alive = false;
    elStatus.textContent = "time up";
    stopLoop();
  }

  elSteps.textContent = String(state.steps);
  draw();
}

function draw() {
  ctx.fillStyle = "#121820";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  // grid
  ctx.strokeStyle = "#1c2630";
  for (let i = 0; i <= GRID; i++) {
    ctx.beginPath();
    ctx.moveTo(i * CELL, 0);
    ctx.lineTo(i * CELL, GRID * CELL);
    ctx.moveTo(0, i * CELL);
    ctx.lineTo(GRID * CELL, i * CELL);
    ctx.stroke();
  }
  const [fy, fx] = state.food;
  ctx.fillStyle = "#e45d5d";
  ctx.fillRect(fx * CELL + 2, fy * CELL + 2, CELL - 4, CELL - 4);
  state.snake.forEach(([y, x], i) => {
    ctx.fillStyle = i === state.snake.length - 1 ? "#3dbe8c" : "#2a8f66";
    ctx.fillRect(x * CELL + 2, y * CELL + 2, CELL - 4, CELL - 4);
  });
}

async function agentAction() {
  const obs = vectorObs();
  const tensor = new ort.Tensor("float32", obs, [1, OBS_DIM]);
  const out = await session.run({ obs: tensor });
  const key = Object.keys(out)[0];
  return Number(out[key].data[0]);
}

function stopLoop() {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
}

function startLoop() {
  stopLoop();
  timer = setInterval(async () => {
    if (!state.alive) return;
    try {
      if (mode === "agent") {
        const a = await agentAction();
        step(a);
      } else if (mode === "human") {
        const a = humanAction == null ? state.direction : humanAction;
        humanAction = null;
        step(a);
      }
    } catch (err) {
      console.error(err);
      elStatus.textContent = "error";
      stopLoop();
    }
  }, 120);
}

btnAgent.addEventListener("click", () => {
  mode = "agent";
  resetGame();
  elStatus.textContent = "agent";
  startLoop();
});

btnHuman.addEventListener("click", () => {
  mode = "human";
  resetGame();
  elStatus.textContent = "human";
  startLoop();
});

btnReset.addEventListener("click", () => {
  resetGame();
  elStatus.textContent = mode;
  if (!timer) startLoop();
});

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
  if (map[e.code] !== undefined) {
    e.preventDefault();
    humanAction = map[e.code];
  }
});

async function boot() {
  elStatus.textContent = "loading model…";
  try {
    session = await ort.InferenceSession.create("./models/snake_ppo.onnx", {
      executionProviders: ["wasm"],
    });
    elStatus.textContent = "ready";
    btnAgent.disabled = false;
    btnHuman.disabled = false;
    resetGame();
  } catch (err) {
    console.error(err);
    elStatus.textContent = "model missing — run export";
    btnAgent.disabled = true;
  }
}

btnAgent.disabled = true;
boot();
