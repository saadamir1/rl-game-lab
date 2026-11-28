/** Dashboard: Snake via FastAPI /v1/predict + human-vs-AI same-seed compare. */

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
const elBackend = document.getElementById("backend");
const elValue = document.getElementById("value");
const elProbs = document.getElementById("probs");
const elApi = document.getElementById("api-status");
const elModel = document.getElementById("model");
const elMode = document.getElementById("mode");
const elHuman = document.getElementById("human-score");
const elAgentCmp = document.getElementById("agent-score");
const elZoo = document.getElementById("zoo");

let timer = null;
let humanAction = null;
let episodeSeed = 1;
let mode = "agent";

const state = {
  snake: [],
  direction: 1,
  food: [0, 0],
  steps: 0,
  score: 0,
  alive: true,
  rng: null,
};

function mulberry32(a) {
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randInt(n) {
  return Math.floor(state.rng() * n);
}

function spawnFood() {
  const occupied = new Set(state.snake.map(([y, x]) => `${y},${x}`));
  const free = [];
  for (let y = 0; y < GRID; y++) {
    for (let x = 0; x < GRID; x++) {
      if (!occupied.has(`${y},${x}`)) free.push([y, x]);
    }
  }
  state.food = free.length ? free[randInt(free.length)] : state.snake.at(-1);
}

function resetGame(seed) {
  episodeSeed = seed ?? (Math.floor(Math.random() * 1e9) + 1);
  state.rng = mulberry32(episodeSeed);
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

function isCollision(cell) {
  const [y, x] = cell;
  if (y < 0 || y >= GRID || x < 0 || x >= GRID) return true;
  return state.snake.some(([sy, sx]) => sy === y && sx === x);
}

function step(action) {
  if (!state.alive) return;
  if (action !== OPP[state.direction]) state.direction = action;
  const [hy, hx] = state.snake.at(-1);
  const [dy, dx] = DIRS[state.direction];
  const head = [hy + dy, hx + dx];
  state.steps += 1;
  if (isCollision(head)) {
    state.alive = false;
    elStatus.textContent = "dead";
    stopLoop();
    draw();
    onEpisodeEnd();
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
      onEpisodeEnd();
    } else spawnFood();
  } else {
    state.snake.shift();
  }
  if (state.alive && state.steps >= MAX_STEPS) {
    state.alive = false;
    elStatus.textContent = "time up";
    stopLoop();
    onEpisodeEnd();
  }
  elSteps.textContent = String(state.steps);
  draw();
}

function draw() {
  ctx.fillStyle = "#121820";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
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

function renderProbs(probs, value) {
  elProbs.innerHTML = "";
  ["up", "right", "down", "left"].forEach((name) => {
    const p = probs?.[name] ?? 0;
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `<span>${name}</span><div class="prob-bar"><span style="width:${(
      p * 100
    ).toFixed(1)}%"></span></div><span>${(p * 100).toFixed(0)}%</span>`;
    elProbs.appendChild(row);
  });
  elValue.textContent = value == null ? "—" : Number(value).toFixed(2);
}

async function apiPredict() {
  const body = {
    model_id: elModel.value || null,
    state: {
      grid_size: GRID,
      snake: state.snake,
      food: state.food,
      direction: state.direction,
      steps: state.steps,
      max_steps: MAX_STEPS,
    },
  };
  // Prefer explain (probs + value); fall back to predict
  let res = await fetch("/v1/explain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    res = await fetch("/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    elBackend.textContent = data.backend;
    return data.action;
  }
  const data = await res.json();
  elBackend.textContent = data.backend;
  renderProbs(data.action_probs, data.value);
  return data.action;
}

function stopLoop() {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
}

function startLoop() {
  stopLoop();
  mode = elMode.value;
  timer = setInterval(async () => {
    if (!state.alive) return;
    try {
      if (mode === "agent") {
        step(await apiPredict());
      } else {
        const a = humanAction == null ? state.direction : humanAction;
        humanAction = null;
        step(a);
      }
    } catch (err) {
      console.error(err);
      elStatus.textContent = "api error";
      stopLoop();
    }
  }, 110);
}

async function onEpisodeEnd() {
  if (mode !== "human") return;
  const humanScore = state.score;
  elHuman.textContent = String(humanScore);
  elStatus.textContent = "agent replay…";
  // Replay same seed with agent until death
  resetGame(episodeSeed);
  mode = "agent";
  elMode.value = "agent";
  elStatus.textContent = "agent";
  await new Promise((resolve) => {
    const id = setInterval(async () => {
      if (!state.alive) {
        clearInterval(id);
        elAgentCmp.textContent = String(state.score);
        elStatus.textContent =
          state.score > humanScore ? "agent wins" : state.score < humanScore ? "you win" : "tie";
        resolve();
        return;
      }
      try {
        step(await apiPredict());
      } catch (e) {
        clearInterval(id);
        elStatus.textContent = "api error";
        resolve();
      }
    }, 50);
  });
}

async function loadModels() {
  const res = await fetch("/v1/models");
  const models = await res.json();
  elModel.innerHTML = "";
  elZoo.innerHTML = "";
  models.forEach((m) => {
    const ok = m.available.sb3 || m.available.onnx;
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.name}${ok ? "" : " (missing)"}`;
    opt.disabled = !ok;
    if (m.default && ok) opt.selected = true;
    elModel.appendChild(opt);

    const li = document.createElement("li");
    li.innerHTML = `<strong>${m.id}</strong> · ${m.algorithm} · ${
      ok ? "ready" : "no weights"
    }${m.meta?.multi_seed_mean != null ? ` · held-out ${m.meta.multi_seed_mean}` : ""}`;
    elZoo.appendChild(li);
  });
}

document.getElementById("btn-start").addEventListener("click", () => {
  mode = elMode.value;
  resetGame();
  elStatus.textContent = mode;
  startLoop();
});

document.getElementById("btn-reset").addEventListener("click", () => {
  resetGame();
  elStatus.textContent = "idle";
  stopLoop();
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

(async function boot() {
  try {
    const h = await fetch("/health").then((r) => r.json());
    elApi.textContent = `API ok · ${h.models_available} models`;
    elApi.classList.add("ok");
    await loadModels();
    resetGame();
  } catch (e) {
    elApi.textContent = "API down";
    elApi.classList.add("bad");
  }
})();
