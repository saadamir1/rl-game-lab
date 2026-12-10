/**
 * Starfall — cinematic Lunar descent (obs-space canvas + /v1/lunar API).
 * Contact plane: Gym obs y=0 ⇒ feet on helipad (LEG_DOWN). Pad at y = −FOOT_OBS.
 */

const API = "";
/** Matches Gymnasium LEG_DOWN/SCALE normalized by VIEWPORT_H/(2·SCALE). */
const FOOT_OBS = 0.09;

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
  btnReelOn: document.getElementById("btn-reel-on"),
  btnReelOff: document.getElementById("btn-reel-off"),
  btnShowcase: document.getElementById("btn-showcase"),
  btnDuel: document.getElementById("btn-duel"),
  thrust: document.getElementById("thrust-pad"),
  lede: document.getElementById("sf-lede"),
};

const ctx = els.canvas.getContext("2d");
const stars = Array.from({ length: 140 }, () => ({
  x: Math.random(),
  y: Math.random() * 0.72,
  r: Math.random() * 1.35 + 0.2,
  a: Math.random() * 0.55 + 0.15,
}));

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
  reel: false,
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
 */
function drawShip(d, scale, footTip, ghost = false) {
  const act = ghost ? "noop" : d.action_name;
  const bodyBot = footTip * 0.22;
  const bodyTop = -17 * scale;
  const noseY = -27 * scale;
  const hipY = footTip * 0.28;
  const tipY = footTip;
  const padH = Math.max(2.2, 2.4 * scale);

  if (ghost) ctx.globalAlpha = 0.45;

  if (act === "main") {
    const flicker = 0.88 + Math.sin(state.t * 0.45) * 0.12 + Math.random() * 0.05;
    const grd = ctx.createLinearGradient(0, bodyBot, 0, bodyBot + 34 * scale * flicker);
    grd.addColorStop(0, "rgba(255,255,255,0.95)");
    grd.addColorStop(0.35, "rgba(120,210,255,0.9)");
    grd.addColorStop(1, "rgba(40,120,255,0)");
    ctx.fillStyle = grd;
    ctx.beginPath();
    ctx.moveTo(-6.5 * scale, bodyBot + 1 * scale);
    ctx.quadraticCurveTo(0, bodyBot + 36 * scale * flicker, 6.5 * scale, bodyBot + 1 * scale);
    ctx.closePath();
    ctx.fill();
  }
  if (act === "left" || act === "right") {
    const side = act === "left" ? 1 : -1;
    const pulse = 0.9 + 0.1 * Math.sin(state.t * 0.6);
    ctx.fillStyle = `rgba(160,220,255,${0.75 * pulse})`;
    ctx.beginPath();
    ctx.ellipse(side * 14 * scale, 1 * scale, 9 * scale * pulse, 2.8 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Legs — tips end exactly at tipY (deck contact).
  ctx.strokeStyle = ghost ? "rgba(200,210,220,0.7)" : "#c5ccd6";
  ctx.lineWidth = 2.1 * scale;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const side of [-1, 1]) {
    const fx = side * 13.5 * scale;
    ctx.beginPath();
    ctx.moveTo(side * 5 * scale, hipY);
    ctx.lineTo(fx, tipY - padH);
    ctx.lineTo(side * 10 * scale, tipY - padH - 2);
    ctx.stroke();
    // Foot pad: bottom edge on tipY (sits on deck, never through it).
    const lit = !ghost && d[side < 0 ? "leg_left" : "leg_right"];
    ctx.fillStyle = lit ? "#3dde9a" : ghost ? "rgba(160,170,180,0.7)" : "#8b93a0";
    ctx.beginPath();
    ctx.ellipse(fx, tipY - padH, 5.2 * scale, padH, 0, 0, Math.PI * 2);
    ctx.fill();
    if (lit) {
      ctx.strokeStyle = "rgba(80,255,180,0.55)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.strokeStyle = "#c5ccd6";
      ctx.lineWidth = 2.1 * scale;
    }
  }

  // Grid fins
  ctx.fillStyle = ghost ? "rgba(40,45,55,0.5)" : "#2a3038";
  ctx.fillRect(-13.5 * scale, -2 * scale, 4.5 * scale, 7 * scale);
  ctx.fillRect(9 * scale, -2 * scale, 4.5 * scale, 7 * scale);

  const body = ctx.createLinearGradient(-12 * scale, 0, 12 * scale, 0);
  body.addColorStop(0, "#c8ced8");
  body.addColorStop(0.45, "#ffffff");
  body.addColorStop(1, "#aeb6c4");
  ctx.fillStyle = body;
  roundRect(-8.5 * scale, bodyTop, 17 * scale, bodyBot - bodyTop + 2 * scale, 5.5 * scale);
  ctx.fill();
  ctx.strokeStyle = "rgba(30,40,55,0.25)";
  ctx.lineWidth = 1;
  roundRect(-8.5 * scale, bodyTop, 17 * scale, bodyBot - bodyTop + 2 * scale, 5.5 * scale);
  ctx.stroke();

  const nose = ctx.createLinearGradient(0, noseY, 0, bodyTop + 4 * scale);
  nose.addColorStop(0, "#3a322c");
  nose.addColorStop(1, "#6a5e54");
  ctx.fillStyle = nose;
  ctx.beginPath();
  ctx.moveTo(0, noseY);
  ctx.quadraticCurveTo(10.5 * scale, bodyTop - 1 * scale, 8.5 * scale, bodyTop + 4 * scale);
  ctx.lineTo(-8.5 * scale, bodyTop + 4 * scale);
  ctx.quadraticCurveTo(-10.5 * scale, bodyTop - 1 * scale, 0, noseY);
  ctx.fill();

  ctx.fillStyle = "rgba(20,40,70,0.9)";
  ctx.fillRect(-4.5 * scale, -8 * scale, 9 * scale, 3.5 * scale);

  ctx.strokeStyle = "rgba(220,40,40,0.6)";
  ctx.lineWidth = 1.4 * scale;
  ctx.beginPath();
  ctx.moveTo(-7.5 * scale, 3.5 * scale);
  ctx.lineTo(7.5 * scale, 3.5 * scale);
  ctx.stroke();

  if (ghost) ctx.globalAlpha = 1;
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
  earth.addColorStop(0, "rgba(60,140,255,0.18)");
  earth.addColorStop(0.55, "rgba(30,80,160,0.07)");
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

  // Regolith — flat under the precision zone so the deck reads as one plane.
  ctx.beginPath();
  ctx.moveTo(0, h);
  ctx.lineTo(0, ground + 48);
  for (let i = 0; i <= 56; i++) {
    const ox = -1.05 + (2.1 * i) / 56;
    const { px } = toCanvas(ox, padY, w, h);
    const onPad = ox >= padX1 - 0.05 && ox <= padX2 + 0.05;
    const bump = onPad ? 0 : Math.sin(i * 1.12) * 15 + Math.cos(i * 0.52) * 8;
    ctx.lineTo(px, ground + bump);
  }
  ctx.lineTo(w, h);
  ctx.closePath();
  const dirt = ctx.createLinearGradient(0, ground - 12, 0, h);
  dirt.addColorStop(0, "#4a4034");
  dirt.addColorStop(0.35, "#2e2820");
  dirt.addColorStop(1, "#14110d");
  ctx.fillStyle = dirt;
  ctx.fill();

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

  // Raised concrete slab — TOP FACE is the contact plane at `ground`.
  ctx.fillStyle = "#1a1f28";
  roundRect(zoneL - 8, ground, padW + 16, slab + 4, 3);
  ctx.fill();

  const topFace = ctx.createLinearGradient(0, ground - 1, 0, ground + 5);
  topFace.addColorStop(0, "#6a7585");
  topFace.addColorStop(1, "#3a4452");
  ctx.fillStyle = topFace;
  roundRect(zoneL - 6, ground, padW + 12, 5, 2);
  ctx.fill();

  // Precision LED ring on the TOP face only
  ctx.strokeStyle = "rgba(70,230,190,0.95)";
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

  // Approach beacons
  for (const fx of [zoneL - 2, zoneR + 2]) {
    ctx.fillStyle = "#d0d6e0";
    ctx.fillRect(fx - 1, ground - 20, 2, 20);
    ctx.fillStyle = "#ff3b3b";
    ctx.shadowColor = "#ff3b3b";
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.arc(fx, ground - 22, 3.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;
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
    els.caption.textContent = `Drop armed · x ${state.drop.x.toFixed(2)} · alt ${state.drop.y.toFixed(2)} — Engage`;
  } else if (d.outcome === "settling") {
    els.caption.textContent = `Contact — settling (${d.settle_streak ?? 0}/18)`;
  } else if (state.reel) {
    els.caption.textContent =
      d.difficulty === "hard" ? "Storm descent · precision pad" : "Calm descent";
  } else {
    els.caption.textContent = d.note || "—";
  }
  els.livePill.textContent = state.running ? "LIVE" : d.done ? "DONE" : "READY";

  if (d.done) {
    stopLoop();
    if (!wasDone) {
      if (d.outcome === "landed") state.streak += 1;
      else state.streak = 0;
      if (els.hudStreak) els.hudStreak.textContent = String(state.streak);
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
  const d = await api("/v1/lunar/reset", body);
  state.sessionId = d.session_id;
  state.pendingSeed = null;
  updateHud(d, { snap: true });
  return d;
}

function tickDelayMs() {
  const d = state.data;
  if (!d || !state.reel) return 45;
  // Slow-mo in the final approach / settle for the reel.
  if (d.outcome === "settling" || d.y < 0.22) return 95;
  if (d.y < 0.4) return 70;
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
    updateHud(await api("/v1/lunar/step", body));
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
  els.btnPlay.disabled = false;
  els.btnPause.disabled = true;
  if (state.data) els.livePill.textContent = state.data.done ? "DONE" : "READY";
}

function setMode(mode, { reset = true } = {}) {
  state.mode = mode;
  els.btnAgent.classList.toggle("active-mode", mode === "agent");
  els.btnHuman.classList.toggle("active-mode", mode === "human");
  els.thrust.classList.toggle("human-on", mode === "human");
  state.heldThrust = null;
  if (mode === "human") {
    els.caption.textContent =
      state.difficulty === "hard"
        ? "Manual on Storm — hard mode. Prefer Calm to practice, or run Duel."
        : "Manual — W/Space main · A/D RCS taps · Engage.";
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
  els.caption.textContent = `Drop armed · x ${state.drop.x.toFixed(2)} · alt ${state.drop.y.toFixed(2)} — Engage`;
});

function setReel(on) {
  state.reel = on;
  document.body.classList.toggle("sf-reel", on);
  els.btnReelOn?.classList.toggle("active-mode", on);
  els.btnReelOff?.classList.toggle("active-mode", !on);
  if (els.lede) {
    els.lede.textContent = on
      ? "Storm wind. Tight pad. Live policy."
      : "";
    if (!on) {
      els.lede.innerHTML =
        "Precision landing under <strong>randomized wind</strong>. Success needs a <strong>tight pad hit</strong> and a settled craft — not a fly-by.";
    }
  }
  if (state.data) updateHud(state.data);
}

async function runShowcase() {
  setReel(true);
  setPlaceMode(false);
  state.mode = "agent";
  els.btnAgent.classList.add("active-mode");
  els.btnHuman.classList.remove("active-mode");
  els.thrust.classList.remove("human-on");
  state.difficulty = "hard";
  els.btnHard.classList.add("active-mode");
  els.btnStd.classList.remove("active-mode");
  state.drop = { ...SHOWCASE_DROP };
  state.lastDrop = { ...SHOWCASE_DROP };
  await resetEpisode({ seed: SHOWCASE_SEED, drop: SHOWCASE_DROP });
  els.caption.textContent = "Showcase · Storm stress drop · Auto";
  startLoop();
}

async function armDuel() {
  setReel(true);
  setPlaceMode(false);
  state.difficulty = "hard";
  els.btnHard.classList.add("active-mode");
  els.btnStd.classList.remove("active-mode");
  setMode("human", { reset: false });
  state.drop = { ...SHOWCASE_DROP };
  state.lastDrop = { ...SHOWCASE_DROP };
  state.duelArmed = true;
  await resetEpisode({ seed: SHOWCASE_SEED, drop: SHOWCASE_DROP });
  els.caption.textContent = "Duel · your try first · then Watch agent (R)";
}

async function agentReplayDrop() {
  if (!state.lastDrop) return;
  setMode("agent", { reset: false });
  state.difficulty = "hard";
  els.btnHard.classList.add("active-mode");
  els.btnStd.classList.remove("active-mode");
  await resetEpisode({ seed: SHOWCASE_SEED, drop: state.lastDrop });
  els.caption.textContent = "Agent replay · same drop";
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
els.btnReelOn?.addEventListener("click", () => setReel(true));
els.btnReelOff?.addEventListener("click", () => setReel(false));
els.btnShowcase?.addEventListener("click", () => runShowcase().catch(showErr));
els.btnDuel?.addEventListener("click", () => armDuel().catch(showErr));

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
  setMode("agent");
  setPlaceMode(false);
  setReel(false);
  if (!(await checkApi())) return;
  try {
    await resetEpisode();
  } catch (err) {
    showErr(err);
  }
})();
