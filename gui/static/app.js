const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const PREFS_KEY = "aster-board-prefs";
const GAME_KEY = "aster-board-game";
const TIMES = [
  { id: "1+0", label: "1 min", base: 60000, inc: 0 },
  { id: "3+0", label: "3 min", base: 180000, inc: 0 },
  { id: "3+2", label: "3 | 2", base: 180000, inc: 2000 },
  { id: "5+0", label: "5 min", base: 300000, inc: 0 },
  { id: "10+0", label: "10 min", base: 600000, inc: 0 },
  { id: "15+10", label: "15 | 10", base: 900000, inc: 10000 },
  { id: "inf", label: "Unlimited", base: 0, inc: 0 },
];
const THINKS = [
  { id: 500, label: "0.5s" },
  { id: 1000, label: "1s" },
  { id: 2000, label: "2s" },
  { id: 5000, label: "5s" },
];
const PIECE_NAME = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };
const VALUE = { p: 1, n: 3, b: 3, r: 5, q: 9 };

const $ = (id) => document.getElementById(id);
const boardEl = $("board");
const arrowsEl = $("arrows");

const prefs = Object.assign({
  mode: "play",
  color: "white",
  time: "5+0",
  think: 1000,
  threads: "1",
  hash: "64",
  multipv: "3",
  lines: true,
  sound: true,
  flip: false,
  engine: "",
  whiteEngine: "",
  blackEngine: "",
  fen: "",
}, JSON.parse(localStorage.getItem(PREFS_KEY) || "{}"));

let engines = [];
let state = null;
let gameId = null;
let source = null;
let pollTimer = null;
let replayTimer = null;
let viewPly = 0;
let follow = true;
let selected = null;
let arrows = [];
let reds = [];
let dragArrow = null;
let currentLegal = [];
let legalToken = 0;
let lines = [];
let lineMeta = null;
let clockBase = null;
let clockAt = 0;
let flagSent = null;
let dismissed = null;
let endSound = null;
let lineEpoch = null;
let animate = false;
let drag = null;
let moveFlight = false;
let resignArmed = false;
let audioCtx = null;

function savePrefs() {
  prefs.mode = mode();
  prefs.color = color();
  prefs.time = timeId();
  prefs.think = thinkId();
  prefs.threads = $("threads").value;
  prefs.hash = $("hash").value;
  prefs.multipv = $("multipv").value;
  prefs.lines = $("showLines").checked;
  prefs.engine = $("engine").value;
  prefs.whiteEngine = $("whiteEngine").value;
  prefs.blackEngine = $("blackEngine").value;
  prefs.fen = $("fen").value;
  prefs.flip = prefs.flip;
  localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
}

function mode() {
  return document.querySelector(".modes button.on").dataset.mode;
}
function color() {
  return document.querySelector(".color-btn.on").dataset.color;
}
function timeId() {
  return document.querySelector("#timePills .pill.on").dataset.id;
}
function thinkId() {
  return Number(document.querySelector("#thinkPills .pill.on").dataset.id);
}

function toast(text) {
  const el = $("toast");
  el.textContent = text;
  el.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove("show"), 2400);
}

async function api(path, body) {
  const response = await fetch(path, body == null ? undefined : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "request failed");
  return data;
}

function parseFen(fen) {
  const squares = {};
  const rows = fen.split(" ")[0].split("/");
  rows.forEach((row, rankIndex) => {
    let file = 0;
    for (const ch of row) {
      if (ch >= "1" && ch <= "8") file += Number(ch);
      else {
        squares["abcdefgh"[file] + (8 - rankIndex)] = ch;
        file += 1;
      }
    }
  });
  return squares;
}

function counts(fen) {
  const tally = { P: 0, N: 0, B: 0, R: 0, Q: 0, p: 0, n: 0, b: 0, r: 0, q: 0 };
  for (const ch of fen.split(" ")[0]) if (tally[ch] != null) tally[ch] += 1;
  return tally;
}

function materialValue(tally, white) {
  const letters = white ? "PNBRQ" : "pnbrq";
  let total = 0;
  for (const letter of letters) total += VALUE[letter.toLowerCase()] * tally[letter];
  return total;
}

function captured(startFen, fen, byWhite) {
  const start = counts(startFen);
  const now = counts(fen);
  const mine = byWhite ? "pnbrq" : "PNBRQ";
  const out = [];
  for (const letter of mine) {
    const diff = start[letter] - now[letter];
    for (let i = 0; i < diff; i += 1) out.push(letter);
  }
  return out;
}

function frame() {
  if (!state || state.phase === "boot") {
    const fen = state && state.startFen ? state.startFen : START_FEN;
    return { fen, check: false, last: null, white: 0, black: 0 };
  }
  if (viewPly <= 0) {
    return {
      fen: state.startFen,
      check: !!state.startCheck,
      last: null,
      white: state.clocks.base,
      black: state.clocks.base,
    };
  }
  const move = state.moves[viewPly - 1];
  return { fen: move.fen, check: move.check, last: move.uci, white: move.white, black: move.black };
}

function kingSquare(fen, whiteTurn) {
  const target = whiteTurn ? "K" : "k";
  const squares = parseFen(fen);
  return Object.keys(squares).find((square) => squares[square] === target) || null;
}

function squareOf(row, col) {
  const file = prefs.flip ? 7 - col : col;
  const rank = prefs.flip ? row : 7 - row;
  return "abcdefgh"[file] + (rank + 1);
}

function gridOf(square) {
  const file = square.charCodeAt(0) - 97;
  const rank = Number(square[1]) - 1;
  return {
    col: prefs.flip ? 7 - file : file,
    row: prefs.flip ? rank : 7 - rank,
  };
}

function renderBoard() {
  const current = frame();
  const squares = parseFen(current.fen);
  const turn = current.fen.split(" ")[1] === "w" ? "white" : "black";
  const checkSquare = current.check ? kingSquare(current.fen, turn === "white") : null;
  const lastFrom = current.last ? current.last.slice(0, 2) : null;
  const lastTo = current.last ? current.last.slice(2, 4) : null;
  const size = boardEl.clientWidth / 8 || 0;
  boardEl.innerHTML = "";
  for (let row = 0; row < 8; row += 1) {
    for (let col = 0; col < 8; col += 1) {
      const name = squareOf(row, col);
      const file = name.charCodeAt(0) - 97;
      const rank = Number(name[1]) - 1;
      const cell = document.createElement("div");
      cell.className = "square " + ((file + rank) % 2 === 0 ? "dark" : "light");
      cell.dataset.square = name;
      cell.setAttribute("role", "gridcell");
      const piece = squares[name];
      const label = [name, piece ? (piece === piece.toUpperCase() ? "white " : "black ") + PIECE_NAME[piece.toLowerCase()] : "empty"].join(", ");
      cell.setAttribute("aria-label", label);
      if (name === lastFrom || name === lastTo) cell.insertAdjacentHTML("beforeend", '<div class="mark last"></div>');
      if (name === selected) cell.insertAdjacentHTML("beforeend", '<div class="mark selected"></div>');
      if (name === checkSquare) cell.insertAdjacentHTML("beforeend", '<div class="mark check"></div>');
      if (reds.includes(name)) cell.insertAdjacentHTML("beforeend", '<div class="mark red"></div>');
      if (col === 0) cell.insertAdjacentHTML("beforeend", `<div class="coord rank">${name[1]}</div>`);
      if (row === 7) cell.insertAdjacentHTML("beforeend", `<div class="coord file">${name[0]}</div>`);
      const hint = document.createElement("div");
      hint.className = "hint";
      cell.appendChild(hint);
      if (piece && !(drag && drag.from === name)) {
        const holder = document.createElement("div");
        holder.className = "piece";
        holder.innerHTML = pieceSvg(piece);
        cell.appendChild(holder);
      }
      boardEl.appendChild(cell);
    }
  }
  paintHints(squares);
  drawArrows();
  if (animate && current.last && size) {
    slide(current.last.slice(0, 2), current.last.slice(2, 4), size);
    const rook = castleRook(current.last);
    if (rook) slide(rook.from, rook.to, size);
  }
  animate = false;
}

function slide(from, to, size) {
  const origin = gridOf(from);
  const dest = gridOf(to);
  const holder = boardEl.querySelector(`[data-square="${to}"] .piece`);
  if (!holder) return;
  holder.style.transform = `translate(${(origin.col - dest.col) * size}px, ${(origin.row - dest.row) * size}px)`;
  requestAnimationFrame(() => {
    holder.style.transition = "transform .16s ease-out";
    holder.style.transform = "translate(0, 0)";
  });
}

function castleRook(uci) {
  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  if (from[1] !== to[1] || Math.abs(to.charCodeAt(0) - from.charCodeAt(0)) !== 2) return null;
  if (to[0] === "g") return { from: "h" + from[1], to: "f" + from[1] };
  if (to[0] === "c") return { from: "a" + from[1], to: "d" + from[1] };
  return null;
}

function paintHints(squares) {
  const map = squares || parseFen(frame().fen);
  boardEl.querySelectorAll(".hint").forEach((hint) => { hint.className = "hint"; });
  if (!selected) return;
  for (const uci of currentLegal) {
    if (uci.slice(0, 2) !== selected) continue;
    const target = uci.slice(2, 4);
    const hint = boardEl.querySelector(`[data-square="${target}"] .hint`);
    if (!hint || hint.classList.contains("quiet") || hint.classList.contains("capture")) continue;
    const piece = map[selected];
    const capture = map[target] || (piece && piece.toLowerCase() === "p" && target[0] !== selected[0]);
    hint.classList.add(capture ? "capture" : "quiet");
  }
}

function drawArrows() {
  const parts = ['<defs><marker id="arrowHead" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="3.2" markerHeight="3.2" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#3d7a28"/></marker></defs>'];
  const all = dragArrow ? arrows.concat([dragArrow]) : arrows;
  for (const arrow of all) {
    const a = center(arrow.from);
    const b = center(arrow.to);
    if (!a || !b) continue;
    parts.push(`<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" marker-end="url(#arrowHead)"/>`);
  }
  arrowsEl.innerHTML = parts.join("");
}

function center(square) {
  if (!square) return null;
  const spot = gridOf(square);
  return { x: spot.col + 0.5, y: spot.row + 0.5 };
}

function renderPlayers() {
  const top = prefs.flip ? "white" : "black";
  const bottom = prefs.flip ? "black" : "white";
  fillPlayer($("playerTop"), top);
  fillPlayer($("playerBottom"), bottom);
  $("table").classList.toggle("no-eval", !prefs.lines);
  paintClocks();
}

function idleName(side) {
  const bottom = prefs.flip ? "black" : "white";
  if (side === bottom) return "Luke";
  const select = mode() === "watch" ? $(side === "white" ? "whiteEngine" : "blackEngine") : $("engine");
  const option = select && select.options[select.selectedIndex];
  return option ? option.text : "Engine";
}

function fillPlayer(el, side) {
  const player = state && state.players ? state.players[side] : null;
  const name = player ? player.name : idleName(side);
  const kind = player ? player.kind : (name === "Luke" || name === "White" || name === "Black" ? "human" : "engine");
  const thinking = state && state.thinking === side;
  const current = frame();
  const startFen = state && state.startFen ? state.startFen : START_FEN;
  const caps = captured(startFen, current.fen, side === "white");
  const tally = counts(current.fen);
  const diff = materialValue(tally, true) - materialValue(tally, false);
  const ahead = side === "white" ? diff : -diff;
  const avatar = kind === "engine"
    ? `<div class="avatar engine">${pieceSvg("N")}</div>`
    : `<div class="avatar">${escapeHtml(name.slice(0, 1))}</div>`;
  el.innerHTML = `
    ${avatar}
    <div class="who">
      <div class="name-line">
        <div class="pname">${escapeHtml(name)}</div>
        ${thinking ? '<span class="dots" aria-label="thinking"><i></i><i></i><i></i></span>' : ""}
      </div>
      <div class="name-line">
        <span class="caps">${caps.map((piece) => `<span class="cap">${pieceSvg(piece)}</span>`).join("")}</span>
        ${ahead > 0 ? `<span class="mat">+${ahead}</span>` : ""}
      </div>
    </div>
    <div class="clock${state && state.clocks && state.clocks.unlimited ? " hidden-clock" : ""}" data-clock="${side}">–</div>`;
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

function renderMoves() {
  const box = $("moves");
  if (!state || !state.moves || !state.moves.length) {
    box.innerHTML = '<div class="empty-moves">Moves will show up here.</div>';
    return;
  }
  const rows = [];
  for (let i = 0; i < state.moves.length; i += 2) {
    const white = state.moves[i];
    const black = state.moves[i + 1];
    rows.push(`<div class="move-row"><div class="mn">${i / 2 + 1}</div>${moveButton(white, i + 1)}${black ? moveButton(black, i + 2) : "<div></div>"}</div>`);
  }
  box.innerHTML = rows.join("");
  const current = box.querySelector(".mv.on");
  if (current) current.scrollIntoView({ block: "nearest" });
}

function moveButton(move, ply) {
  const line = moveEval(ply - 1);
  const badge = line ? `<span class="mv-score ${scoreClass(line)}">${formatScore(line.cp, line.mate)}</span>` : "";
  return `<button type="button" class="mv${ply === viewPly ? " on" : ""}" data-ply="${ply}"><span>${escapeHtml(move.san)}</span>${badge}</button>`;
}

function moveEval(index) {
  const pack = state && state.evals && state.evals[index];
  if (!pack || !pack.lines || !pack.lines.length) return null;
  return pack.lines.slice().sort((a, b) => a.multipv - b.multipv)[0];
}

function scoreClass(line) {
  if (!line) return "e";
  if (line.mate > 0 || (line.cp || 0) > 15) return "w";
  if (line.mate < 0 || (line.cp || 0) < -15) return "b";
  return "e";
}

function packAt(ply) {
  const pack = state && state.evals && state.evals[ply];
  if (!pack || !pack.lines || !pack.lines.length) return null;
  return pack;
}

function stripFirstMove(pv, san) {
  if (!pv || !san) return pv || "";
  const escaped = san.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const stripped = pv.replace(new RegExp("^\\d+\\.{1,3}\\s*" + escaped + "\\s*"), "");
  if (stripped !== pv) return stripped;
  return pv.replace(new RegExp("^" + escaped + "\\s*"), "");
}

function reviewing() {
  return state && (!atLive() || state.status !== "playing");
}

function activeLines() {
  if (!state) return lines;
  if (!reviewing()) return lines;
  const direct = packAt(viewPly);
  if (direct) return direct.lines;
  if (viewPly > 0) {
    const earlier = packAt(viewPly - 1);
    if (earlier) {
      const san = state.moves[viewPly - 1].san;
      return earlier.lines.map((line) => (
        line.multipv === 1 ? { ...line, pv: stripFirstMove(line.pv, san) } : line
      ));
    }
  }
  return [];
}

function renderLines() {
  const box = $("lines");
  const meta = $("engineMeta");
  $("engineBox").hidden = !prefs.lines;
  if (!prefs.lines) {
    box.innerHTML = "";
    return;
  }
  const shown = activeLines();
  const looked = reviewing() ? (packAt(viewPly) || packAt(viewPly - 1)) : null;
  let engineName = state && state.players && state.players.engine
    ? state.players.engine
    : (state && state.players ? (state.players.black.kind === "engine" ? state.players.black.name : state.players.white.name) : "Engine");
  if (looked && looked.side && state.players[looked.side]) engineName = state.players[looked.side].name;
  if (!shown.length) {
    meta.textContent = state && state.thinking && !reviewing() ? engineName + " is thinking" : engineName;
    box.innerHTML = "";
    return;
  }
  const top = shown.slice().sort((a, b) => a.multipv - b.multipv)[0];
  const nps = top.nps ? formatCount(top.nps) + " n/s" : "";
  meta.textContent = [engineName, top.depth ? "depth " + top.depth : "", nps].filter(Boolean).join(" · ");
  box.innerHTML = shown.slice().sort((a, b) => a.multipv - b.multipv).map((line) => {
    const text = formatScore(line.cp, line.mate);
    return `<div class="line"><div class="score ${scoreClass(line)}">${text}</div><div class="pv">${escapeHtml(line.pv || "")}</div></div>`;
  }).join("");
}

function formatScore(cp, mate) {
  if (mate != null) return (mate > 0 ? "+" : mate < 0 ? "-" : "") + "M" + Math.abs(mate);
  if (cp == null) return "0.0";
  const pawns = cp / 100;
  if (Math.abs(pawns) < 0.05) return "0.0";
  return (pawns > 0 ? "+" : "") + pawns.toFixed(1);
}

function formatCount(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(1) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(n >= 1e4 ? 0 : 1) + "k";
  return String(n);
}

function updateEval() {
  const fill = $("evalWhite");
  const score = $("evalScore");
  const top = activeLines().slice().sort((a, b) => a.multipv - b.multipv)[0];
  let percent = 50;
  let text = "0.0";
  let klass = "on-even";
  if (top) {
    text = formatScore(top.cp, top.mate);
    if (top.mate != null) percent = top.mate > 0 ? 100 : 0;
    else percent = 4 + (1 / (1 + Math.exp(-(top.cp || 0) / 220))) * 92;
    if (top.mate > 0 || (top.cp || 0) > 15) klass = "";
    else if (top.mate < 0 || (top.cp || 0) < -15) klass = "on-black";
  }
  const whiteShare = prefs.flip ? 100 - percent : percent;
  fill.style.top = prefs.flip ? "0" : "auto";
  fill.style.bottom = prefs.flip ? "auto" : "0";
  fill.style.height = percent + "%";
  const edge = prefs.flip ? percent : 100 - percent;
  const clamped = Math.max(8, Math.min(92, edge));
  score.style.top = clamped + "%";
  score.textContent = text;
  score.className = "eval-score " + klass;
  void whiteShare;
}

function paintClocks() {
  for (const side of ["white", "black"]) {
    const el = document.querySelector(`[data-clock="${side}"]`);
    if (!el) continue;
    if (!state) {
      const time = TIMES.find((entry) => entry.id === timeId());
      const show = mode() !== "analysis" && time && time.base;
      el.textContent = show ? formatClock(time.base) : "";
      el.classList.toggle("hidden-clock", !show);
      el.classList.remove("run", "low", "dead");
      continue;
    }
    if (state.clocks && state.clocks.unlimited) {
      el.textContent = "";
      el.classList.add("hidden-clock");
      el.classList.remove("run", "low", "dead");
      continue;
    }
    el.classList.remove("hidden-clock");
    if (state.phase !== "ready") {
      el.textContent = formatClock(state.clocks.base || 0);
      el.classList.remove("run", "low", "dead");
      continue;
    }
    const ms = shownClock(side);
    el.textContent = formatClock(ms);
    const running = atLive() && state.clocks.running === side && state.status === "playing";
    el.classList.toggle("run", running && ms >= 10000);
    el.classList.toggle("low", running && ms < 10000);
    el.classList.toggle("dead", ms <= 0 && !running);
    if (running && ms <= 0 && flagSent !== state.id + side) {
      flagSent = state.id + side;
      api(`/api/games/${state.id}/flag`, { color: side }).then((result) => {
        if (!result.flagged) flagSent = null;
      }).catch(() => { flagSent = null; });
    }
  }
}

function atLive() {
  return state && viewPly === state.moves.length;
}

function shownClock(side) {
  if (!atLive()) {
    if (viewPly <= 0) return state.clocks.base;
    return state.moves[viewPly - 1][side];
  }
  let ms = clockBase ? clockBase[side] : state.clocks[side];
  if (clockBase && clockBase.running === side && state.status === "playing") ms -= performance.now() - clockAt;
  return ms;
}

function formatClock(ms) {
  ms = Math.max(0, ms);
  if (ms < 10000) return (ms / 1000).toFixed(1);
  const total = Math.floor(ms / 1000);
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  if (minutes >= 60) {
    const hours = Math.floor(minutes / 60);
    return `${hours}:${String(minutes % 60).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
  }
  return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

function renderAll() {
  renderBoard();
  renderPlayers();
  renderMoves();
  renderLines();
  updateEval();
  const strip = $("resultStrip");
  if (state && state.verdict && state.phase === "ready") {
    strip.innerHTML = `${escapeHtml(state.verdict.title)} <span>${escapeHtml(state.verdict.detail || "")}</span>`;
  } else if (state && state.verdict && state.phase === "error") {
    strip.textContent = "Engine error";
  } else {
    strip.textContent = "";
  }
  $("resignBtn").hidden = !state || state.mode !== "play";
  $("backBtn").disabled = !state || !state.moves.length;
  $("boot").hidden = !(state && state.phase === "boot");
  $("bootText").textContent = state && state.message ? state.message : "Starting engine…";
  paintReplay();
  maybeModal();
}

function maybeModal() {
  if (!state || !state.verdict) return;
  const key = state.id + (state.result || "") + (state.reason || "");
  if (dismissed === key) return;
  $("modalTitle").textContent = state.verdict.title;
  $("modalDetail").textContent = state.verdict.detail || "";
  $("reviewBtn").hidden = !state.moves.length;
  $("rematchBtn").hidden = state.phase === "error";
  $("modal").hidden = false;
  if (endSound !== key && prefs.sound && state.phase !== "error") {
    endSound = key;
    playEnd(state.verdict.title);
  }
}

async function refreshLegal() {
  const token = ++legalToken;
  currentLegal = [];
  if (!state || state.phase !== "ready" || state.mode === "watch") {
    paintHints();
    return;
  }
  try {
    if (state.mode === "play") {
      currentLegal = atLive() && state.canMove ? state.legal : [];
    } else if (atLive()) {
      currentLegal = state.status === "playing" ? state.legal : [];
    } else {
      const data = await api(`/api/games/${state.id}/legal?ply=${viewPly}`);
      if (token !== legalToken) return;
      currentLegal = data.legal;
    }
  } catch (error) {
    if (token === legalToken) currentLegal = [];
  }
  if (token === legalToken) paintHints();
}

function positionKey(next) {
  const last = next.moves.length ? next.moves[next.moves.length - 1].uci : "";
  const players = next.players || { white: {}, black: {} };
  return [
    next.id, next.phase, next.fen, next.status, next.thinking, next.canMove,
    next.moves.length, last, next.check, next.result || "", next.reason || "",
    next.message || "", next.human || "",
    players.white.name, players.black.name, players.white.kind, players.black.kind,
  ].join("~");
}

function evalKey(next) {
  return (next.evals || []).map((pack) => {
    const line = pack && pack.lines && pack.lines[0];
    return line ? [line.depth, line.cp, line.mate, line.pv].join(":") : "";
  }).join("|");
}

function infoKey(next) {
  return (next.infos || []).map((info) => {
    const pv = Array.isArray(info.pv) ? info.pv.join(" ") : (info.pv || "");
    return [info.multipv, info.depth, info.cp, info.mate, pv].join(":");
  }).join("|");
}

function onState(next) {
  const previous = state;
  const previousEval = previous ? evalKey(previous) : "";
  if (
    previous && previous.phase === "ready" && next.phase === "ready" &&
    positionKey(previous) === positionKey(next)
  ) {
    state = next;
    clockBase = { white: next.clocks.white, black: next.clocks.black, running: next.clocks.running };
    clockAt = performance.now();
    const live = atLive() && next.status === "playing";
    if (live && infoKey(previous) !== infoKey(next) && next.infos && next.infos.length) lines = next.infos;
    if (evalKey(next) !== previousEval || (live && infoKey(previous) !== infoKey(next))) {
      renderLines();
      updateEval();
    }
    if (evalKey(next) !== previousEval) renderMoves();
    return;
  }
  const previousMoves = previous && previous.id === next.id ? previous.moves.length : null;
  const wasFollow = follow;
  state = next;
  if (next.phase === "boot") {
    $("setup").hidden = true;
    $("live").hidden = false;
    renderAll();
    return;
  }
  if (wasFollow || viewPly > next.moves.length) {
    viewPly = next.moves.length;
    follow = true;
  } else {
    viewPly = Math.min(viewPly, next.moves.length);
  }
  const becameReady = next.phase === "ready" && (!previous || previous.phase !== "ready" || previous.id !== next.id);
  if (becameReady && next.mode === "play") prefs.flip = next.human === "black";
  animate = previousMoves != null && next.moves.length === previousMoves + 1 && viewPly === next.moves.length;
  if (previousMoves != null && next.moves.length === previousMoves + 1 && prefs.sound) {
    const san = next.moves[next.moves.length - 1].san;
    if (!san.includes("#")) {
      if (san.includes("+")) playCheck();
      else if (san.includes("x")) playCapture();
      else playMove();
    }
  }
  if (previousMoves !== next.moves.length) {
    selected = null;
    arrows = [];
    reds = [];
    $("promo").hidden = true;
  }
  clockBase = { white: next.clocks.white, black: next.clocks.black, running: next.clocks.running };
  clockAt = performance.now();
  if (Array.isArray(next.infos) && (next.infos.length || previousMoves !== next.moves.length)) lines = next.infos;
  $("setup").hidden = true;
  $("live").hidden = false;
  renderAll();
  refreshLegal();
  if (next.phase === "error" && next.message) toast(next.message);
}

function onInfo(info) {
  const epoch = state ? state.moves.length : 0;
  if (info.multipv === 1 && info.depth <= 2 && lineEpoch !== epoch) {
    lines = [];
    lineEpoch = epoch;
  }
  const index = lines.findIndex((line) => line.multipv === info.multipv);
  if (index >= 0) lines[index] = info;
  else lines.push(info);
  lineMeta = info;
  renderLines();
  updateEval();
}

function stopPoll() {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = null;
}

function handleEvent(message) {
  if (!message) return;
  if (message.type === "bye") {
    if (source) source.close();
    stopPoll();
    return;
  }
  if (message.type === "state") onState(message);
  if (message.type === "info") onInfo(message);
}

function startPoll(id) {
  if (pollTimer) return;
  const tick = async () => {
    if (gameId !== id) {
      pollTimer = null;
      return;
    }
    let delay = state && state.thinking ? 220 : 1000;
    try {
      const data = await api(`/api/games/${id}`);
      handleEvent(data);
      if (data && data.thinking) delay = 220;
    } catch (error) {
      pollTimer = null;
      return;
    }
    pollTimer = setTimeout(tick, delay);
  };
  pollTimer = setTimeout(tick, 200);
}

function connect(id) {
  if (source) source.close();
  stopPoll();
  let saw = false;
  source = new EventSource(`/api/games/${id}/events`);
  source.onmessage = (event) => {
    saw = true;
    stopPoll();
    handleEvent(JSON.parse(event.data));
  };
  source.onerror = () => {
    if (!saw) startPoll(id);
  };
  setTimeout(() => {
    if (!saw && gameId === id) startPoll(id);
  }, 600);
}

async function startGame() {
  stopReplay();
  savePrefs();
  const time = TIMES.find((entry) => entry.id === timeId());
  const selectedMode = mode();
  const config = {
    mode: selectedMode,
    human: selectedMode === "play" ? color() : null,
    engineId: selectedMode === "watch" ? null : $("engine").value,
    whiteId: $("whiteEngine").value,
    blackId: $("blackEngine").value,
    baseMs: selectedMode === "analysis" ? 0 : time.base,
    incMs: selectedMode === "analysis" ? 0 : time.inc,
    movetime: thinkId(),
    threads: Number($("threads").value),
    hashMb: Number($("hash").value),
    multipv: Number($("multipv").value),
    fen: selectedMode === "analysis" ? $("fen").value.trim() : "",
  };
  if (selectedMode !== "watch" && !config.engineId) return toast("Choose an engine");
  if (selectedMode === "watch" && (!config.whiteId || !config.blackId)) return toast("Choose both engines");
  $("playBtn").disabled = true;
  if (source) source.close();
  gameId = null;
  try {
    const created = await api("/api/games", config);
    gameId = created.id;
    sessionStorage.setItem(GAME_KEY, gameId);
    prefs.lastConfig = config;
    follow = true;
    viewPly = 0;
    lines = [];
    lineEpoch = null;
    selected = null;
    dismissed = null;
    endSound = null;
    connect(gameId);
    $("setup").hidden = true;
    $("live").hidden = false;
    $("boot").hidden = false;
    $("bootText").textContent = "Starting engine…";
  } catch (error) {
    toast(error.message);
  } finally {
    $("playBtn").disabled = false;
  }
}

async function backToSetup() {
  stopReplay();
  $("modal").hidden = true;
  if (source) source.close();
  source = null;
  const id = gameId;
  gameId = null;
  state = null;
  sessionStorage.removeItem(GAME_KEY);
  if (id) api(`/api/games/${id}/close`, {}).catch(() => {});
  $("live").hidden = true;
  $("setup").hidden = false;
  $("boot").hidden = true;
  viewPly = 0;
  lines = [];
  follow = true;
  renderBoard();
  renderPlayers();
}

function clearMarks() {
  arrows = [];
  reds = [];
  dragArrow = null;
  drawArrows();
  boardEl.querySelectorAll(".mark.red").forEach((el) => el.remove());
}

function chooseMove(uci) {
  if (!uci || moveFlight || !gameId) return;
  const choices = currentLegal.filter((move) => move.slice(0, 2) === uci.slice(0, 2) && move.slice(2, 4) === uci.slice(2, 4));
  const promos = choices.filter((move) => move.length > 4);
  if (promos.length > 1 && uci.length === 4) {
    openPromo(uci.slice(2, 4), promos);
    return;
  }
  sendMove(choices.length === 1 ? choices[0] : uci);
}

function openPromo(square, choices) {
  const promo = $("promo");
  promo.hidden = false;
  promo.querySelectorAll(".promo-choice").forEach((el) => el.remove());
  const spot = gridOf(square);
  const size = boardEl.clientWidth / 8;
  const downward = spot.row <= 3;
  const white = choices[0][4] === choices[0][4].toLowerCase() ? frame().fen.includes(" w ") || true : true;
  const mover = parseFen(frame().fen)[choices[0].slice(0, 2)];
  const isWhite = mover === mover.toUpperCase();
  choices.sort((a, b) => "qrbn".indexOf(a[4]) - "qrbn".indexOf(b[4]));
  choices.forEach((uci, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "promo-choice " + (isWhite ? "white" : "black");
    const row = downward ? spot.row + index : spot.row - index;
    button.style.left = spot.col * size + "px";
    button.style.top = row * size + "px";
    button.style.width = size + "px";
    button.style.height = size + "px";
    const letter = uci[4];
    button.innerHTML = pieceSvg(isWhite ? letter.toUpperCase() : letter);
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      promo.hidden = true;
      sendMove(uci);
    });
    promo.appendChild(button);
  });
  void white;
}

async function sendMove(uci) {
  if (moveFlight || !state) return;
  moveFlight = true;
  selected = null;
  try {
    ensureAudio();
    follow = true;
    handleEvent(await api(`/api/games/${state.id}/move`, { uci, ply: viewPly }));
  } catch (error) {
    toast(error.message);
    refreshLegal();
    renderBoard();
  } finally {
    moveFlight = false;
  }
}

function bindBoard() {
  boardEl.addEventListener("pointerdown", (event) => {
    const cell = event.target.closest(".square");
    if (!cell) return;
    if (event.button === 2) {
      drag = { kind: "arrow", from: cell.dataset.square, pointer: event.pointerId, x: event.clientX, y: event.clientY };
      boardEl.setPointerCapture(event.pointerId);
      return;
    }
    if (event.button !== 0) return;
    clearMarks();
    const square = cell.dataset.square;
    const piece = parseFen(frame().fen)[square];
    const legalHere = currentLegal.some((uci) => uci.slice(0, 2) === square);
    if (selected && currentLegal.some((uci) => uci.slice(0, 2) === selected && uci.slice(2, 4) === square)) {
      chooseMove(selected + square);
      return;
    }
    if (piece && legalHere) {
      const wasSelected = selected === square;
      selected = square;
      drag = { kind: "piece", from: square, pointer: event.pointerId, x: event.clientX, y: event.clientY, moved: false, wasSelected };
      boardEl.setPointerCapture(event.pointerId);
      paintHints();
      boardEl.querySelectorAll(".mark.selected").forEach((el) => el.remove());
      cell.insertAdjacentHTML("afterbegin", '<div class="mark selected"></div>');
      return;
    }
    selected = null;
    paintHints();
    renderBoard();
  });

  boardEl.addEventListener("pointermove", (event) => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 5) return;
    drag.moved = true;
    if (drag.kind === "arrow") {
      const cell = document.elementFromPoint(event.clientX, event.clientY);
      const square = cell && cell.closest ? cell.closest(".square") : null;
      dragArrow = square && square.dataset.square !== drag.from ? { from: drag.from, to: square.dataset.square } : null;
      drawArrows();
      return;
    }
    if (!drag.ghost) {
      const ghost = document.createElement("div");
      ghost.className = "ghost";
      const piece = parseFen(frame().fen)[drag.from];
      ghost.innerHTML = piece ? pieceSvg(piece) : "";
      ghost.style.width = boardEl.clientWidth / 8 + "px";
      ghost.style.height = boardEl.clientWidth / 8 + "px";
      document.body.appendChild(ghost);
      drag.ghost = ghost;
      const holder = boardEl.querySelector(`[data-square="${drag.from}"] .piece`);
      if (holder) holder.remove();
    }
    drag.ghost.style.left = event.clientX + "px";
    drag.ghost.style.top = event.clientY + "px";
  });

  boardEl.addEventListener("pointerup", (event) => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const info = drag;
    drag = null;
    dragArrow = null;
    if (info.ghost) info.ghost.remove();
    const cell = document.elementFromPoint(event.clientX, event.clientY);
    const square = cell && cell.closest ? cell.closest(".square") : null;
    const target = square ? square.dataset.square : null;
    if (info.kind === "arrow") {
      if (target && target !== info.from) {
        const key = info.from + target;
        if (!arrows.some((arrow) => arrow.from + arrow.to === key)) arrows.push({ from: info.from, to: target });
      } else if (target === info.from) {
        if (reds.includes(target)) reds = reds.filter((item) => item !== target);
        else reds.push(target);
      }
      renderBoard();
      return;
    }
    if (info.moved && target && currentLegal.some((uci) => uci.slice(0, 2) === info.from && uci.slice(2, 4) === target)) {
      chooseMove(info.from + target);
      return;
    }
    if (!info.moved) {
      selected = info.wasSelected ? null : info.from;
      renderBoard();
      return;
    }
    selected = null;
    renderBoard();
  });

  boardEl.addEventListener("contextmenu", (event) => event.preventDefault());
  $("promoDim").addEventListener("click", () => { $("promo").hidden = true; selected = null; renderBoard(); });
}

function stopReplay() {
  if (replayTimer) clearInterval(replayTimer);
  replayTimer = null;
}

function paintReplay() {
  const finished = !!(state && state.status === "finished" && state.moves.length && state.phase === "ready");
  $("replay").hidden = !finished;
  if (!finished) {
    if (replayTimer) stopReplay();
    return;
  }
  $("replayStart").disabled = viewPly <= 0;
  $("replayBack").disabled = viewPly <= 0;
  $("replayForward").disabled = viewPly >= state.moves.length;
  $("replayEnd").disabled = viewPly >= state.moves.length;
  $("replayToggle").textContent = replayTimer ? "Pause" : "Replay";
  $("replayToggle").classList.toggle("on", !!replayTimer);
}

function showPly(ply, sliding) {
  if (!state) return;
  const next = Math.max(0, Math.min(state.moves.length, ply));
  animate = !!(sliding && next === viewPly + 1);
  viewPly = next;
  follow = state.status === "playing" && viewPly === state.moves.length;
  selected = null;
  if (animate && prefs.sound && viewPly > 0) {
    const san = state.moves[viewPly - 1].san;
    if (san.includes("+") || san.includes("#")) playCheck();
    else if (san.includes("x")) playCapture();
    else playMove();
  }
  renderAll();
  refreshLegal();
}

function goPly(ply) {
  stopReplay();
  showPly(ply, true);
}

function toggleReplay() {
  if (!state || state.status !== "finished") return;
  if (replayTimer) {
    stopReplay();
    paintReplay();
    return;
  }
  if (viewPly >= state.moves.length) showPly(0, false);
  replayTimer = setInterval(() => {
    if (!state || viewPly >= state.moves.length) {
      stopReplay();
      paintReplay();
      return;
    }
    showPly(viewPly + 1, true);
  }, 650);
  paintReplay();
}

function bindSetup() {
  document.querySelectorAll(".modes button").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".modes button").forEach((item) => item.classList.toggle("on", item === button));
      applyMode();
      savePrefs();
    });
  });
  document.querySelectorAll(".color-btn").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".color-btn").forEach((item) => item.classList.toggle("on", item === button));
      savePrefs();
    });
  });
  $("timePills").innerHTML = TIMES.map((time) => `<button type="button" class="pill${time.id === prefs.time ? " on" : ""}" data-id="${time.id}">${time.label}</button>`).join("");
  $("thinkPills").innerHTML = THINKS.map((think) => `<button type="button" class="pill${think.id === prefs.think ? " on" : ""}" data-id="${think.id}">${think.label}</button>`).join("");
  if (!$("timePills").querySelector(".on")) $("timePills").firstChild.classList.add("on");
  if (!$("thinkPills").querySelector(".on")) $("thinkPills").querySelector('[data-id="1000"]').classList.add("on");
  document.querySelectorAll("#timePills .pill, #thinkPills .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      pill.parentElement.querySelectorAll(".pill").forEach((item) => item.classList.toggle("on", item === pill));
      applyMode();
      savePrefs();
      if (!state) renderPlayers();
    });
  });
  $("threads").value = prefs.threads;
  $("hash").value = prefs.hash;
  $("multipv").value = prefs.multipv;
  $("showLines").checked = prefs.lines !== false;
  $("fen").value = prefs.fen || "";
  $("soundBtn").classList.toggle("on", prefs.sound !== false);
  for (const id of ["threads", "hash", "multipv", "engine", "whiteEngine", "blackEngine", "fen"]) {
    $(id).addEventListener("change", () => {
      savePrefs();
      if (!state) renderPlayers();
    });
  }
  $("fen").addEventListener("input", savePrefs);
  $("showLines").addEventListener("change", () => {
    prefs.lines = $("showLines").checked;
    savePrefs();
    renderPlayers();
    renderLines();
    updateEval();
  });
  $("playBtn").addEventListener("click", startGame);
  $("newGame").addEventListener("click", backToSetup);
  $("modalNew").addEventListener("click", backToSetup);
  $("rematchBtn").addEventListener("click", () => { $("modal").hidden = true; startGame(); });
  $("reviewBtn").addEventListener("click", () => {
    dismissed = state ? state.id + (state.result || "") + (state.reason || "") : dismissed;
    $("modal").hidden = true;
    paintReplay();
  });
  $("replayStart").addEventListener("click", () => goPly(0));
  $("replayBack").addEventListener("click", () => goPly(viewPly - 1));
  $("replayForward").addEventListener("click", () => goPly(viewPly + 1));
  $("replayEnd").addEventListener("click", () => state && goPly(state.moves.length));
  $("replayToggle").addEventListener("click", toggleReplay);
  $("modal").addEventListener("click", (event) => {
    if (event.target === $("modal")) {
      dismissed = state ? state.id + (state.result || "") + (state.reason || "") : dismissed;
      $("modal").hidden = true;
    }
  });
  $("flipBtn").addEventListener("click", () => { prefs.flip = !prefs.flip; savePrefs(); renderBoard(); renderPlayers(); updateEval(); });
  $("backBtn").addEventListener("click", async () => {
    if (!state) return;
    try { follow = true; handleEvent(await api(`/api/games/${state.id}/takeback`, {})); }
    catch (error) { toast(error.message); }
  });
  $("resignBtn").addEventListener("click", async () => {
    if (!resignArmed) {
      resignArmed = true;
      $("resignBtn").classList.add("on");
      setTimeout(() => { resignArmed = false; $("resignBtn").classList.remove("on"); }, 2500);
      return;
    }
    resignArmed = false;
    try { handleEvent(await api(`/api/games/${state.id}/resign`, {})); }
    catch (error) { toast(error.message); }
  });
  $("pgnBtn").addEventListener("click", async () => {
    if (!state || !state.pgn) return toast("No game to copy");
    try {
      await navigator.clipboard.writeText(state.pgn);
      toast("PGN copied");
    } catch (error) {
      toast("Could not copy");
    }
  });
  $("soundBtn").addEventListener("click", () => {
    prefs.sound = !prefs.sound;
    $("soundBtn").classList.toggle("on", prefs.sound);
    savePrefs();
    if (prefs.sound) { ensureAudio(); playMove(); }
  });
  $("moves").addEventListener("click", (event) => {
    const button = event.target.closest(".mv");
    if (!button) return;
    goPly(Number(button.dataset.ply));
  });
  window.addEventListener("keydown", (event) => {
    if (event.target.matches("input, textarea, select")) return;
    const modalOpen = !$("modal").hidden;
    if ((event.key === "ArrowLeft" || event.key === "ArrowRight" || event.key === "Home" || event.key === "End") && state && !modalOpen) {
      event.preventDefault();
      if (event.key === "ArrowLeft") goPly(viewPly - 1);
      else if (event.key === "ArrowRight") goPly(viewPly + 1);
      else if (event.key === "Home") goPly(0);
      else goPly(state.moves.length);
    } else if (event.key === "f" || event.key === "F") {
      prefs.flip = !prefs.flip;
      savePrefs();
      renderBoard();
      renderPlayers();
      updateEval();
    } else if (event.key === "Escape") {
      $("promo").hidden = true;
      if (!$("modal").hidden) {
        dismissed = state ? state.id + (state.result || "") + (state.reason || "") : dismissed;
        $("modal").hidden = true;
      }
      selected = null;
      clearMarks();
      renderBoard();
    }
  });
  window.addEventListener("resize", () => renderBoard());
  setInterval(paintClocks, 100);
}

function applyMode() {
  const selected = mode();
  $("colorBlock").hidden = selected !== "play";
  $("engineBlock").hidden = selected === "watch";
  $("whiteBlock").hidden = selected !== "watch";
  $("blackBlock").hidden = selected !== "watch";
  $("timeBlock").hidden = selected === "analysis";
  $("thinkBlock").hidden = selected === "analysis" || timeId() !== "inf";
  $("multipvBlock").hidden = selected !== "analysis";
  $("fenBlock").hidden = selected !== "analysis";
  $("linesToggle").hidden = false;
  $("engineLabel").textContent = selected === "analysis" ? "Engine" : "Opponent";
  $("playBtn").textContent = selected === "watch" ? "Start match" : selected === "analysis" ? "Analyze" : "Play";
}

function fillEngines() {
  const groups = [
    ["strong", "Stronger engines"],
    ["latest", "Latest builds"],
    ["1.4", "Aster 1.4"],
    ["earlier", "Earlier versions"],
    ["reference", "Reference engines"],
  ];
  const html = groups.map(([id, label]) => {
    const rows = engines.filter((engine) => engine.group === id);
    if (!rows.length) return "";
    return `<optgroup label="${label}">${rows.map((engine) => `<option value="${engine.id}">${escapeHtml(engine.name)}</option>`).join("")}</optgroup>`;
  }).join("");
  for (const id of ["engine", "whiteEngine", "blackEngine"]) $(id).innerHTML = html;
  const fallback = engines.find((engine) => engine.name === "Aster 1.4 captures") || engines[0];
  if (!fallback) return;
  $("engine").value = engines.some((engine) => engine.id === prefs.engine) ? prefs.engine : fallback.id;
  $("whiteEngine").value = engines.some((engine) => engine.id === prefs.whiteEngine) ? prefs.whiteEngine : fallback.id;
  const second = engines.find((engine) => engine.id !== $("whiteEngine").value) || fallback;
  $("blackEngine").value = engines.some((engine) => engine.id === prefs.blackEngine) ? prefs.blackEngine : second.id;
}

function applyInitialMode() {
  document.querySelectorAll(".modes button").forEach((button) => button.classList.toggle("on", button.dataset.mode === prefs.mode));
  document.querySelectorAll(".color-btn").forEach((button) => button.classList.toggle("on", button.dataset.color === prefs.color));
  applyMode();
}

function ensureAudio() {
  if (!audioCtx) audioCtx = new AudioContext();
  if (audioCtx.state === "suspended") audioCtx.resume();
  return audioCtx;
}

function knock(capture) {
  if (!prefs.sound) return;
  const ctx = ensureAudio();
  const duration = capture ? 0.12 : 0.07;
  const buffer = ctx.createBuffer(1, Math.floor(ctx.sampleRate * duration), ctx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < data.length; i += 1) {
    const t = i / data.length;
    data[i] = (Math.random() * 2 - 1) * (1 - t) ** (capture ? 4 : 8);
  }
  const sourceNode = ctx.createBufferSource();
  sourceNode.buffer = buffer;
  const filter = ctx.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = capture ? 900 : 1600;
  const gain = ctx.createGain();
  gain.gain.value = capture ? 0.45 : 0.28;
  sourceNode.connect(filter);
  filter.connect(gain);
  gain.connect(ctx.destination);
  sourceNode.start();
}

function tone(freq, when, duration, gainValue) {
  const ctx = ensureAudio();
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.frequency.value = freq;
  osc.type = "sine";
  gain.gain.setValueAtTime(gainValue, ctx.currentTime + when);
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + when + duration);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(ctx.currentTime + when);
  osc.stop(ctx.currentTime + when + duration);
}

function playMove() { knock(false); }
function playCapture() { knock(true); }
function playCheck() { tone(740, 0, 0.08, 0.05); tone(880, 0.09, 0.1, 0.05); }
function playEnd(title) {
  if (title === "Draw") { tone(440, 0, 0.16, 0.05); tone(554, 0.05, 0.18, 0.04); return; }
  const win = title === "You won" || title === "White won";
  tone(win ? 523 : 392, 0, 0.14, 0.05);
  tone(win ? 659 : 330, 0.12, 0.16, 0.05);
  tone(win ? 784 : 262, 0.24, 0.22, 0.05);
}

async function boot() {
  $("miniWhite").innerHTML = pieceSvg("K");
  $("miniBlack").innerHTML = pieceSvg("k");
  bindSetup();
  bindBoard();
  applyInitialMode();
  renderBoard();
  renderPlayers();
  try {
    const data = await api("/api/engines");
    engines = data.engines;
    fillEngines();
    if (!state) renderPlayers();
  } catch (error) {
    toast(error.message);
  }
  const saved = sessionStorage.getItem(GAME_KEY);
  if (saved) {
    try {
      const existing = await api(`/api/games/${saved}`);
      if (existing && existing.id) {
        gameId = saved;
        connect(saved);
        return;
      }
    } catch (error) {
      sessionStorage.removeItem(GAME_KEY);
    }
  }
}

boot();
