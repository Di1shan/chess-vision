// Chess Vision for Meta Ray-Ban Display: runs on the glasses.
// Pinch (Enter): take a frame from the glasses camera and send it to the Mac, which reads the
// board and asks Stockfish. The Mac answers with a little JSON (moves as squares) and this app
// draws the board itself. Swipe left/right (arrow keys): the other suggestions and the threat.
// Swipe up: letters instead of chess symbols.
"use strict";

const API = "api/";            // relative: the page is served under its secret path
const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
const GLYPHS = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
// Colours for an additive display: black adds no light (see-through), so the board is kept dim
// and the pieces bright. The board's green and cream follow the real tournament board.
const C = { light: "#3A3A2E", dark: "#0E3B33", edge: "#2A6B5C",
            white: "#FFF8EC", black: "#FF9F43",
            from: "#5BD8FF", to: "rgba(98,224,138,0.32)", arrow: "#FFE066", arrowEnd: "#FFC233",
            threat: "#FF6B5B", threatEnd: "#FF3B3B", threatTo: "rgba(255,107,91,0.30)",
            put: "#5BD8FF", take: "#FF9F43", doubt: "#FFE066", coords: "#7FA89D" };
const CAMERA = { width: 720, height: 1280 };   // the glasses give a sharp 720×720 crop
const CROP_MARGIN = 0.18;                      // of the board's size, around the last board seen

const $ = (id) => document.getElementById(id);
let state = null;        // the Mac's latest answer (api/state)
let pageIndex = 0;       // which suggestion page is shown
let letters = false;
let stream = null;
let busy = false;
let lastQuad = null;     // the board's corners in the camera view, from the Mac's last reading
let lastDrawn = "";

const report = (what) => fetch(API + "log", { method: "POST", body: JSON.stringify(what) }).catch(() => {});

function setStatus(text, bad = false) {
  $("status").textContent = text;
  $("status").className = bad ? "bad" : "";
}

// -- drawing ---------------------------------------------------------------------------------

function squaresOf(boardFen) {
  const out = {};
  (boardFen || "").split("/").forEach((row, i) => {
    let file = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) { file += Number(ch); continue; }
      out["abcdefgh"[file] + (8 - i)] = ch;
      file += 1;
    }
  });
  return out;
}

// b: { board_fen, white_at_bottom, move ("e2e4"), arrow (colour), put[], take[], doubt[] }
function drawBoard(b) {
  const size = 600, margin = 26, cell = (size - 2 * margin) / 8;
  const whiteBottom = b.white_at_bottom !== false;
  const pieces = squaresOf(b.board_fen);
  const from = b.move ? b.move.slice(0, 2) : "", to = b.move ? b.move.slice(2, 4) : "";
  const pos = (sq) => {
    const f = "abcdefgh".indexOf(sq[0]), r = Number(sq[1]) - 1;
    return [margin + (whiteBottom ? f : 7 - f) * cell, margin + (whiteBottom ? 7 - r : r) * cell];
  };
  const centre = (sq) => { const [x, y] = pos(sq); return [x + cell / 2, y + cell / 2]; };
  const out = [];
  const outline = (sq, colour, dashed) => {
    const [x, y] = pos(sq);
    out.push(`<rect x="${x + 3}" y="${y + 3}" width="${cell - 6}" height="${cell - 6}" fill="none" ` +
             `stroke="${colour}" stroke-width="5"${dashed ? ' stroke-dasharray="9 6"' : ""}/>`);
  };
  const threat = b.arrow === C.threat;
  out.push(`<defs><filter id="glow" x="-30%" y="-30%" width="160%" height="160%">` +
           `<feGaussianBlur stdDeviation="2.2" result="b"/><feMerge><feMergeNode in="b"/>` +
           `<feMergeNode in="SourceGraphic"/></feMerge></filter></defs>`);
  out.push(`<rect x="${margin - 3}" y="${margin - 3}" width="${cell * 8 + 6}" height="${cell * 8 + 6}" ` +
           `fill="none" stroke="${C.edge}" stroke-width="2"/>`);
  for (let f = 0; f < 8; f++) for (let r = 0; r < 8; r++) {
    const [x, y] = pos("abcdefgh"[f] + (r + 1));
    out.push(`<rect x="${x}" y="${y}" width="${cell}" height="${cell}" fill="${(f + r) % 2 ? C.light : C.dark}"/>`);
  }
  if (to) {
    const [x, y] = pos(to);
    out.push(`<rect x="${x}" y="${y}" width="${cell}" height="${cell}" fill="${threat ? C.threatTo : C.to}"/>`);
  }
  for (const [sq, p] of Object.entries(pieces)) {
    const [x, y] = pos(sq);
    const isWhite = p === p.toUpperCase();
    const text = letters ? p.toUpperCase() : GLYPHS[p.toLowerCase()] + "\uFE0E";
    out.push(`<text x="${x + cell / 2}" y="${y + cell * 0.56}" text-anchor="middle" dominant-baseline="central" ` +
             `font-size="${cell * (letters ? 0.56 : 0.8)}" font-weight="${letters ? 700 : 400}" ` +
             `fill="${isWhite ? C.white : C.black}" filter="url(#glow)">${text}</text>`);
  }
  (b.put || []).forEach((sq) => outline(sq, C.put, false));
  (b.take || []).forEach((sq) => outline(sq, C.take, true));
  (b.doubt || []).forEach((sq) => outline(sq, C.doubt, true));
  if (from && to) {
    outline(from, C.from, false);
    const [x1, y1] = centre(from), [x2, y2] = centre(to);
    const len = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / len, uy = (y2 - y1) / len;
    const head = 26, ex = x2 - ux * head, ey = y2 - uy * head, px = -uy, py = ux;
    out.push(`<defs><linearGradient id="arrow" gradientUnits="userSpaceOnUse" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}">` +
             `<stop offset="0" stop-color="${threat ? C.threat : C.arrow}" stop-opacity="0.7"/>` +
             `<stop offset="1" stop-color="${threat ? C.threatEnd : C.arrowEnd}"/></linearGradient></defs>`);
    out.push(`<g filter="url(#glow)"><line x1="${x1 + ux * 12}" y1="${y1 + uy * 12}" x2="${ex}" y2="${ey}" ` +
             `stroke="url(#arrow)" stroke-width="10" stroke-linecap="round"/>` +
             `<polygon points="${x2},${y2} ${ex + px * head * 0.66},${ey + py * head * 0.66} ` +
             `${ex - px * head * 0.66},${ey - py * head * 0.66}" fill="${threat ? C.threatEnd : C.arrowEnd}"/></g>`);
  }
  const files = whiteBottom ? "abcdefgh" : "hgfedcba";
  for (let i = 0; i < 8; i++) {
    out.push(`<text x="${margin + (i + 0.5) * cell}" y="${size - 6}" text-anchor="middle" font-size="16" fill="${C.coords}">${files[i]}</text>`);
    out.push(`<text x="${margin / 2}" y="${margin + (i + 0.5) * cell + 6}" text-anchor="middle" font-size="16" fill="${C.coords}">${whiteBottom ? 8 - i : i + 1}</text>`);
  }
  $("board").innerHTML = out.join("");
}

function show() {
  const s = state || { mode: "offline", message: "Connecting to the Mac…" };
  let head = { label: "", san: "Chess Vision", score: "" };
  let board = { board_fen: START, white_at_bottom: true };
  let note = "";
  if (s.mode === "offline") {
    note = s.message;
  } else if (s.mode === "training") {
    const t = s.training;
    head = { label: `${t.side === "white" ? "White's" : "Black's"} side`, san: `Arrangement ${t.n}/${t.goal}`, score: "" };
    board = { board_fen: t.board_fen, white_at_bottom: s.white_at_bottom, put: t.put, take: t.take };
    note = "Blue: put a piece · orange: take away · then pinch";
  } else if (s.mode === "pickup") {
    const p = s.pickup;
    head = { label: "Picking up", san: `${p.turn === "black" ? "Black" : "White"} to move`, score: "" };
    board = { board_fen: p.board_fen, white_at_bottom: s.white_at_bottom, doubt: p.unsure };
    note = p.unsure.length ? `Unsure: ${p.unsure.join(" ")} · check on the Mac or pinch again`
                           : "Check it on the Mac, or pinch again";
  } else if (s.pages && s.pages.length) {
    pageIndex = Math.min(pageIndex, s.pages.length - 1);
    const p = s.pages[pageIndex];
    const threat = p.key === "threat";
    head = { label: s.pages.length > 1 ? p.label : (threat ? "Threat" : ""), san: p.san, score: p.score };
    board = { board_fen: p.board_fen, white_at_bottom: s.white_at_bottom, move: p.move,
              arrow: threat ? C.threat : C.arrow };
    note = p.description;
  } else {
    board = { board_fen: s.board_fen || START, white_at_bottom: s.white_at_bottom };
    head.san = s.status === "waiting" ? "Opponent's move" : s.paused ? "Paused" : "Chess Vision";
    note = s.message || "Pinch to read the board";
  }
  const key = JSON.stringify([head, note, board, letters]);
  if (key === lastDrawn) return;   // redraw only when something changed
  lastDrawn = key;
  $("label").textContent = head.label;
  $("san").textContent = head.san;
  $("score").textContent = head.score;
  $("note").textContent = note;
  drawBoard(board);
}

async function refresh() {
  try {
    const res = await fetch(API + "state", { cache: "no-store" });
    const next = await res.json();
    if (state && next.id !== state.id) pageIndex = 0;   // a new answer: back to the best move
    state = next;
  } catch (e) {
    state = { mode: "offline", message: "Can't reach the Mac (" + e.message + ")" };
  }
  show();
}

// -- camera and frames ------------------------------------------------------------------------

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: CAMERA.width }, height: { ideal: CAMERA.height } }, audio: false });
  const video = $("video");
  video.srcObject = stream;
  await video.play();
  await new Promise((done) => setTimeout(done, 400));   // let exposure settle on the first frame
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
}

function cropBox(quad, w, h) {
  const xs = quad.map((p) => p[0]), ys = quad.map((p) => p[1]);
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  const m = Math.max(40, CROP_MARGIN * span);
  const x = Math.max(0, Math.floor(Math.min(...xs) - m)), y = Math.max(0, Math.floor(Math.min(...ys) - m));
  const x2 = Math.min(w, Math.ceil(Math.max(...xs) + m)), y2 = Math.min(h, Math.ceil(Math.max(...ys) + m));
  return { x, y, w: x2 - x, h: y2 - y, fw: w, fh: h };
}

function encode(source, box) {
  const canvas = $("canvas");
  canvas.width = box.w;
  canvas.height = box.h;
  canvas.getContext("2d").drawImage(source, box.x, box.y, box.w, box.h, 0, 0, box.w, box.h);
  return new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.9));
}

async function post(blob, box) {
  const headers = { "Content-Type": "image/jpeg" };
  if (box.w < box.fw || box.h < box.fh) headers["X-Crop"] = `${box.x},${box.y},${box.w},${box.h},${box.fw},${box.fh}`;
  const res = await fetch(API + "frame", { method: "POST", body: blob, headers });
  return res.json();
}

async function pinch() {
  if (busy) return;
  busy = true;
  const t0 = performance.now();
  try {
    if (!stream) {
      setStatus("Starting the camera…");
      try {
        await startCamera();
      } catch (e) {
        stopCamera();
        setStatus(`Camera not available: ${e.name}: ${e.message}`, true);
        report({ step: "camera failed", name: e.name, message: e.message });
        return;
      }
    }
    const video = $("video");
    const full = document.createElement("canvas");   // this moment's frame, kept for a resend
    full.width = video.videoWidth;
    full.height = video.videoHeight;
    full.getContext("2d").drawImage(video, 0, 0);
    const whole = { x: 0, y: 0, w: full.width, h: full.height, fw: full.width, fh: full.height };
    let box = lastQuad ? cropBox(lastQuad, full.width, full.height) : whole;
    setStatus("Reading the board…");
    let blob = await encode(full, box);
    const t1 = performance.now();
    let kb = Math.round(blob.size / 1024);
    let answer = await post(blob, box);
    if (answer.retry_whole) {                         // the board moved out of the crop
      box = whole;
      blob = await encode(full, box);
      kb += Math.round(blob.size / 1024);
      answer = await post(blob, box);
    }
    lastQuad = answer.quad || null;
    if (answer.state) {
      if (!state || answer.state.id !== state.id) pageIndex = 0;
      state = answer.state;
      show();
    }
    const ms = Math.round(performance.now() - t0);
    setStatus(answer.ok ? `Read in ${(ms / 1000).toFixed(1)} s` : (answer.message || "Couldn't read the board"), !answer.ok);
    report({ step: "frame", ok: !!answer.ok, kb, size: `${box.w}x${box.h}`, grab_ms: Math.round(t1 - t0),
             total_ms: ms, mac_ms: answer.mac_ms, message: answer.message || "" });
  } catch (e) {
    setStatus("Sending failed: " + e.message, true);
    report({ step: "send failed", message: e.message });
  } finally {
    busy = false;
  }
}

// -- input ------------------------------------------------------------------------------------

document.addEventListener("keydown", (event) => {
  const pages = (state && state.mode === "game" && state.pages) || [];
  if (event.key === "Enter") {                       // pinch
    event.preventDefault();
    pinch();
  } else if (event.key === "ArrowRight" || event.key === "ArrowLeft") {   // swipe: other suggestions
    event.preventDefault();
    if (pages.length > 1) {
      pageIndex = (pageIndex + (event.key === "ArrowRight" ? 1 : pages.length - 1)) % pages.length;
      show();
    }
  } else if (event.key === "ArrowUp") {              // letters instead of chess symbols
    event.preventDefault();
    letters = !letters;
    show();
  }
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopCamera();                 // Meta: stop capture when the app is hidden
  else refresh();
});

show();
refresh();
setInterval(() => { if (!busy && !document.hidden) refresh(); }, 2000);
