// Live face recognition client.
// Sends one 640x480 JPEG frame at a time over /ws/recognize and draws the
// boxes the C++ server sends back. Manages people through /api/people.
"use strict";

const WIDTH = 640;
const HEIGHT = 480;
const JPEG_QUALITY = 0.7;
// If the server hasn't answered a frame in this long, it is overloaded or the
// link is stuck: reconnect (dropping whatever the old socket had queued)
// instead of sending more frames on top.
const REPLY_TIMEOUT_MS = 5000;
const MAX_NAME_CHARS = 64;
const RECONNECT_DELAYS_MS = [500, 1000, 2000, 4000];
const MAX_SNAPSHOTS = 5;
const KNOWN_COLOR = "#22c55e";
const UNKNOWN_COLOR = "#f59e0b";

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const grab = Object.assign(document.createElement("canvas"), { width: WIDTH, height: HEIGHT });
const grabCtx = grab.getContext("2d");

const connEl = document.getElementById("conn");
const fpsEl = document.getElementById("fps");

// ---------------------------------------------------------------- camera

async function startCamera() {
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { width: WIDTH, height: HEIGHT },
      audio: false,
    });
    await video.play();
    return true;
  } catch (err) {
    console.error(err);
    document.getElementById("camera-error").hidden = false;
    return false;
  }
}

// Covered-lens check: a covered or blocked camera gives a frame that is
// almost black, or almost one flat colour. Shown after ~1.5 s of that, hidden
// as soon as the picture comes back.
const COVER_CHECK_MS = 500;
const COVER_CHECKS_TO_WARN = 3;
const probe = Object.assign(document.createElement("canvas"), { width: 32, height: 24 });
const probeCtx = probe.getContext("2d", { willReadFrequently: true });
const coveredEl = document.getElementById("camera-covered");
let darkChecks = 0;

function frameLooksCovered() {
  probeCtx.drawImage(video, 0, 0, probe.width, probe.height);
  const px = probeCtx.getImageData(0, 0, probe.width, probe.height).data;
  let sum = 0;
  let sumSq = 0;
  const n = px.length / 4;
  for (let i = 0; i < px.length; i += 4) {
    const luma = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
    sum += luma;
    sumSq += luma * luma;
  }
  const mean = sum / n;
  const spread = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
  return (mean < 35 && spread < 15) || spread < 4;
}

function checkCovered() {
  if (video.readyState < 2) return;  // no frame yet
  darkChecks = frameLooksCovered() ? darkChecks + 1 : 0;
  coveredEl.hidden = darkChecks < COVER_CHECKS_TO_WARN;
}
setInterval(checkCovered, COVER_CHECK_MS);

// Crops the centre 4:3 area of whatever the camera delivers (many give 16:9
// even when asked for 640x480), matching the CSS object-fit: cover view, so
// the boxes the server returns line up with what is on screen.
function captureBlob() {
  const vw = video.videoWidth || WIDTH;
  const vh = video.videoHeight || HEIGHT;
  const scale = Math.min(vw / WIDTH, vh / HEIGHT);
  const sw = WIDTH * scale;
  const sh = HEIGHT * scale;
  grabCtx.drawImage(video, (vw - sw) / 2, (vh - sh) / 2, sw, sh, 0, 0, WIDTH, HEIGHT);
  return new Promise((resolve) => grab.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
}

// ---------------------------------------------------------------- frame loop

let socket = null;
let reconnectAttempt = 0;
let nextFrameId = 1;
let pending = null; // { id, timer }
let roundTrips = [];

function setConnection(text, ok) {
  connEl.textContent = text;
  connEl.className = "pill " + (ok ? "ok" : "bad");
}

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${scheme}://${location.host}/ws/recognize`);
  ws.binaryType = "arraybuffer";
  socket = ws;
  // Every handler checks it still belongs to the current socket: events from a
  // replaced socket can arrive late and must not reset the live connection.
  const current = () => ws === socket;

  ws.onopen = () => {
    if (!current()) return;
    reconnectAttempt = 0;
    setConnection("Connected", true);
    sendFrame();
  };

  ws.onmessage = (event) => {
    if (!current()) return;
    const reply = JSON.parse(event.data);
    if (!pending || reply.frame_id !== pending.id) return; // stale reply after a timeout
    clearTimeout(pending.timer);
    pending = null;
    countRoundTrip();
    if (reply.faces) drawFaces(reply.faces);
    sendFrame();
  };

  ws.onclose = () => {
    if (!current()) return;
    socket = null;
    if (pending) clearTimeout(pending.timer);
    pending = null;
    roundTrips = [];
    fpsEl.textContent = "0.0 fps";
    ctx.clearRect(0, 0, WIDTH, HEIGHT);
    setConnection("Reconnecting…", false);
    const delay = RECONNECT_DELAYS_MS[Math.min(reconnectAttempt, RECONNECT_DELAYS_MS.length - 1)];
    reconnectAttempt++;
    setTimeout(connect, delay);
  };
}

async function sendFrame() {
  const ws = socket;
  if (!ws || ws.readyState !== WebSocket.OPEN || pending) return;
  const id = nextFrameId++ >>> 0;
  // Reserve the slot before the async capture so only one frame is ever in flight.
  pending = { id, timer: setTimeout(onReplyTimeout, REPLY_TIMEOUT_MS) };
  const blob = await captureBlob();
  if (!pending || pending.id !== id || ws !== socket || ws.readyState !== WebSocket.OPEN) return;
  const jpeg = new Uint8Array(await blob.arrayBuffer());
  const msg = new Uint8Array(4 + jpeg.length);
  new DataView(msg.buffer).setUint32(0, id, true); // little-endian frame_id
  msg.set(jpeg, 4);
  ws.send(msg.buffer);
}

function onReplyTimeout() {
  pending = null;
  if (socket) socket.close();  // onclose clears the overlay and reconnects
}

function countRoundTrip() {
  const now = performance.now();
  roundTrips.push(now);
  roundTrips = roundTrips.filter((t) => now - t <= 1000);
  fpsEl.textContent = `${roundTrips.length.toFixed(1)} fps`;
}

// ---------------------------------------------------------------- drawing

function drawFaces(faces) {
  ctx.clearRect(0, 0, WIDTH, HEIGHT);
  ctx.lineWidth = 3;
  ctx.font = "16px system-ui, sans-serif";
  ctx.textBaseline = "bottom";
  for (const f of faces) {
    const known = f.name !== "Unknown";
    const color = known ? KNOWN_COLOR : UNKNOWN_COLOR;
    // The video is shown mirrored, so mirror the box to match.
    const x = WIDTH - f.x - f.w;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, f.y, f.w, f.h);

    const label = `${f.name} ${f.score.toFixed(2)}`;
    const textW = ctx.measureText(label).width + 8;
    const labelY = Math.max(f.y, 22);
    ctx.fillStyle = color;
    ctx.fillRect(x - 1.5, labelY - 22, textW, 22);
    ctx.fillStyle = "#0f172a";
    ctx.fillText(label, x + 3, labelY - 3);
  }
}

// ---------------------------------------------------------------- people panel

const peopleEl = document.getElementById("people");
const peopleEmptyEl = document.getElementById("people-empty");

async function refreshPeople() {
  const res = await fetch("/api/people");
  const people = await res.json();
  peopleEl.replaceChildren(
    ...people.map((p) => {
      const li = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = p.name;
      const samples = document.createElement("span");
      samples.className = "samples";
      samples.textContent = `${p.samples} photos`;
      name.append(samples);
      const del = document.createElement("button");
      del.className = "danger";
      del.textContent = "Delete";
      del.onclick = async () => {
        if (!confirm(`Delete ${p.name}?`)) return;
        await fetch(`/api/people/${p.id}`, { method: "DELETE" });
        refreshPeople();
      };
      li.append(name, del);
      return li;
    })
  );
  peopleEmptyEl.hidden = people.length > 0;
}

// Photos chosen for the person being added: { blob, url }
let photos = [];
const thumbsEl = document.getElementById("thumbs");
const addErrorEl = document.getElementById("add-error");

function renderThumbs() {
  thumbsEl.replaceChildren(
    ...photos.map((photo, i) => {
      const wrap = document.createElement("div");
      wrap.className = "thumb";
      const img = document.createElement("img");
      img.src = photo.url;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.title = "Remove";
      remove.onclick = () => {
        URL.revokeObjectURL(photo.url);
        photos.splice(i, 1);
        renderThumbs();
      };
      wrap.append(img, remove);
      return wrap;
    })
  );
  document.getElementById("snap").disabled = photos.length >= MAX_SNAPSHOTS;
}

function addPhoto(blob) {
  photos.push({ blob, url: URL.createObjectURL(blob) });
  renderThumbs();
}

function showAddError(text) {
  addErrorEl.textContent = text;
  addErrorEl.hidden = !text;
}

document.getElementById("snap").onclick = async () => {
  if (photos.length < MAX_SNAPSHOTS) addPhoto(await captureBlob());
};

document.getElementById("files").onchange = (event) => {
  for (const file of event.target.files) addPhoto(file);
  event.target.value = "";
};

document.getElementById("add-form").onsubmit = async (event) => {
  event.preventDefault();
  showAddError("");
  const name = document.getElementById("name").value.trim();
  if (!name) return showAddError("Enter a name.");
  if ([...name].length > MAX_NAME_CHARS) {
    return showAddError("Name is too long. Please shorten it to 64 characters or fewer.");
  }
  if (photos.length < 3 || photos.length > 10) return showAddError("Add 3 to 10 photos.");

  const form = new FormData();
  form.append("name", name);
  photos.forEach((p, i) => form.append("images", p.blob, `photo${i + 1}.jpg`));

  const save = document.getElementById("save");
  save.disabled = true;
  try {
    const res = await fetch("/api/people", { method: "POST", body: form });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      const which = Number.isInteger(body.image_index) ? `Photo ${body.image_index + 1}: ` : "";
      return showAddError(which + (body.error || `Server error ${res.status}`));
    }
    photos.forEach((p) => URL.revokeObjectURL(p.url));
    photos = [];
    renderThumbs();
    document.getElementById("name").value = "";
    document.getElementById("add").open = false;
    refreshPeople();
  } catch (err) {
    showAddError("Could not reach the server.");
  } finally {
    save.disabled = false;
  }
};

// ---------------------------------------------------------------- start

(async () => {
  refreshPeople().catch(console.error);
  if (await startCamera()) connect();
})();
