import './style.css';
import { createHandLandmarker } from './handTracker.js';
import {
  extractFeatures,
  handCountFrom,
  featureDistance,
  HAND_CONNECTIONS,
} from './features.js';
import { predict } from './classifier.js';
import {
  loadAllSamples,
  saveSign,
  deleteSign,
  clearAllSamples,
} from './store.js';

const MIN_SAMPLES = 10;
const TARGET_SAMPLES = 30;
const HOLD_MS = 900; // keep a stable sign this long to add its meaning
const SPACE_MS = 2500; // hand down this long to add a space
const CAPTURE_MS = 110; // time between saved samples
const BUFFER_MAX = 8; // frames used for smoothing
const RELEASE_MS = 160; // ignore short hand-tracking gaps
const MAX_TEXT = 240;
const STILL_MS = 250; // hand must stay still this long before saving a sample
const MOTION_THRESHOLD = 0.025; // frame-to-frame change above this counts as motion

const $ = (id) => document.getElementById(id);

const els = {
  stage: $('stage'),
  video: $('video'),
  overlay: $('overlay'),
  stageEmpty: $('stageEmpty'),
  handsBadge: $('handsBadge'),
  startBtn: $('startBtn'),
  stopBtn: $('stopBtn'),
  cameraMsg: $('cameraMsg'),
  statusPill: $('statusPill'),
  statusText: $('statusText'),

  tabRead: $('tabRead'),
  tabTeach: $('tabTeach'),
  readPanel: $('readPanel'),
  teachPanel: $('teachPanel'),

  sourceInfo: $('sourceInfo'),
  noModelNotice: $('noModelNotice'),
  goTeachBtn: $('goTeachBtn'),
  letterTile: $('letterTile'),
  currentLetter: $('currentLetter'),
  signStatus: $('signStatus'),
  holdFill: $('holdFill'),
  confidenceText: $('confidenceText'),
  wordText: $('wordText'),
  wordCount: $('wordCount'),
  spaceBtn: $('spaceBtn'),
  clearBtn: $('clearBtn'),
  copyBtn: $('copyBtn'),

  newSignInput: $('newSignInput'),
  addSignBtn: $('addSignBtn'),
  signList: $('signList'),
  teachLetter: $('teachLetter'),
  teachCount: $('teachCount'),
  teachFill: $('teachFill'),
  recordBtn: $('recordBtn'),
  deleteSignBtn: $('deleteSignBtn'),
  teachMsg: $('teachMsg'),
  modelSummary: $('modelSummary'),
  trainBtn: $('trainBtn'),
  clearAllBtn: $('clearAllBtn'),
};

const state = {
  tracker: null,
  stream: null,
  running: false,
  lastVideoTime: -1,
  tab: 'read',
  samples: new Map(), // meaning -> Float32Array[]
  learned: [], // meanings with at least MIN_SAMPLES samples
  selectedSign: null,
  recording: false,
  lastCaptureAt: 0,
  prevTeachFeatures: null,
  stillSince: 0,
  text: '',
  // Read-mode runtime
  buffer: [],
  candidate: null,
  candidateSince: 0,
  locked: null,
  noHandSince: 0,
  spaceDone: false,
  lastHold: -1,
};

// Canvas geometry in CSS pixels
let stageW = 0;
let stageH = 0;
let dpr = 1;

init();

async function init() {
  try {
    state.samples = await loadAllSamples();
  } catch (err) {
    console.warn('IndexedDB is not available.', err);
  }
  buildSignList();
  renderTeachMeta();
  refreshLearned();
  renderWord();
  resetReadRuntime();
  bindEvents();
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);
}

function bindEvents() {
  els.tabRead.addEventListener('click', () => setTab('read'));
  els.tabTeach.addEventListener('click', () => setTab('teach'));
  els.goTeachBtn.addEventListener('click', () => setTab('teach'));

  els.startBtn.addEventListener('click', startCamera);
  els.stopBtn.addEventListener('click', stopCamera);

  els.clearBtn.addEventListener('click', () => {
    state.text = '';
    renderWord();
  });
  els.spaceBtn.addEventListener('click', () => appendText(' '));
  els.copyBtn.addEventListener('click', copyText);

  els.addSignBtn.addEventListener('click', addSign);
  els.newSignInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') addSign();
  });
  els.recordBtn.addEventListener('click', toggleRecord);
  els.deleteSignBtn.addEventListener('click', removeSelectedSign);
  els.trainBtn.addEventListener('click', refreshModel);
  els.clearAllBtn.addEventListener('click', deleteAllSamples);
}

/* ---------- Small DOM helpers ---------- */

function setText(el, text) {
  if (el.textContent !== text) el.textContent = text;
}

function setStatus(text, mode = '') {
  setText(els.statusText, text);
  els.statusPill.classList.toggle('on', mode === 'on');
  els.statusPill.classList.toggle('loading', mode === 'loading');
}

/* ---------- Tabs ---------- */

function setTab(tab) {
  if (state.tab === tab) return;
  state.tab = tab;
  stopRecording();
  els.readPanel.hidden = tab !== 'read';
  els.teachPanel.hidden = tab !== 'teach';
  els.tabRead.setAttribute('aria-selected', String(tab === 'read'));
  els.tabTeach.setAttribute('aria-selected', String(tab === 'teach'));
  if (tab === 'read') {
    resetReadRuntime();
  } else {
    renderTeachMeta();
    buildSignList();
  }
}

/* ---------- Readiness (no signs yet notice) ---------- */

function renderReadiness() {
  const ready = state.learned.length;
  if (ready > 0) {
    setText(els.sourceInfo, `Your signs: ${ready} ready.`);
  } else if (state.samples.size > 0) {
    setText(els.sourceInfo, 'No sign is ready yet. Record at least 10 samples for a sign.');
  } else {
    setText(els.sourceInfo, 'No signs yet. Teach a sign first.');
  }
  els.noModelNotice.hidden = ready > 0;
}

function emptySignStatus() {
  return state.learned.length
    ? 'Show one of your signs.'
    : 'No signs yet. Teach a sign first.';
}

function activeSigns() {
  if (state.learned.length === 0) return null;
  const map = new Map();
  for (const meaning of state.learned) map.set(meaning, state.samples.get(meaning));
  return map;
}

/* ---------- Camera and hand tracking ---------- */

async function startCamera() {
  if (state.running) return;
  els.startBtn.disabled = true;
  setText(els.cameraMsg, 'Loading hand tracker… (~15 MB the first time)');
  setStatus('Loading model…', 'loading');

  try {
    if (!state.tracker) {
      state.tracker = await createHandLandmarker(import.meta.env.BASE_URL);
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    state.stream = stream;
    els.video.srcObject = stream;
    await els.video.play();

    state.running = true;
    state.lastVideoTime = -1;
    els.startBtn.disabled = false;
    els.stageEmpty.hidden = true;
    els.stopBtn.hidden = false;
    els.handsBadge.hidden = false;
    setText(els.handsBadge, 'No hands');
    setText(els.cameraMsg, 'Keep your hand in the middle of the frame.');
    setStatus('Camera on', 'on');

    resizeCanvas();
    if (state.tab === 'teach') renderTeachMeta();
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    els.startBtn.disabled = false;
    setText(els.cameraMsg, cameraErrorText(err));
    setStatus('Camera off');
  }
}

function cameraErrorText(err) {
  if (err?.name === 'NotAllowedError' || err?.name === 'SecurityError') {
    return 'Camera permission was blocked. Allow camera access in the browser, then try again.';
  }
  if (err?.name === 'NotFoundError' || err?.name === 'OverconstrainedError') {
    return 'No camera was found on this device.';
  }
  if (err?.name === 'NotReadableError') {
    return 'The camera is busy in another app. Close that app, then try again.';
  }
  return `Could not start the camera: ${err?.message || 'unknown error'}`;
}

function stopCamera() {
  stopRecording();
  state.running = false;
  if (state.stream) {
    for (const track of state.stream.getTracks()) track.stop();
    state.stream = null;
  }
  els.video.srcObject = null;
  els.stageEmpty.hidden = false;
  els.stopBtn.hidden = true;
  els.handsBadge.hidden = true;
  els.startBtn.disabled = false;
  clearOverlay();
  setText(els.cameraMsg, 'For best results, keep your hand in the middle of the frame.');
  setStatus('Camera off');
  resetReadRuntime();
  renderTeachMeta();
}

function loop(now) {
  if (!state.running) return;
  const video = els.video;

  if (video.readyState >= 2 && video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime;
    let result = null;
    try {
      result = state.tracker.detectForVideo(video, now);
    } catch (err) {
      console.warn('Hand detection failed on this frame.', err);
    }

    if (result) {
      drawHands(result);
      const count = result.landmarks?.length ?? 0;
      setText(els.handsBadge, count === 0 ? 'No hands' : count === 1 ? '1 hand' : '2 hands');
      const features = extractFeatures(result);
      if (state.tab === 'read') onReadFrame(features, count, now);
      else onTeachFrame(features, count, now);
    }
  }

  requestAnimationFrame(loop);
}

/* ---------- Drawing ---------- */

function resizeCanvas() {
  const rect = els.stage.getBoundingClientRect();
  stageW = Math.max(1, rect.width);
  stageH = Math.max(1, rect.height);
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  els.overlay.width = Math.round(stageW * dpr);
  els.overlay.height = Math.round(stageH * dpr);
}

function clearOverlay() {
  const ctx = els.overlay.getContext('2d');
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, els.overlay.width, els.overlay.height);
}

function drawHands(result) {
  const ctx = els.overlay.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, stageW, stageH);

  const hands = result.landmarks ?? [];
  if (hands.length === 0) return;

  const vw = els.video.videoWidth || 1;
  const vh = els.video.videoHeight || 1;
  const scale = Math.min(stageW / vw, stageH / vh);
  const dw = vw * scale;
  const dh = vh * scale;
  const ox = (stageW - dw) / 2;
  const oy = (stageH - dh) / 2;
  const toPoint = (lm) => [ox + (1 - lm.x) * dw, oy + lm.y * dh];

  const lineWidth = Math.max(2, stageW / 300);
  const dotRadius = Math.max(2.6, stageW / 170);

  for (const landmarks of hands) {
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      const [x1, y1] = toPoint(landmarks[a]);
      const [x2, y2] = toPoint(landmarks[b]);
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
    }
    ctx.strokeStyle = 'rgba(15, 21, 19, 0.6)';
    ctx.lineWidth = lineWidth + 3;
    ctx.stroke();
    ctx.strokeStyle = 'rgba(242, 200, 121, 0.95)';
    ctx.lineWidth = lineWidth;
    ctx.stroke();

    for (const lm of landmarks) {
      const [x, y] = toPoint(lm);
      ctx.beginPath();
      ctx.arc(x, y, dotRadius, 0, Math.PI * 2);
      ctx.fillStyle = '#f2c879';
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = 'rgba(15, 21, 19, 0.7)';
      ctx.stroke();
    }
  }
}

/* ---------- Read mode ---------- */

function tileFontSize(text) {
  if (text.length <= 3) return '78px';
  if (text.length <= 6) return '32px';
  if (text.length <= 12) return '20px';
  return '14px';
}

function resetReadRuntime() {
  state.buffer.length = 0;
  state.candidate = null;
  state.candidateSince = 0;
  state.locked = null;
  state.noHandSince = 0;
  state.spaceDone = false;
  state.lastHold = -1;
  els.holdFill.style.width = '0%';
  showSign('–', {
    progress: 0,
    conf: null,
    status: emptySignStatus(),
    unsure: false,
  });
}

function showSign(sign, opts) {
  setText(els.currentLetter, sign || '–');
  els.letterTile.style.fontSize = tileFontSize(sign || '–');
  els.letterTile.classList.toggle('unsure', !!opts.unsure);
  setText(els.signStatus, opts.status);
  setText(
    els.confidenceText,
    opts.conf == null ? 'Confidence: –' : `Confidence: ${Math.round(opts.conf * 100)}%`,
  );
}

function setHold(progress) {
  const pct = Math.round(Math.max(0, Math.min(1, progress)) * 100);
  if (pct !== state.lastHold) {
    state.lastHold = pct;
    els.holdFill.style.width = `${pct}%`;
  }
}

function popTile() {
  els.letterTile.classList.remove('pop');
  void els.letterTile.offsetWidth;
  els.letterTile.classList.add('pop');
  setTimeout(() => els.letterTile.classList.remove('pop'), 200);
}

function onReadFrame(features, handCount, now) {
  const signs = activeSigns();
  if (!signs) {
    showSign('–', {
      progress: 0,
      conf: null,
      status: emptySignStatus(),
      unsure: false,
    });
    setHold(0);
    return;
  }

  const hasHand = handCount > 0 && handCountFrom(features) > 0;

  if (!hasHand) {
    state.buffer.length = 0;
    if (!state.noHandSince) state.noHandSince = now;

    if (now - state.noHandSince > RELEASE_MS) {
      state.candidate = null;
      state.candidateSince = 0;
      state.locked = null;
      setHold(0);
      showSign('–', { progress: 0, conf: null, status: emptySignStatus(), unsure: false });
    }

    if (!state.spaceDone && now - state.noHandSince >= SPACE_MS) {
      state.spaceDone = true;
      if (state.text && !state.text.endsWith(' ')) {
        appendText(' ');
        showSign('–', { progress: 0, conf: null, status: 'Space added.', unsure: false });
      }
    }
    return;
  }

  state.noHandSince = 0;
  state.spaceDone = false;

  const pred = predict(signs, features);
  if (!pred) return;

  state.buffer.push({ label: pred.letter, conf: pred.confidence });
  if (state.buffer.length > BUFFER_MAX) state.buffer.shift();

  const counts = new Map();
  let bestLabel = null;
  let bestCount = 0;
  for (const entry of state.buffer) {
    const c = (counts.get(entry.label) || 0) + 1;
    counts.set(entry.label, c);
    if (c > bestCount) {
      bestCount = c;
      bestLabel = entry.label;
    }
  }

  const needed = Math.max(3, Math.ceil(state.buffer.length * 0.6));
  const stable = state.buffer.length >= 3 && bestCount >= needed ? bestLabel : null;

  if (!stable) {
    state.candidate = null;
    state.candidateSince = 0;
    setHold(0);
    showSign(pred.letter, {
      progress: 0,
      conf: pred.confidence,
      status: 'Unsure — hold your hand steady…',
      unsure: true,
    });
    return;
  }

  const matching = state.buffer.filter((b) => b.label === stable);
  const conf = matching.reduce((sum, b) => sum + b.conf, 0) / matching.length;

  if (state.candidate !== stable) {
    state.candidate = stable;
    state.candidateSince = now;
  }

  const doneStatus = `Added ${stable}. Lower your hand, then make the next sign.`;

  if (state.locked === stable) {
    setHold(1);
    showSign(stable, { progress: 1, conf, status: doneStatus, unsure: false });
    return;
  }

  const progress = Math.min(1, (now - state.candidateSince) / HOLD_MS);
  if (progress >= 1) {
    state.locked = stable;
    appendText(stable);
    setHold(1);
    popTile();
    showSign(stable, { progress: 1, conf, status: doneStatus, unsure: false });
  } else {
    setHold(progress);
    showSign(stable, { progress, conf, status: 'Hold steady…', unsure: false });
  }
}

/* ---------- Word builder ---------- */

function appendText(ch) {
  if (ch === ' ' && (!state.text || state.text.endsWith(' '))) return;
  state.text += ch;
  if (state.text.length > MAX_TEXT) state.text = state.text.slice(-MAX_TEXT);
  renderWord();
}

function renderWord() {
  const hasText = state.text.length > 0;
  els.wordText.classList.toggle('placeholder', !hasText);
  setText(els.wordText, hasText ? state.text : 'Your signs will appear here…');
  setText(
    els.wordCount,
    hasText ? `${state.text.length} character${state.text.length === 1 ? '' : 's'}` : '',
  );
}

async function copyText() {
  if (!state.text) {
    els.copyBtn.textContent = 'Add signs first';
    setTimeout(() => (els.copyBtn.textContent = 'Copy text'), 1300);
    return;
  }
  let ok = false;
  try {
    await navigator.clipboard.writeText(state.text);
    ok = true;
  } catch {
    const area = document.createElement('textarea');
    area.value = state.text;
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    try {
      ok = document.execCommand('copy');
    } catch {
      ok = false;
    }
    area.remove();
  }
  els.copyBtn.textContent = ok ? 'Copied ✓' : 'Copy failed';
  setTimeout(() => (els.copyBtn.textContent = 'Copy text'), 1300);
}

/* ---------- Teach mode ---------- */

function buildSignList() {
  els.signList.innerHTML = '';
  const meanings = [...state.samples.keys()].sort((a, b) =>
    a.localeCompare(b),
  );
  if (meanings.length === 0) {
    const note = document.createElement('p');
    note.className = 'sub';
    note.textContent = 'No signs yet. Type a meaning above and add a sign.';
    els.signList.appendChild(note);
    return;
  }
  for (const meaning of meanings) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'sign-chip';
    chip.dataset.meaning = meaning;
    chip.setAttribute('aria-label', `Sign ${meaning}`);

    const label = document.createElement('span');
    label.className = 'chip-label';
    label.textContent = meaning;

    const count = document.createElement('span');
    count.className = 'chip-count';
    count.dataset.count = meaning;
    const c = state.samples.get(meaning)?.length || 0;
    count.textContent = String(c);

    chip.append(label, count);
    chip.addEventListener('click', () => selectSign(meaning));
    els.signList.appendChild(chip);
  }
}

function selectSign(meaning) {
  if (state.recording) stopRecording();
  state.selectedSign = meaning;
  renderTeachMeta();
}

function updateRecordBtn() {
  els.recordBtn.textContent = state.recording ? 'Stop recording' : 'Record samples';
  els.recordBtn.classList.toggle('recording', state.recording);
  els.recordBtn.setAttribute('aria-pressed', String(state.recording));
}

function stopRecording() {
  if (!state.recording) return;
  state.recording = false;
  state.prevTeachFeatures = null;
  state.stillSince = 0;
  updateRecordBtn();
}

function refreshLearned() {
  state.learned = [...state.samples.keys()].filter(
    (meaning) => (state.samples.get(meaning)?.length || 0) >= MIN_SAMPLES,
  );
  const summary = state.learned.length
    ? `${state.learned.join(', ')} — ${state.learned.length} sign${state.learned.length === 1 ? '' : 's'} ready.`
    : `No signs ready yet. Record at least ${MIN_SAMPLES} samples for a sign.`;
  setText(els.modelSummary, summary);
  renderReadiness();
}

function renderTeachMeta() {
  const meaning = state.selectedSign;
  const count = meaning ? state.samples.get(meaning)?.length || 0 : 0;

  const tileText = meaning || '–';
  setText(els.teachLetter, tileText);
  els.teachLetter.style.fontSize = tileFontSize(tileText);
  setText(els.teachCount, `${count} / ${TARGET_SAMPLES}`);
  els.teachFill.style.width = `${Math.min(100, (count / TARGET_SAMPLES) * 100)}%`;

  for (const chip of els.signList.querySelectorAll('.sign-chip')) {
    const m = chip.dataset.meaning;
    const c = state.samples.get(m)?.length || 0;
    chip.classList.toggle('selected', m === meaning);
    chip.classList.toggle('ready', c >= MIN_SAMPLES);
    chip.setAttribute('aria-pressed', String(m === meaning));
    const counter = chip.querySelector('.chip-count');
    if (counter) counter.textContent = String(c);
  }

  let msg;
  if (!meaning) {
    msg = 'Add a sign above, then select it to record.';
  } else if (state.recording) {
    msg = 'Recording… hold the sign steady.';
  } else if (!state.running) {
    msg = 'Turn on the camera to record.';
  } else if (count >= TARGET_SAMPLES) {
    msg = 'This sign is full. Delete samples to record again.';
  } else if (count >= MIN_SAMPLES) {
    msg = 'This sign is ready. Record more samples for better accuracy.';
  } else {
    msg = 'Press Record samples and hold the sign steady.';
  }
  setText(els.teachMsg, msg);
}

async function addSign() {
  const meaning = els.newSignInput.value.trim();
  if (!meaning) {
    setText(els.teachMsg, 'Type a meaning for the sign first.');
    return;
  }
  if (state.samples.has(meaning)) {
    setText(els.teachMsg, `Sign "${meaning}" already exists.`);
    selectSign(meaning);
    renderTeachMeta();
    return;
  }
  state.samples.set(meaning, []);
  try {
    await saveSign(meaning, []);
  } catch (err) {
    console.warn('Could not save sign.', err);
    setText(els.teachMsg, 'Could not save the sign in this browser.');
    return;
  }
  els.newSignInput.value = '';
  buildSignList();
  selectSign(meaning);
  refreshLearned();
  renderTeachMeta();
  setText(els.teachMsg, `Sign "${meaning}" added. Press Record samples.`);
}

async function toggleRecord() {
  if (state.recording) {
    stopRecording();
    renderTeachMeta();
    return;
  }

  if (!state.selectedSign) {
    setText(els.teachMsg, 'Add and select a sign first.');
    return;
  }

  if (!state.running) {
    await startCamera();
    if (!state.running) return;
  }

  const meaning = state.selectedSign;
  const count = state.samples.get(meaning)?.length || 0;
  if (count >= TARGET_SAMPLES) {
    setText(
      els.teachMsg,
      `Sign "${meaning}" already has ${TARGET_SAMPLES} samples. Delete its samples to record again.`,
    );
    return;
  }

  state.recording = true;
  state.lastCaptureAt = 0;
  state.prevTeachFeatures = null;
  state.stillSince = 0;
  updateRecordBtn();
  renderTeachMeta();
}

function onTeachFrame(features, handCount, now) {
  if (!state.recording) return;

  if (handCount === 0) {
    state.prevTeachFeatures = null;
    state.stillSince = 0;
    setText(els.teachMsg, 'No hand seen. Show the sign in the camera.');
    return;
  }

  const moving =
    state.prevTeachFeatures !== null &&
    featureDistance(state.prevTeachFeatures, features) > MOTION_THRESHOLD;
  state.prevTeachFeatures = features;
  if (moving || !state.stillSince) state.stillSince = now;
  if (moving) {
    setText(els.teachMsg, 'Hand is moving. Hold the sign still to record.');
    return;
  }
  if (now - state.stillSince < STILL_MS) {
    setText(els.teachMsg, 'Hold steady…');
    return;
  }

  const meaning = state.selectedSign;
  if (!meaning) {
    stopRecording();
    renderTeachMeta();
    return;
  }
  let arr = state.samples.get(meaning);
  if (!arr) {
    arr = [];
    state.samples.set(meaning, arr);
  }

  if (arr.length >= TARGET_SAMPLES) {
    stopRecording();
    renderTeachMeta();
    return;
  }

  if (now - state.lastCaptureAt < CAPTURE_MS) return;
  state.lastCaptureAt = now;

  arr.push(new Float32Array(features));
  saveSign(meaning, arr).catch((err) => {
    console.warn('Could not save samples.', err);
    setText(els.teachMsg, 'Could not save samples in this browser.');
  });

  refreshLearned();
  renderTeachMeta();
  buildSignList();
}

async function removeSelectedSign() {
  const meaning = state.selectedSign;
  if (!meaning) {
    setText(els.teachMsg, 'Select a sign first.');
    return;
  }
  const count = state.samples.get(meaning)?.length || 0;
  if (count === 0 && state.samples.has(meaning)) {
    // allow deleting empty sign without confirm? still confirm
  }
  if (!window.confirm(`Delete sign "${meaning}" and its ${count} samples?`)) return;

  stopRecording();
  state.samples.delete(meaning);
  try {
    await deleteSign(meaning);
  } catch (err) {
    console.warn('Could not delete samples.', err);
  }
  if (state.selectedSign === meaning) state.selectedSign = null;
  buildSignList();
  refreshLearned();
  renderTeachMeta();
  resetReadRuntime();
  setText(els.teachMsg, `Sign "${meaning}" deleted.`);
}

function refreshModel() {
  stopRecording();
  refreshLearned();
  buildSignList();
  renderTeachMeta();
  if (state.learned.length === 0) {
    setText(
      els.teachMsg,
      `Record at least ${MIN_SAMPLES} samples for one or more signs, then refresh.`,
    );
    return;
  }
  setText(
    els.teachMsg,
    `Model ready for ${state.learned.length} sign${state.learned.length === 1 ? '' : 's'}. Open Translate and try it.`,
  );
}

async function deleteAllSamples() {
  if (state.samples.size === 0) {
    setText(els.teachMsg, 'There are no samples to delete.');
    return;
  }
  if (!window.confirm('Delete all recorded signs and samples? This cannot be undone.')) return;

  stopRecording();
  try {
    await clearAllSamples();
  } catch (err) {
    console.warn('Could not clear samples.', err);
  }
  state.samples = new Map();
  state.selectedSign = null;
  buildSignList();
  refreshLearned();
  renderTeachMeta();
  resetReadRuntime();
  setText(els.teachMsg, 'All samples deleted.');
}
