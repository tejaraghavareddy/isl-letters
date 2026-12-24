import './style.css';
import { createHandLandmarker } from './handTracker.js';
import { extractFeatures, handCountFrom, featureDistance, HAND_CONNECTIONS } from './features.js';
import { predict } from './classifier.js';
import { loadStandardModel } from './standardModel.js';
import { loadAllSamples, saveLetter, deleteLetter, clearAllSamples } from './store.js';
import { STATIC_LETTERS, MIN_SAMPLES, TARGET_SAMPLES } from './letters.js';

const HOLD_MS = 900;
const SPACE_MS = 2500;
const CAPTURE_MS = 110;
const BUFFER_MAX = 8;
const RELEASE_MS = 160;
const MAX_TEXT = 240;
const STILL_MS = 250;
const MOTION_THRESHOLD = 0.025;

const $ = (id) => document.getElementById(id);

const els = {
  stage: $('stage'), video: $('video'), overlay: $('overlay'), stageEmpty: $('stageEmpty'), handsBadge: $('handsBadge'),
  startBtn: $('startBtn'), stopBtn: $('stopBtn'), cameraMsg: $('cameraMsg'), statusPill: $('statusPill'), statusText: $('statusText'),
  tabRead: $('tabRead'), tabTeach: $('tabTeach'), readPanel: $('readPanel'), teachPanel: $('teachPanel'),
  srcStandard: $('srcStandard'), srcMine: $('srcMine'), sourceInfo: $('sourceInfo'), noModelNotice: $('noModelNotice'), goTeachBtn: $('goTeachBtn'),
  letterTile: $('letterTile'), currentLetter: $('currentLetter'), signStatus: $('signStatus'), holdFill: $('holdFill'), confidenceText: $('confidenceText'),
  wordText: $('wordText'), wordCount: $('wordCount'), spaceBtn: $('spaceBtn'), clearBtn: $('clearBtn'), copyBtn: $('copyBtn'),
  letterGrid: $('letterGrid'), teachLetter: $('teachLetter'), teachCount: $('teachCount'), teachFill: $('teachFill'),
  recordBtn: $('recordBtn'), deleteLetterBtn: $('deleteLetterBtn'), teachMsg: $('teachMsg'), modelSummary: $('modelSummary'),
  trainBtn: $('trainBtn'), clearAllBtn: $('clearAllBtn'),
};

const state = {
  tracker: null, stream: null, running: false, lastVideoTime: -1, tab: 'read',
  source: 'standard', standard: null, standardLoading: true, standardError: '',
  samples: new Map(), learned: [], selectedLetter: STATIC_LETTERS[0],
  recording: false, lastCaptureAt: 0, prevTeachFeatures: null, stillSince: 0, text: '',
  buffer: [], candidate: null, candidateSince: 0, locked: null, noHandSince: 0, spaceDone: false, lastHold: -1,
};

let stageW = 0, stageH = 0, dpr = 1;

init();

async function init() {
  try { state.samples = await loadAllSamples(); } catch (err) { console.warn('IndexedDB is not available.', err); }
  buildLetterGrid(); renderTeachMeta(); refreshLearned(); renderWord(); resetReadRuntime(); bindEvents(); resizeCanvas();
  window.addEventListener('resize', resizeCanvas); loadStandard();
}

async function loadStandard() {
  state.standardLoading = true; renderSourceUI();
  try { const model = await loadStandardModel(import.meta.env.BASE_URL); state.standard = model.samples; state.standardError = ''; }
  catch (err) { console.warn('Could not load the standard ISL signs.', err); state.standardError = 'Could not load the standard signs. Reload the page to try again.'; }
  state.standardLoading = false; renderSourceUI();
  if (state.tab === 'read') resetReadRuntime();
}

function bindEvents() {
  els.tabRead.addEventListener('click', () => setTab('read'));
  els.tabTeach.addEventListener('click', () => setTab('teach'));
  els.goTeachBtn.addEventListener('click', () => setTab('teach'));
  els.srcStandard.addEventListener('click', () => setSource('standard'));
  els.srcMine.addEventListener('click', () => setSource('mine'));
  els.startBtn.addEventListener('click', startCamera);
  els.stopBtn.addEventListener('click', stopCamera);
  els.clearBtn.addEventListener('click', () => { state.text = ''; renderWord(); });
  els.spaceBtn.addEventListener('click', () => appendText(' '));
  els.copyBtn.addEventListener('click', copyText);
  els.recordBtn.addEventListener('click', toggleRecord);
  els.deleteLetterBtn.addEventListener('click', removeSelectedLetter);
  els.trainBtn.addEventListener('click', trainModel);
  els.clearAllBtn.addEventListener('click', deleteAllSamples);
}

function setText(el, text) { if (el.textContent !== text) el.textContent = text; }
function setStatus(text, mode = '') { setText(els.statusText, text); els.statusPill.classList.toggle('on', mode === 'on'); els.statusPill.classList.toggle('loading', mode === 'loading'); }

function setTab(tab) {
  if (state.tab === tab) return;
  state.tab = tab; stopRecording();
  els.readPanel.hidden = tab !== 'read'; els.teachPanel.hidden = tab !== 'teach';
  els.tabRead.setAttribute('aria-selected', String(tab === 'read'));
  els.tabTeach.setAttribute('aria-selected', String(tab === 'teach'));
  if (tab === 'read') resetReadRuntime(); else renderTeachMeta();
}

function setSource(source) { if (state.source === source) return; state.source = source; renderSourceUI(); resetReadRuntime(); }

function renderSourceUI() {
  const isStandard = state.source === 'standard';
  els.srcStandard.setAttribute('aria-pressed', String(isStandard));
  els.srcMine.setAttribute('aria-pressed', String(!isStandard));
  els.srcStandard.classList.toggle('selected', isStandard);
  els.srcMine.classList.toggle('selected', !isStandard);
  let info;
  if (isStandard) {
    if (state.standard) info = 'Built-in signs for 23 still letters. H, J and Y need hand movement.';
    else if (state.standardError) info = state.standardError;
    else info = 'Loading standard signs…';
  } else {
    const ready = state.learned.length;
    info = ready > 0 ? `Your own signs: ${ready} of ${STATIC_LETTERS.length} letters ready.` : 'No own signs yet. Record a letter in Teach my signs first.';
  }
  setText(els.sourceInfo, info);
  els.noModelNotice.hidden = isStandard || state.learned.length > 0;
}

function emptySignStatus() {
  if (state.source === 'standard') {
    if (state.standard) return 'Show a standard ISL letter.';
    if (state.standardError) return state.standardError;
    return 'Loading standard signs…';
  }
  return state.learned.length ? 'Show one of your signs.' : 'No own signs yet. Record a letter in Teach my signs first.';
}

function activeSigns() {
  if (state.source === 'standard') return state.standard;
  if (state.learned.length === 0) return null;
  const map = new Map();
  for (const letter of state.learned) map.set(letter, state.samples.get(letter));
  return map;
}

async function startCamera() {
  if (state.running) return;
  els.startBtn.disabled = true;
  setText(els.cameraMsg, 'Loading hand tracker… (~15 MB the first time)');
  setStatus('Loading model…', 'loading');
  try {
    if (!state.tracker) state.tracker = await createHandLandmarker(import.meta.env.BASE_URL);
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    state.stream = stream; els.video.srcObject = stream; await els.video.play();
    state.running = true; state.lastVideoTime = -1; els.startBtn.disabled = false;
    els.stageEmpty.hidden = true; els.stopBtn.hidden = false; els.handsBadge.hidden = false;
    setText(els.handsBadge, 'No hands'); setText(els.cameraMsg, 'Keep your hand in the middle of the frame.'); setStatus('Camera on', 'on');
    resizeCanvas(); if (state.tab === 'teach') renderTeachMeta(); requestAnimationFrame(loop);
  } catch (err) {
    console.error(err); els.startBtn.disabled = false; setText(els.cameraMsg, cameraErrorText(err)); setStatus('Camera off');
  }
}

function cameraErrorText(err) {
  if (err?.name === 'NotAllowedError' || err?.name === 'SecurityError') return 'Camera permission was blocked. Allow camera access in the browser, then try again.';
  if (err?.name === 'NotFoundError' || err?.name === 'OverconstrainedError') return 'No camera was found on this device.';
  if (err?.name === 'NotReadableError') return 'The camera is busy in another app. Close that app, then try again.';
  return `Could not start the camera: ${err?.message || 'unknown error'}`;
}

function stopCamera() {
  stopRecording(); state.running = false;
  if (state.stream) { for (const track of state.stream.getTracks()) track.stop(); state.stream = null; }
  els.video.srcObject = null; els.stageEmpty.hidden = false; els.stopBtn.hidden = true; els.handsBadge.hidden = true;
  els.startBtn.disabled = false; clearOverlay(); setText(els.cameraMsg, 'For best results, keep your hand in the middle of the frame.');
  setStatus('Camera off'); resetReadRuntime(); renderTeachMeta();
}

function loop(now) {
  if (!state.running) return;
  const video = els.video;
  if (video.readyState >= 2 && video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime; let result = null;
    try { result = state.tracker.detectForVideo(video, now); } catch (err) { console.warn('Hand detection failed on this frame.', err); }
    if (result) {
      drawHands(result);
      const count = result.landmarks?.length ?? 0;
      setText(els.handsBadge, count === 0 ? 'No hands' : count === 1 ? '1 hand' : '2 hands');
      const features = extractFeatures(result);
      if (state.tab === 'read') onReadFrame(features, count, now); else onTeachFrame(features, count, now);
    }
  }
  requestAnimationFrame(loop);
}

function resizeCanvas() {
  const rect = els.stage.getBoundingClientRect();
  stageW = Math.max(1, rect.width); stageH = Math.max(1, rect.height);
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  els.overlay.width = Math.round(stageW * dpr); els.overlay.height = Math.round(stageH * dpr);
}

function clearOverlay() {
  const ctx = els.overlay.getContext('2d'); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, els.overlay.width, els.overlay.height);
}

function drawHands(result) {
  const ctx = els.overlay.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, stageW, stageH);
  const hands = result.landmarks ?? []; if (hands.length === 0) return;
  const vw = els.video.videoWidth || 1, vh = els.video.videoHeight || 1;
  const scale = Math.min(stageW / vw, stageH / vh), dw = vw * scale, dh = vh * scale;
  const ox = (stageW - dw) / 2, oy = (stageH - dh) / 2;
  const toPoint = (lm) => [ox + (1 - lm.x) * dw, oy + lm.y * dh];
  const lineWidth = Math.max(2, stageW / 300), dotRadius = Math.max(2.6, stageW / 170);
  for (const landmarks of hands) {
    ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) { const [x1, y1] = toPoint(landmarks[a]); const [x2, y2] = toPoint(landmarks[b]); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); }
    ctx.strokeStyle = 'rgba(15, 21, 19, 0.6)'; ctx.lineWidth = lineWidth + 3; ctx.stroke();
    ctx.strokeStyle = 'rgba(242, 200, 121, 0.95)'; ctx.lineWidth = lineWidth; ctx.stroke();
    for (const lm of landmarks) { const [x, y] = toPoint(lm); ctx.beginPath(); ctx.arc(x, y, dotRadius, 0, Math.PI * 2); ctx.fillStyle = '#f2c879'; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = 'rgba(15, 21, 19, 0.7)'; ctx.stroke(); }
  }
}

function resetReadRuntime() {
  state.buffer.length = 0; state.candidate = null; state.candidateSince = 0; state.locked = null;
  state.noHandSince = 0; state.spaceDone = false; state.lastHold = -1; els.holdFill.style.width = '0%';
  showSign('–', { progress: 0, conf: null, status: emptySignStatus(), unsure: false });
}

function showSign(letter, opts) {
  setText(els.currentLetter, letter || '–'); els.letterTile.classList.toggle('unsure', !!opts.unsure);
  setText(els.signStatus, opts.status);
  setText(els.confidenceText, opts.conf == null ? 'Confidence: –' : `Confidence: ${Math.round(opts.conf * 100)}%`);
}

function setHold(progress) { const pct = Math.round(Math.max(0, Math.min(1, progress)) * 100); if (pct !== state.lastHold) { state.lastHold = pct; els.holdFill.style.width = `${pct}%`; } }

function popTile() { els.letterTile.classList.remove('pop'); void els.letterTile.offsetWidth; els.letterTile.classList.add('pop'); setTimeout(() => els.letterTile.classList.remove('pop'), 200); }

function onReadFrame(features, handCount, now) {
  const signs = activeSigns();
  if (!signs) { showSign('–', { progress: 0, conf: null, status: emptySignStatus(), unsure: false }); setHold(0); return; }
  const hasHand = handCount > 0 && handCountFrom(features) > 0;
  if (!hasHand) {
    state.buffer.length = 0; if (!state.noHandSince) state.noHandSince = now;
    if (now - state.noHandSince > RELEASE_MS) { state.candidate = null; state.candidateSince = 0; state.locked = null; setHold(0); showSign('–', { progress: 0, conf: null, status: emptySignStatus(), unsure: false }); }
    if (!state.spaceDone && now - state.noHandSince >= SPACE_MS) { state.spaceDone = true; if (state.text && !state.text.endsWith(' ')) { appendText(' '); showSign('–', { progress: 0, conf: null, status: 'Space added.', unsure: false }); } }
    return;
  }
  state.noHandSince = 0; state.spaceDone = false;
  const pred = predict(signs, features); if (!pred) return;
  state.buffer.push({ label: pred.letter, conf: pred.confidence }); if (state.buffer.length > BUFFER_MAX) state.buffer.shift();
  const counts = new Map(); let bestLabel = null, bestCount = 0;
  for (const entry of state.buffer) { const c = (counts.get(entry.label) || 0) + 1; counts.set(entry.label, c); if (c > bestCount) { bestCount = c; bestLabel = entry.label; } }
  const needed = Math.max(3, Math.ceil(state.buffer.length * 0.6));
  const stable = state.buffer.length >= 3 && bestCount >= needed ? bestLabel : null;
  if (!stable) { state.candidate = null; state.candidateSince = 0; setHold(0); showSign(pred.letter, { progress: 0, conf: pred.confidence, status: 'Unsure — hold your hand steady…', unsure: true }); return; }
  const matching = state.buffer.filter((b) => b.label === stable);
  const conf = matching.reduce((sum, b) => sum + b.conf, 0) / matching.length;
  if (state.candidate !== stable) { state.candidate = stable; state.candidateSince = now; }
  const doneStatus = `Added ${stable}. Lower your hand, then make the next sign.`;
  if (state.locked === stable) { setHold(1); showSign(stable, { progress: 1, conf, status: doneStatus, unsure: false }); return; }
  const progress = Math.min(1, (now - state.candidateSince) / HOLD_MS);
  if (progress >= 1) { state.locked = stable; appendText(stable); setHold(1); popTile(); showSign(stable, { progress: 1, conf, status: doneStatus, unsure: false }); }
  else { setHold(progress); showSign(stable, { progress, conf, status: 'Hold steady…', unsure: false }); }
}

function appendText(ch) { if (ch === ' ' && (!state.text || state.text.endsWith(' '))) return; state.text += ch; if (state.text.length > MAX_TEXT) state.text = state.text.slice(-MAX_TEXT); renderWord(); }

function renderWord() {
  const hasText = state.text.length > 0;
  els.wordText.classList.toggle('placeholder', !hasText);
  setText(els.wordText, hasText ? state.text : 'Your letters will appear here…');
  setText(els.wordCount, hasText ? `${state.text.length} character${state.text.length === 1 ? '' : 's'}` : '');
}

async function copyText() {
  if (!state.text) { els.copyBtn.textContent = 'Add letters first'; setTimeout(() => (els.copyBtn.textContent = 'Copy text'), 1300); return; }
  let ok = false;
  try { await navigator.clipboard.writeText(state.text); ok = true; }
  catch {
    const area = document.createElement('textarea'); area.value = state.text; area.style.position = 'fixed'; area.style.opacity = '0'; document.body.appendChild(area); area.select();
    try { ok = document.execCommand('copy'); } catch { ok = false; } area.remove();
  }
  els.copyBtn.textContent = ok ? 'Copied ✓' : 'Copy failed'; setTimeout(() => (els.copyBtn.textContent = 'Copy text'), 1300);
}

function buildLetterGrid() {
  els.letterGrid.innerHTML = '';
  for (const letter of STATIC_LETTERS) {
    const chip = document.createElement('button'); chip.type = 'button'; chip.className = 'letter-chip'; chip.dataset.letter = letter; chip.setAttribute('aria-label', `Letter ${letter}`);
    const label = document.createElement('span'); label.className = 'chip-letter'; label.textContent = letter;
    const count = document.createElement('span'); count.className = 'chip-count'; count.dataset.count = letter; count.textContent = '0';
    chip.append(label, count); chip.addEventListener('click', () => selectLetter(letter)); els.letterGrid.appendChild(chip);
  }
}

function selectLetter(letter) { if (state.recording) stopRecording(); state.selectedLetter = letter; renderTeachMeta(); }

function updateRecordBtn() { els.recordBtn.textContent = state.recording ? 'Stop recording' : 'Record samples'; els.recordBtn.classList.toggle('recording', state.recording); els.recordBtn.setAttribute('aria-pressed', String(state.recording)); }

function stopRecording() { if (!state.recording) return; state.recording = false; state.prevTeachFeatures = null; state.stillSince = 0; updateRecordBtn(); }

function refreshLearned() {
  state.learned = STATIC_LETTERS.filter((letter) => (state.samples.get(letter)?.length || 0) >= MIN_SAMPLES);
  const summary = state.learned.length ? `${state.learned.join(', ')} — ${state.learned.length} of ${STATIC_LETTERS.length} letters ready.` : `No letters yet. Record at least ${MIN_SAMPLES} samples for a letter.`;
  setText(els.modelSummary, summary); renderSourceUI();
}

function renderTeachMeta() {
  const letter = state.selectedLetter; const count = state.samples.get(letter)?.length || 0;
  setText(els.teachLetter, letter); setText(els.teachCount, `${count} / ${TARGET_SAMPLES}`);
  els.teachFill.style.width = `${Math.min(100, (count / TARGET_SAMPLES) * 100)}%`;
  for (const chip of els.letterGrid.querySelectorAll('.letter-chip')) {
    const l = chip.dataset.letter; const c = state.samples.get(l)?.length || 0;
    chip.classList.toggle('selected', l === letter); chip.classList.toggle('ready', c >= MIN_SAMPLES);
    chip.setAttribute('aria-pressed', String(l === letter));
    const counter = chip.querySelector('.chip-count'); if (counter) counter.textContent = String(c);
  }
  let msg;
  if (state.recording) msg = 'Recording… hold the sign steady.';
  else if (!state.running) msg = 'Turn on the camera to record.';
  else if (count >= TARGET_SAMPLES) msg = 'This letter is full. Pick another letter, or delete samples to record again.';
  else if (count >= MIN_SAMPLES) msg = 'This letter is ready. Record more samples for better accuracy.';
  else msg = 'Press Record samples and hold the sign steady.';
  setText(els.teachMsg, msg);
}

async function toggleRecord() {
  if (state.recording) { stopRecording(); renderTeachMeta(); return; }
  if (!state.running) { await startCamera(); if (!state.running) return; }
  const letter = state.selectedLetter; const count = state.samples.get(letter)?.length || 0;
  if (count >= TARGET_SAMPLES) { setText(els.teachMsg, `Letter ${letter} already has ${TARGET_SAMPLES} samples. Delete its samples to record again.`); return; }
  state.recording = true; state.lastCaptureAt = 0; state.prevTeachFeatures = null; state.stillSince = 0; updateRecordBtn(); renderTeachMeta();
}

function onTeachFrame(features, handCount, now) {
  if (!state.recording) return;
  if (handCount === 0) { state.prevTeachFeatures = null; state.stillSince = 0; setText(els.teachMsg, 'No hand seen. Show the sign in the camera.'); return; }
  const moving = state.prevTeachFeatures !== null && featureDistance(state.prevTeachFeatures, features) > MOTION_THRESHOLD;
  state.prevTeachFeatures = features;
  if (moving || !state.stillSince) state.stillSince = now;
  if (moving) { setText(els.teachMsg, 'Hand is moving. Hold the sign still to record.'); return; }
  if (now - state.stillSince < STILL_MS) { setText(els.teachMsg, 'Hold steady…'); return; }
  const letter = state.selectedLetter; let arr = state.samples.get(letter); if (!arr) { arr = []; state.samples.set(letter, arr); }
  if (arr.length >= TARGET_SAMPLES) { stopRecording(); renderTeachMeta(); return; }
  if (now - state.lastCaptureAt < CAPTURE_MS) return;
  state.lastCaptureAt = now;
  arr.push(new Float32Array(features));
  saveLetter(letter, arr).catch((err) => { console.warn('Could not save samples.', err); setText(els.teachMsg, 'Could not save samples in this browser.'); });
  refreshLearned(); renderTeachMeta();
}

async function removeSelectedLetter() {
  const letter = state.selectedLetter; const count = state.samples.get(letter)?.length || 0;
  if (count === 0) { setText(els.teachMsg, `Letter ${letter} has no samples.`); return; }
  if (!window.confirm(`Delete ${count} samples for letter ${letter}?`)) return;
  stopRecording(); state.samples.delete(letter);
  try { await deleteLetter(letter); } catch (err) { console.warn('Could not delete samples.', err); }
  refreshLearned(); renderTeachMeta(); setText(els.teachMsg, `Samples for ${letter} deleted.`);
}

async function trainModel() {
  stopRecording(); refreshLearned();
  if (state.learned.length === 0) { renderTeachMeta(); setText(els.teachMsg, `Record at least ${MIN_SAMPLES} samples for one or more letters, then train.`); return; }
  renderTeachMeta(); setText(els.teachMsg, `Model ready for ${state.learned.length} letter${state.learned.length === 1 ? '' : 's'}. Open Translate, choose My signs, and try it.`);
}

async function deleteAllSamples() {
  if (state.samples.size === 0) { setText(els.teachMsg, 'There are no samples to delete.'); return; }
  if (!window.confirm('Delete all recorded samples? This cannot be undone.')) return;
  stopRecording();
  try { await clearAllSamples(); } catch (err) { console.warn('Could not clear samples.', err); }
  state.samples = new Map(); refreshLearned(); renderTeachMeta(); resetReadRuntime(); setText(els.teachMsg, 'All samples deleted.');
}
