// Builds the built-in standard ISL letter model: public/standard/isl-standard.bin
//
// Source data: "Indian Sign Language Dataset - MediaPipe Landmarks" by
// dwibonbhargabdeka on Kaggle, licence CC BY-SA 4.0.
// https://www.kaggle.com/datasets/dwibonbhargabdeka/isl-dataset-mediapipe-hand-landmarks
//
// The CSV has 126 wrist-relative landmark values per row (63 left hand, 63 right
// hand; all zeros when a hand is missing) and a label column for 23 still letters.
// This script keeps a few rows per letter, normalizes them the same way as
// src/features.js, and adds a left/right swapped copy so either hand works.
//
// Usage:
//   node scripts/build-standard-model.mjs <combined_train_dataset.csv> [out.bin]

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { STATIC_LETTERS } from '../src/letters.js';

const PER_LETTER = 60; // stored rows per letter (each gets a swapped twin)
const SEED = 7;
const VECTOR_SIZE = 128;

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const csvPath = process.argv[2];
const outPath = process.argv[3] || resolve(root, 'public/standard/isl-standard.bin');

if (!csvPath) {
  console.error('Give the path to combined_train_dataset.csv');
  process.exit(1);
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function handBlock(raw, slot) {
  const block = new Float32Array(63);
  let hasHand = false;
  for (let i = 0; i < 63; i++) {
    const v = raw[slot * 63 + i];
    if (v !== 0) hasHand = true;
    block[i] = v;
  }
  if (!hasHand) return null;

  let maxDist = 1e-6;
  for (let i = 0; i < 21; i++) {
    const d = Math.hypot(block[i * 3], block[i * 3 + 1], block[i * 3 + 2]);
    if (d > maxDist) maxDist = d;
  }
  for (let i = 0; i < 63; i++) block[i] /= maxDist;
  return block;
}

function toVector(raw, swap) {
  const vector = new Float32Array(VECTOR_SIZE);
  for (let slot = 0; slot < 2; slot++) {
    const block = handBlock(raw, slot);
    if (!block) continue;
    const target = swap ? 1 - slot : slot;
    vector.set(block, target * 64);
    vector[target * 64 + 63] = 1;
  }
  return vector;
}

const lines = readFileSync(csvPath, 'utf8').trim().split(/\r?\n/);
const header = lines[0].split(',');
if (header.length !== 127 || header[126] !== 'label') {
  console.error('Unexpected CSV columns. Expected 126 landmark columns and "label".');
  process.exit(1);
}

const rowsByLetter = new Map();
for (let i = 1; i < lines.length; i++) {
  const cols = lines[i].split(',');
  const label = cols[126];
  if (!rowsByLetter.has(label)) rowsByLetter.set(label, []);
  rowsByLetter.get(label).push(cols.slice(0, 126).map(Number));
}

const rand = mulberry32(SEED);
const vectors = [];
const letters = [];

for (const letter of STATIC_LETTERS) {
  const rows = rowsByLetter.get(letter) || [];
  if (rows.length < PER_LETTER) {
    console.error(`Letter ${letter} has only ${rows.length} rows.`);
    process.exit(1);
  }
  // Pick rows at random without repeats.
  const pool = rows.slice();
  const picked = [];
  for (let n = 0; n < PER_LETTER; n++) {
    const idx = Math.floor(rand() * pool.length);
    picked.push(pool.splice(idx, 1)[0]);
  }
  for (const raw of picked) {
    vectors.push(toVector(raw, false));
    vectors.push(toVector(raw, true));
  }
  letters.push({ letter, count: PER_LETTER * 2 });
}

const data = new Float32Array(vectors.length * VECTOR_SIZE);
for (let i = 0; i < vectors.length; i++) data.set(vectors[i], i * VECTOR_SIZE);

const meta = {
  version: 1,
  vectorSize: VECTOR_SIZE,
  k: 5,
  letters,
  source:
    'Indian Sign Language Dataset - MediaPipe Landmarks (Kaggle, dwibonbhargabdeka), CC BY-SA 4.0',
};
let headerText = JSON.stringify(meta);
while (Buffer.byteLength(headerText) % 4 !== 0) headerText += ' ';
const headerBytes = Buffer.from(headerText, 'utf8');

const out = Buffer.alloc(4 + headerBytes.length + data.byteLength);
out.writeUInt32LE(headerBytes.length, 0);
headerBytes.copy(out, 4);
Buffer.from(data.buffer).copy(out, 4 + headerBytes.length);

mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, out);
console.log(`Wrote ${outPath} (${(out.length / 1024).toFixed(0)} KB, ${vectors.length} samples)`);
