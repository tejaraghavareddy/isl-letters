// Loads the built-in standard ISL letter samples from public/standard/isl-standard.bin.
// The file holds a small JSON header, then 128-value Float32 feature vectors.
// See scripts/build-standard-model.mjs for how the file is made.

export async function loadStandardModel(baseUrl) {
  const url = `${baseUrl}standard/isl-standard.bin`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Standard model request failed: ${res.status}`);

  const buf = await res.arrayBuffer();
  if (buf.byteLength < 4) throw new Error('Standard model file is empty.');

  const headerLen = new DataView(buf).getUint32(0, true);
  const headerText = new TextDecoder().decode(new Uint8Array(buf, 4, headerLen));
  const meta = JSON.parse(headerText);
  const dataOffset = 4 + headerLen;
  const raw = buf.slice(dataOffset);
  if (raw.byteLength % 4 !== 0) throw new Error('Standard model data is damaged.');
  const floats = new Float32Array(raw);
  const size = meta.vectorSize;
  if (floats.length !== meta.letters.reduce((sum, l) => sum + l.count, 0) * size) {
    throw new Error('Standard model size does not match its header.');
  }

  const samples = new Map();
  let pos = 0;
  for (const { letter, count } of meta.letters) {
    const list = [];
    for (let i = 0; i < count; i++) {
      list.push(floats.slice(pos, pos + size));
      pos += size;
    }
    samples.set(letter, list);
  }

  return { samples, meta };
}
