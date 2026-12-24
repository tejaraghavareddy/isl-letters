// Small nearest-neighbor classifier. It compares live hand features with the
// samples saved in Teach mode. No training step is needed; "Train model" just
// checks that enough samples exist.

const EPS = 1e-3;

function distanceSq(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

/**
 * @param {Map<string, Float32Array[]>} samplesByLetter
 * @param {Float32Array} query
 * @param {number} k
 * @returns {{letter: string, confidence: number, votes: number, total: number} | null}
 */
export function predict(samplesByLetter, query, k = 5) {
  const nearest = [];
  let total = 0;

  for (const [letter, samples] of samplesByLetter) {
    if (!samples || samples.length === 0) continue;
    for (const sample of samples) {
      if (sample.length !== query.length) continue;
      const dist = distanceSq(query, sample);
      total++;
      if (nearest.length < k) {
        nearest.push({ dist, letter });
        nearest.sort((a, b) => a.dist - b.dist);
      } else if (dist < nearest[nearest.length - 1].dist) {
        nearest[nearest.length - 1] = { dist, letter };
        nearest.sort((a, b) => a.dist - b.dist);
      }
    }
  }

  if (total === 0) return null;

  const scores = new Map();
  for (const n of nearest) {
    const weight = 1 / (Math.sqrt(n.dist) + EPS);
    scores.set(n.letter, (scores.get(n.letter) || 0) + weight);
  }

  let bestLetter = nearest[0].letter;
  let bestScore = -1;
  for (const [letter, score] of scores) {
    if (score > bestScore) {
      bestScore = score;
      bestLetter = letter;
    }
  }
  const votes = nearest.filter((n) => n.letter === bestLetter).length;

  return {
    letter: bestLetter,
    confidence: votes / nearest.length,
    votes,
    total,
  };
}
