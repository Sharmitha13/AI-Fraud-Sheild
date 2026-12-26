import { createRng } from './sampleData';

export interface SmoteResult {
  X: number[][];
  y: number[];
  syntheticCount: number;
  applied: boolean;
  message: string;
}

function squaredDistance(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

/**
 * Genuine Synthetic Minority Over-sampling Technique (SMOTE).
 * MUST be invoked strictly on the training fold to prevent data leakage.
 */
export function applySMOTE(
  X: number[][],
  y: number[],
  kNeighbors = 5,
  seed = 42,
  targetRatio = 1.0
): SmoteResult {
  const minorityIndices: number[] = [];
  const majorityIndices: number[] = [];

  for (let i = 0; i < y.length; i++) {
    if (y[i] === 1) minorityIndices.push(i);
    else majorityIndices.push(i);
  }

  if (minorityIndices.length === 0 || majorityIndices.length === 0) {
    return {
      X,
      y,
      syntheticCount: 0,
      applied: false,
      message: 'SMOTE skipped: training fold does not contain both classes.',
    };
  }

  // Handle the rare case where label 1 is actually the majority
  const isPosMinority = minorityIndices.length < majorityIndices.length;
  const minIdx = isPosMinority ? minorityIndices : majorityIndices;
  const majIdx = isPosMinority ? majorityIndices : minorityIndices;
  const minLabel = isPosMinority ? 1 : 0;

  if (minIdx.length < 2) {
    return {
      X,
      y,
      syntheticCount: 0,
      applied: false,
      message: 'SMOTE skipped: fewer than 2 minority samples in training fold.',
    };
  }

  const desiredMinority = Math.floor(majIdx.length * targetRatio);
  const toGenerate = Math.max(0, desiredMinority - minIdx.length);

  if (toGenerate === 0) {
    return {
      X,
      y,
      syntheticCount: 0,
      applied: false,
      message: 'Classes are already balanced; no synthetic samples needed.',
    };
  }

  const effectiveK = Math.max(1, Math.min(kNeighbors, minIdx.length - 1));
  const minSamples = minIdx.map((i) => X[i]);
  const nMin = minSamples.length;
  const dim = X[0].length;

  // Precompute k-nearest neighbors within minority class only
  const neighborTable: number[][] = new Array(nMin);
  for (let i = 0; i < nMin; i++) {
    const dists: { idx: number; dist: number }[] = [];
    for (let j = 0; j < nMin; j++) {
      if (i === j) continue;
      dists.push({ idx: j, dist: squaredDistance(minSamples[i], minSamples[j]) });
    }
    dists.sort((a, b) => a.dist - b.dist);
    neighborTable[i] = dists.slice(0, effectiveK).map((d) => d.idx);
  }

  const rng = createRng(seed);
  const outX = X.map((row) => [...row]);
  const outY = [...y];

  for (let g = 0; g < toGenerate; g++) {
    const baseLocalIdx = Math.floor(rng() * nMin);
    const neighbors = neighborTable[baseLocalIdx];
    const chosenNeighborIdx = neighbors[Math.floor(rng() * neighbors.length)];
    const baseVec = minSamples[baseLocalIdx];
    const neighborVec = minSamples[chosenNeighborIdx];
    const alpha = rng();

    const synthetic = new Array<number>(dim);
    for (let d = 0; d < dim; d++) {
      synthetic[d] = baseVec[d] + alpha * (neighborVec[d] - baseVec[d]);
    }
    outX.push(synthetic);
    outY.push(minLabel);
  }

  return {
    X: outX,
    y: outY,
    syntheticCount: toGenerate,
    applied: true,
    message: `SMOTE generated ${toGenerate} synthetic minority sample(s) using k=${effectiveK} neighbors.`,
  };
}
