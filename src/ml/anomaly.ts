import { computeQuantile } from './dataPipeline';
import { createRng } from './sampleData';
import type { IsolationForestModel, IsolationTreeNode, LOFModel } from './types';

/* ------------------------------------------------------------------
   Isolation Forest: s(x, n) = 2 ^ (-E(h(x)) / c(n))
   ------------------------------------------------------------------ */
const EULER_MASCHERONI = 0.5772156649;

function averagePathLength(n: number): number {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  return 2 * (Math.log(n - 1) + EULER_MASCHERONI) - (2 * (n - 1)) / n;
}

function buildIsolationTree(
  X: number[][],
  indices: number[],
  depth: number,
  maxDepth: number,
  rng: () => number
): IsolationTreeNode {
  const n = indices.length;
  if (depth >= maxDepth || n <= 1) {
    return { isLeaf: true, size: n };
  }

  const d = X[0].length;
  // Pick a random feature that has spread
  let splitFeature = -1;
  let minVal = 0;
  let maxVal = 0;

  for (let tries = 0; tries < Math.min(12, d * 2); tries++) {
    const f = Math.floor(rng() * d);
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = X[indices[i]][f];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (hi - lo > 1e-9) {
      splitFeature = f;
      minVal = lo;
      maxVal = hi;
      break;
    }
  }

  if (splitFeature === -1) {
    return { isLeaf: true, size: n };
  }

  const splitValue = minVal + rng() * (maxVal - minVal);
  const left: number[] = [];
  const right: number[] = [];

  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    if (X[idx][splitFeature] < splitValue) left.push(idx);
    else right.push(idx);
  }

  if (left.length === 0 || right.length === 0) {
    return { isLeaf: true, size: n };
  }

  return {
    isLeaf: false,
    size: n,
    splitFeature,
    splitValue,
    left: buildIsolationTree(X, left, depth + 1, maxDepth, rng),
    right: buildIsolationTree(X, right, depth + 1, maxDepth, rng),
  };
}

function pathLength(node: IsolationTreeNode, row: number[], depth: number): number {
  if (node.isLeaf) return depth + averagePathLength(node.size);
  const v = row[node.splitFeature ?? 0] ?? 0;
  if (v < (node.splitValue ?? 0) && node.left) {
    return pathLength(node.left, row, depth + 1);
  }
  if (node.right) {
    return pathLength(node.right, row, depth + 1);
  }
  return depth + averagePathLength(node.size);
}

export function trainIsolationForest(
  X: number[][],
  featureNames: string[],
  options?: { nEstimators?: number; sampleSize?: number; contamination?: number; seed?: number }
): IsolationForestModel {
  const n = X.length;
  const nEstimators = options?.nEstimators ?? 80;
  const sampleSize = Math.min(n, options?.sampleSize ?? 256);
  const contamination = Math.max(0.01, Math.min(0.4, options?.contamination ?? 0.08));
  const maxDepth = Math.max(1, Math.ceil(Math.log2(Math.max(2, sampleSize))));
  const rng = createRng(options?.seed ?? 707);

  const trees: IsolationTreeNode[] = [];
  for (let t = 0; t < nEstimators; t++) {
    const sampleIdx: number[] = [];
    for (let i = 0; i < sampleSize; i++) {
      sampleIdx.push(Math.floor(rng() * n));
    }
    trees.push(buildIsolationTree(X, sampleIdx, 0, maxDepth, rng));
  }

  const tempModel: IsolationForestModel = {
    trees,
    sampleSize,
    nEstimators,
    contamination,
    scoreThreshold: 0.6,
    featureNames,
    trainedAt: new Date().toISOString(),
  };

  const trainScores = scoreIsolationForest(tempModel, X);
  tempModel.scoreThreshold = computeQuantile(trainScores, 1 - contamination);

  return tempModel;
}

export function scoreIsolationForest(model: IsolationForestModel, X: number[][]): number[] {
  const c = Math.max(1e-6, averagePathLength(model.sampleSize));
  return X.map((row) => {
    let totalPath = 0;
    for (let t = 0; t < model.trees.length; t++) {
      totalPath += pathLength(model.trees[t], row, 0);
    }
    const meanPath = model.trees.length > 0 ? totalPath / model.trees.length : c;
    return Math.pow(2, -meanPath / c);
  });
}

/* ------------------------------------------------------------------
   Local Outlier Factor (LOF) — Novelty Detection Mode (novelty=True)
   Reference training set, k-distances, and LRDs are persisted so unseen
   transactions are scored strictly against the training neighborhood.
   ------------------------------------------------------------------ */
function euclidean(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = (a[i] ?? 0) - (b[i] ?? 0);
    sum += d * d;
  }
  return Math.sqrt(sum);
}

export function trainLOFNovelty(
  X: number[][],
  featureNames: string[],
  options?: { k?: number; contamination?: number; maxReference?: number }
): LOFModel {
  const maxRef = options?.maxReference ?? 450;
  const referencePoints =
    X.length <= maxRef
      ? X.map((r) => [...r])
      : X.filter((_, idx) => idx % Math.ceil(X.length / maxRef) === 0).slice(0, maxRef);

  const n = referencePoints.length;
  const k = Math.max(2, Math.min(options?.k ?? 15, n - 1));
  const contamination = Math.max(0.01, Math.min(0.4, options?.contamination ?? 0.08));

  // Pairwise distances among reference set
  const distMatrix: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const neighborLists: number[][] = new Array(n);
  const referenceKDist: number[] = new Array(n).fill(0);

  for (let i = 0; i < n; i++) {
    const pairs: { idx: number; d: number }[] = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const d = distMatrix[i][j] || euclidean(referencePoints[i], referencePoints[j]);
      distMatrix[i][j] = d;
      distMatrix[j][i] = d;
      pairs.push({ idx: j, d });
    }
    pairs.sort((a, b) => a.d - b.d);
    const knn = pairs.slice(0, k);
    neighborLists[i] = knn.map((p) => p.idx);
    referenceKDist[i] = knn[knn.length - 1]?.d ?? 1e-6;
  }

  // Local reachability density for each reference point
  const referenceLRD: number[] = new Array(n).fill(1);
  for (let i = 0; i < n; i++) {
    let reachSum = 0;
    const knn = neighborLists[i];
    for (let m = 0; m < knn.length; m++) {
      const nb = knn[m];
      reachSum += Math.max(referenceKDist[nb], distMatrix[i][nb]);
    }
    referenceLRD[i] = reachSum > 1e-9 ? knn.length / reachSum : 1e6;
  }

  // Compute training LOF scores to calibrate threshold at (1 - contamination) quantile
  const trainLof: number[] = new Array(n).fill(1);
  for (let i = 0; i < n; i++) {
    const knn = neighborLists[i];
    let ratioSum = 0;
    for (let m = 0; m < knn.length; m++) {
      ratioSum += referenceLRD[knn[m]] / Math.max(1e-9, referenceLRD[i]);
    }
    trainLof[i] = knn.length > 0 ? ratioSum / knn.length : 1;
  }

  const scoreThreshold = Math.max(1.05, computeQuantile(trainLof, 1 - contamination));

  return {
    referencePoints,
    referenceLRD,
    referenceKDist,
    k,
    contamination,
    scoreThreshold,
    novelty: true,
    featureNames,
    trainedAt: new Date().toISOString(),
  };
}

/**
 * Scores unseen (or existing) points against the stored LOF reference set
 * using novelty detection semantics. Never refits on incoming query points.
 */
export function scoreLOFNovelty(model: LOFModel, X: number[][]): number[] {
  const ref = model.referencePoints;
  const n = ref.length;
  const k = Math.max(1, Math.min(model.k, n));

  return X.map((point) => {
    const pairs: { idx: number; d: number }[] = [];
    for (let j = 0; j < n; j++) {
      const d = euclidean(point, ref[j]);
      // Skip exact self-match (distance ~0) so training points get honest LOF
      if (d > 1e-12) {
        pairs.push({ idx: j, d });
      }
    }
    if (pairs.length === 0) return 1.0;

    pairs.sort((a, b) => a.d - b.d);
    const knn = pairs.slice(0, Math.min(k, pairs.length));

    let reachSum = 0;
    for (let m = 0; m < knn.length; m++) {
      const nb = knn[m];
      reachSum += Math.max(model.referenceKDist[nb.idx] ?? 0, nb.d);
    }
    const lrdPoint = reachSum > 1e-9 ? knn.length / reachSum : 1e6;

    let ratioSum = 0;
    for (let m = 0; m < knn.length; m++) {
      const nb = knn[m];
      ratioSum += (model.referenceLRD[nb.idx] ?? 1) / Math.max(1e-9, lrdPoint);
    }
    const score = ratioSum / knn.length;
    return Number.isFinite(score) ? Math.min(20, Math.max(0.1, score)) : 1.0;
  });
}
