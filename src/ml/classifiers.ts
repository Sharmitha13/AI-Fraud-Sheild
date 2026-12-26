import { createRng } from './sampleData';
import type {
  ClassifierArtifact,
  GradientBoostingModel,
  LogisticRegressionModel,
  RandomForestModel,
  TreeNode,
} from './types';

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/** Deterministic Fisher-Yates shuffle */
function shuffleIndices(indices: number[], rng: () => number): number[] {
  const arr = [...indices];
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/** Stratified train-test split preserving fraud prevalence */
export function stratifiedTrainTestSplit(
  y: number[],
  testSize: number,
  seed: number
): { trainIndices: number[]; testIndices: number[] } {
  const rng = createRng(seed);
  const pos: number[] = [];
  const neg: number[] = [];

  for (let i = 0; i < y.length; i++) {
    if (y[i] === 1) pos.push(i);
    else neg.push(i);
  }

  const posShuffled = shuffleIndices(pos, rng);
  const negShuffled = shuffleIndices(neg, rng);

  const posTestCount = Math.max(1, Math.min(pos.length - 1, Math.round(pos.length * testSize)));
  const negTestCount = Math.max(1, Math.min(neg.length - 1, Math.round(neg.length * testSize)));

  const testIndices = [
    ...posShuffled.slice(0, posTestCount),
    ...negShuffled.slice(0, negTestCount),
  ];
  const trainIndices = [
    ...posShuffled.slice(posTestCount),
    ...negShuffled.slice(negTestCount),
  ];

  return {
    trainIndices: shuffleIndices(trainIndices, rng),
    testIndices: shuffleIndices(testIndices, rng),
  };
}

/** Stratified k-fold index generator */
export function stratifiedKFoldIndices(
  y: number[],
  folds: number,
  seed: number
): { train: number[]; val: number[] }[] {
  const rng = createRng(seed);
  const pos = shuffleIndices(
    y.map((lbl, idx) => (lbl === 1 ? idx : -1)).filter((v) => v >= 0),
    rng
  );
  const neg = shuffleIndices(
    y.map((lbl, idx) => (lbl === 0 ? idx : -1)).filter((v) => v >= 0),
    rng
  );

  const effectiveFolds = Math.max(2, Math.min(folds, Math.min(pos.length, neg.length)));
  const buckets: number[][] = Array.from({ length: effectiveFolds }, () => []);

  pos.forEach((idx, i) => buckets[i % effectiveFolds].push(idx));
  neg.forEach((idx, i) => buckets[i % effectiveFolds].push(idx));

  const splits: { train: number[]; val: number[] }[] = [];
  for (let f = 0; f < effectiveFolds; f++) {
    const val = buckets[f];
    const train: number[] = [];
    for (let k = 0; k < effectiveFolds; k++) {
      if (k !== f) train.push(...buckets[k]);
    }
    splits.push({ train, val });
  }
  return splits;
}

/* ------------------------------------------------------------------
   1. Logistic Regression (L2-regularized batch gradient descent)
   ------------------------------------------------------------------ */
export function trainLogisticRegression(
  X: number[][],
  y: number[],
  options?: { learningRate?: number; l2Lambda?: number; iterations?: number }
): LogisticRegressionModel {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const learningRate = options?.learningRate ?? 0.25;
  const l2Lambda = options?.l2Lambda ?? 0.08;
  const iterations = options?.iterations ?? 280;

  const weights = new Array<number>(d).fill(0);
  let bias = 0;

  // Mild inverse-frequency class weights if dataset is still imbalanced
  const posCount = y.reduce((a, b) => a + (b === 1 ? 1 : 0), 0);
  const negCount = n - posCount;
  const posWeight = posCount > 0 ? Math.min(6, n / (2 * posCount)) : 1;
  const negWeight = negCount > 0 ? Math.min(6, n / (2 * negCount)) : 1;

  for (let iter = 0; iter < iterations; iter++) {
    const gradW = new Array<number>(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const row = X[i];
      for (let j = 0; j < d; j++) {
        z += weights[j] * row[j];
      }
      const p = sigmoid(z);
      const w = y[i] === 1 ? posWeight : negWeight;
      const err = (p - y[i]) * w;
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * row[j];
      }
    }

    const lr = learningRate / (1 + 0.002 * iter);
    bias -= (lr * gradB) / Math.max(1, n);
    for (let j = 0; j < d; j++) {
      weights[j] -= lr * (gradW[j] / Math.max(1, n) + (l2Lambda * weights[j]) / Math.max(1, n));
    }
  }

  return {
    type: 'logistic_regression',
    weights,
    bias,
    learningRate,
    l2Lambda,
    iterations,
  };
}

export function predictLogisticProba(model: LogisticRegressionModel, X: number[][]): number[] {
  return X.map((row) => {
    let z = model.bias;
    for (let j = 0; j < model.weights.length; j++) {
      z += model.weights[j] * (row[j] ?? 0);
    }
    return sigmoid(z);
  });
}

/* ------------------------------------------------------------------
   2. Random Forest Classifier (Bagged Gini Decision Trees)
   ------------------------------------------------------------------ */
function giniImpurity(pos: number, total: number): number {
  if (total === 0) return 0;
  const p = pos / total;
  return 2 * p * (1 - p);
}

function buildClassificationTree(
  X: number[][],
  y: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesSplit: number,
  mtry: number,
  featureImportanceAcc: number[],
  rng: () => number
): TreeNode {
  const n = indices.length;
  let pos = 0;
  for (let i = 0; i < n; i++) pos += y[indices[i]];
  const prob = n > 0 ? pos / n : 0;

  if (depth >= maxDepth || n < minSamplesSplit || pos === 0 || pos === n) {
    return { isLeaf: true, value: prob };
  }

  const d = X[0].length;
  const allFeats = Array.from({ length: d }, (_, i) => i);
  const featSubset = shuffleIndices(allFeats, rng).slice(0, Math.max(1, Math.min(mtry, d)));

  const parentGini = giniImpurity(pos, n);
  let bestGain = 1e-7;
  let bestFeat = -1;
  let bestThresh = 0;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  for (const f of featSubset) {
    // Candidate thresholds from quantile subsampling for speed & accuracy
    const vals = indices.map((idx) => X[idx][f]).sort((a, b) => a - b);
    const minVal = vals[0];
    const maxVal = vals[vals.length - 1];
    if (maxVal - minVal < 1e-9) continue;

    const numCandidates = Math.min(10, vals.length - 1);
    const thresholds = new Set<number>();
    for (let c = 1; c <= numCandidates; c++) {
      const qIdx = Math.floor((c / (numCandidates + 1)) * (vals.length - 1));
      const t = 0.5 * (vals[qIdx] + vals[Math.min(vals.length - 1, qIdx + 1)]);
      thresholds.add(t);
    }

    for (const t of thresholds) {
      let leftCount = 0;
      let leftPos = 0;
      for (let i = 0; i < n; i++) {
        const idx = indices[i];
        if (X[idx][f] <= t) {
          leftCount++;
          leftPos += y[idx];
        }
      }
      const rightCount = n - leftCount;
      if (leftCount === 0 || rightCount === 0) continue;

      const rightPos = pos - leftPos;
      const weightedGini =
        (leftCount / n) * giniImpurity(leftPos, leftCount) +
        (rightCount / n) * giniImpurity(rightPos, rightCount);
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = f;
        bestThresh = t;
      }
    }
  }

  if (bestFeat === -1) {
    return { isLeaf: true, value: prob };
  }

  bestLeft = [];
  bestRight = [];
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    if (X[idx][bestFeat] <= bestThresh) bestLeft.push(idx);
    else bestRight.push(idx);
  }

  featureImportanceAcc[bestFeat] += bestGain * n;

  return {
    isLeaf: false,
    value: prob,
    featureIndex: bestFeat,
    threshold: bestThresh,
    left: buildClassificationTree(
      X,
      y,
      bestLeft,
      depth + 1,
      maxDepth,
      minSamplesSplit,
      mtry,
      featureImportanceAcc,
      rng
    ),
    right: buildClassificationTree(
      X,
      y,
      bestRight,
      depth + 1,
      maxDepth,
      minSamplesSplit,
      mtry,
      featureImportanceAcc,
      rng
    ),
  };
}

function traverseTree(node: TreeNode, row: number[]): number {
  let curr = node;
  while (!curr.isLeaf) {
    const val = row[curr.featureIndex ?? 0] ?? 0;
    curr = val <= (curr.threshold ?? 0) ? (curr.left ?? curr) : (curr.right ?? curr);
    if (!curr.left && !curr.right && !curr.isLeaf) break;
  }
  return curr.value;
}

export function trainRandomForest(
  X: number[][],
  y: number[],
  options?: { nEstimators?: number; maxDepth?: number; seed?: number }
): RandomForestModel {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const nEstimators = options?.nEstimators ?? 28;
  const maxDepth = options?.maxDepth ?? 6;
  const seed = options?.seed ?? 101;
  const rng = createRng(seed);
  const mtry = Math.max(2, Math.round(Math.sqrt(d)));
  const minSamplesSplit = Math.max(4, Math.floor(n * 0.015));

  const trees: TreeNode[] = [];
  const featureImportanceAcc = new Array<number>(d).fill(0);

  for (let t = 0; t < nEstimators; t++) {
    const bootstrap: number[] = new Array(n);
    for (let i = 0; i < n; i++) {
      bootstrap[i] = Math.floor(rng() * n);
    }
    const tree = buildClassificationTree(
      X,
      y,
      bootstrap,
      0,
      maxDepth,
      minSamplesSplit,
      mtry,
      featureImportanceAcc,
      rng
    );
    trees.push(tree);
  }

  const totalImp = featureImportanceAcc.reduce((a, b) => a + b, 0);
  const featureImportances = featureImportanceAcc.map((v) => (totalImp > 0 ? v / totalImp : 0));

  return {
    type: 'random_forest',
    trees,
    featureImportances,
    nEstimators,
    maxDepth,
  };
}

export function predictRandomForestProba(model: RandomForestModel, X: number[][]): number[] {
  return X.map((row) => {
    let sum = 0;
    for (let t = 0; t < model.trees.length; t++) {
      sum += traverseTree(model.trees[t], row);
    }
    return model.trees.length > 0 ? sum / model.trees.length : 0.5;
  });
}

/* ------------------------------------------------------------------
   3. Gradient Boosted Trees (XGBoost-style 2nd-order log-loss GBDT)
   ------------------------------------------------------------------ */
function buildXGBTree(
  X: number[][],
  gradients: number[],
  hessians: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  regLambda: number,
  minChildWeight: number,
  featSubset: number[],
  featureImportanceAcc: number[]
): TreeNode {
  let G = 0;
  let H = 0;
  for (let i = 0; i < indices.length; i++) {
    G += gradients[indices[i]];
    H += hessians[indices[i]];
  }
  const leafWeight = -G / (H + regLambda);

  if (depth >= maxDepth || indices.length < 6 || H < minChildWeight) {
    return { isLeaf: true, value: Math.max(-5, Math.min(5, leafWeight)) };
  }

  const parentScore = (G * G) / (H + regLambda);
  let bestGain = 1e-6;
  let bestFeat = -1;
  let bestThresh = 0;

  for (const f of featSubset) {
    const vals = indices.map((idx) => X[idx][f]).sort((a, b) => a - b);
    const minVal = vals[0];
    const maxVal = vals[vals.length - 1];
    if (maxVal - minVal < 1e-9) continue;

    const numCandidates = Math.min(9, vals.length - 1);
    const thresholds = new Set<number>();
    for (let c = 1; c <= numCandidates; c++) {
      const qIdx = Math.floor((c / (numCandidates + 1)) * (vals.length - 1));
      thresholds.add(0.5 * (vals[qIdx] + vals[Math.min(vals.length - 1, qIdx + 1)]));
    }

    for (const t of thresholds) {
      let GL = 0;
      let HL = 0;
      let leftCount = 0;
      for (let i = 0; i < indices.length; i++) {
        const idx = indices[i];
        if (X[idx][f] <= t) {
          GL += gradients[idx];
          HL += hessians[idx];
          leftCount++;
        }
      }
      const GR = G - GL;
      const HR = H - HL;
      const rightCount = indices.length - leftCount;
      if (leftCount < 2 || rightCount < 2 || HL < minChildWeight * 0.5 || HR < minChildWeight * 0.5) {
        continue;
      }

      const gain = 0.5 * ((GL * GL) / (HL + regLambda) + (GR * GR) / (HR + regLambda) - parentScore);
      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = f;
        bestThresh = t;
      }
    }
  }

  if (bestFeat === -1) {
    return { isLeaf: true, value: Math.max(-5, Math.min(5, leafWeight)) };
  }

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let i = 0; i < indices.length; i++) {
    const idx = indices[i];
    if (X[idx][bestFeat] <= bestThresh) leftIdx.push(idx);
    else rightIdx.push(idx);
  }

  featureImportanceAcc[bestFeat] += bestGain;

  return {
    isLeaf: false,
    value: Math.max(-5, Math.min(5, leafWeight)),
    featureIndex: bestFeat,
    threshold: bestThresh,
    left: buildXGBTree(
      X,
      gradients,
      hessians,
      leftIdx,
      depth + 1,
      maxDepth,
      regLambda,
      minChildWeight,
      featSubset,
      featureImportanceAcc
    ),
    right: buildXGBTree(
      X,
      gradients,
      hessians,
      rightIdx,
      depth + 1,
      maxDepth,
      regLambda,
      minChildWeight,
      featSubset,
      featureImportanceAcc
    ),
  };
}

export function trainGradientBoosting(
  X: number[][],
  y: number[],
  options?: { nEstimators?: number; maxDepth?: number; learningRate?: number; seed?: number }
): GradientBoostingModel {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const nEstimators = options?.nEstimators ?? 32;
  const maxDepth = Math.min(4, options?.maxDepth ?? 3);
  const learningRate = options?.learningRate ?? 0.14;
  const regLambda = 1.8;
  const minChildWeight = 1.0;
  const rng = createRng(options?.seed ?? 303);

  const posCount = y.reduce((a, b) => a + (b === 1 ? 1 : 0), 0);
  const prior = Math.max(0.01, Math.min(0.99, posCount / Math.max(1, n)));
  const baseLogOdds = Math.log(prior / (1 - prior));

  const rawScores = new Array<number>(n).fill(baseLogOdds);
  const allIndices = Array.from({ length: n }, (_, i) => i);
  const allFeats = Array.from({ length: d }, (_, i) => i);
  const colSample = Math.max(2, Math.round(d * 0.8));

  const trees: TreeNode[] = [];
  const featureImportanceAcc = new Array<number>(d).fill(0);

  for (let m = 0; m < nEstimators; m++) {
    const gradients = new Array<number>(n);
    const hessians = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const p = sigmoid(rawScores[i]);
      gradients[i] = p - y[i];
      hessians[i] = Math.max(1e-4, p * (1 - p));
    }

    // Stochastic row subsampling (0.85) & column subsampling (0.8)
    const subIdx = shuffleIndices(allIndices, rng).slice(0, Math.max(10, Math.floor(n * 0.85)));
    const featSubset = shuffleIndices(allFeats, rng).slice(0, Math.min(d, colSample));

    const tree = buildXGBTree(
      X,
      gradients,
      hessians,
      subIdx,
      0,
      maxDepth,
      regLambda,
      minChildWeight,
      featSubset,
      featureImportanceAcc
    );
    trees.push(tree);

    for (let i = 0; i < n; i++) {
      rawScores[i] += learningRate * traverseTree(tree, X[i]);
    }
  }

  const totalImp = featureImportanceAcc.reduce((a, b) => a + b, 0);
  const featureImportances = featureImportanceAcc.map((v) => (totalImp > 0 ? v / totalImp : 0));

  return {
    type: 'gradient_boosting',
    baseLogOdds,
    learningRate,
    trees,
    featureImportances,
    nEstimators,
    maxDepth,
  };
}

export function predictGradientBoostingProba(
  model: GradientBoostingModel,
  X: number[][]
): number[] {
  return X.map((row) => {
    let score = model.baseLogOdds;
    for (let t = 0; t < model.trees.length; t++) {
      score += model.learningRate * traverseTree(model.trees[t], row);
    }
    return sigmoid(score);
  });
}

/* Unified dispatcher */
export function predictProba(artifact: ClassifierArtifact, X: number[][]): number[] {
  if (artifact.type === 'logistic_regression') return predictLogisticProba(artifact, X);
  if (artifact.type === 'random_forest') return predictRandomForestProba(artifact, X);
  return predictGradientBoostingProba(artifact, X);
}

export function getFeatureImportances(
  artifact: ClassifierArtifact,
  featureNames: string[]
): { feature: string; importance: number }[] {
  let raw: number[];
  if (artifact.type === 'logistic_regression') {
    const abs = artifact.weights.map((w) => Math.abs(w));
    const sum = abs.reduce((a, b) => a + b, 0) || 1;
    raw = abs.map((v) => v / sum);
  } else {
    raw = artifact.featureImportances;
  }

  return featureNames
    .map((feature, idx) => ({ feature, importance: raw[idx] ?? 0 }))
    .sort((a, b) => b.importance - a.importance);
}
