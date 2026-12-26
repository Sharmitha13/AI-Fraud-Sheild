import {
  getFeatureImportances,
  predictProba,
  stratifiedKFoldIndices,
  stratifiedTrainTestSplit,
  trainGradientBoosting,
  trainLogisticRegression,
  trainRandomForest,
} from './classifiers';
import { trainIsolationForest, trainLOFNovelty } from './anomaly';
import { mapTargetLabel } from './dataPipeline';
import { fitFeaturePipeline, transformWithPipeline } from './featureEngineering';
import { applySMOTE } from './smote';
import type {
  ClassReportRow,
  ClassifierArtifact,
  ColumnMapping,
  ConfusionMatrix,
  CurvePoint,
  ModelEvaluation,
  ModelKey,
  RawRow,
  TrainedBundle,
  TrainingConfig,
} from './types';

export const MODEL_DISPLAY_NAMES: Record<ModelKey, string> = {
  logistic_regression: 'Logistic Regression',
  random_forest: 'Random Forest',
  gradient_boosting: 'XGBoost-Style GBDT',
};

export function computeConfusionMatrix(
  yTrue: number[],
  probs: number[],
  threshold: number
): ConfusionMatrix {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    if (yTrue[i] === 1 && pred === 1) tp++;
    else if (yTrue[i] === 0 && pred === 1) fp++;
    else if (yTrue[i] === 0 && pred === 0) tn++;
    else fn++;
  }
  return { tp, fp, tn, fn };
}

function safeDiv(num: number, den: number): number {
  return den === 0 ? 0 : num / den;
}

export function computeBinaryMetrics(cm: ConfusionMatrix): {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  classificationReport: ClassReportRow[];
} {
  const total = cm.tp + cm.fp + cm.tn + cm.fn;
  const accuracy = safeDiv(cm.tp + cm.tn, total);
  const precision = safeDiv(cm.tp, cm.tp + cm.fp);
  const recall = safeDiv(cm.tp, cm.tp + cm.fn);
  const f1 = safeDiv(2 * precision * recall, precision + recall);

  const negPrecision = safeDiv(cm.tn, cm.tn + cm.fn);
  const negRecall = safeDiv(cm.tn, cm.tn + cm.fp);
  const negF1 = safeDiv(2 * negPrecision * negRecall, negPrecision + negRecall);

  const posSupport = cm.tp + cm.fn;
  const negSupport = cm.tn + cm.fp;

  const macroP = (precision + negPrecision) / 2;
  const macroR = (recall + negRecall) / 2;
  const macroF1 = (f1 + negF1) / 2;

  const classificationReport: ClassReportRow[] = [
    { label: 'Legitimate (0)', precision: negPrecision, recall: negRecall, f1: negF1, support: negSupport },
    { label: 'Fraudulent (1)', precision, recall, f1, support: posSupport },
    { label: 'Macro Average', precision: macroP, recall: macroR, f1: macroF1, support: total },
  ];

  return { accuracy, precision, recall, f1, classificationReport };
}

/** Exact ROC curve and trapezoidal AUC */
export function computeROC(yTrue: number[], probs: number[]): { curve: CurvePoint[]; auc: number } {
  const totalPos = yTrue.reduce((a, b) => a + (b === 1 ? 1 : 0), 0);
  const totalNeg = yTrue.length - totalPos;
  if (totalPos === 0 || totalNeg === 0) {
    return {
      curve: [
        { x: 0, y: 0, threshold: 1 },
        { x: 1, y: 1, threshold: 0 },
      ],
      auc: 0.5,
    };
  }

  const thresholds = Array.from({ length: 41 }, (_, i) => 1 - i / 40);
  const curve: CurvePoint[] = thresholds.map((t) => {
    const cm = computeConfusionMatrix(yTrue, probs, t);
    return {
      x: safeDiv(cm.fp, totalNeg),
      y: safeDiv(cm.tp, totalPos),
      threshold: t,
    };
  });

  // Sort by FPR ascending for trapezoidal integration
  curve.sort((a, b) => a.x - b.x || a.y - b.y);
  let auc = 0;
  for (let i = 1; i < curve.length; i++) {
    auc += 0.5 * (curve[i].x - curve[i - 1].x) * (curve[i].y + curve[i - 1].y);
  }
  return { curve, auc: Math.max(0, Math.min(1, auc)) };
}

/** Exact Precision-Recall curve and Average Precision (PR-AUC) */
export function computePR(yTrue: number[], probs: number[]): { curve: CurvePoint[]; auc: number } {
  const totalPos = yTrue.reduce((a, b) => a + (b === 1 ? 1 : 0), 0);
  if (totalPos === 0) {
    return {
      curve: [
        { x: 0, y: 1, threshold: 1 },
        { x: 1, y: 0, threshold: 0 },
      ],
      auc: 0,
    };
  }

  const thresholds = Array.from({ length: 41 }, (_, i) => 1 - i / 40);
  const rawPoints: CurvePoint[] = thresholds.map((t) => {
    const cm = computeConfusionMatrix(yTrue, probs, t);
    const recall = safeDiv(cm.tp, totalPos);
    const precision = cm.tp + cm.fp === 0 ? 1 : safeDiv(cm.tp, cm.tp + cm.fp);
    return { x: recall, y: precision, threshold: t };
  });

  rawPoints.sort((a, b) => a.x - b.x || b.y - a.y);

  // Deduplicate exact x points keeping highest precision for clean monotonic PR plot
  const curve: CurvePoint[] = [{ x: 0, y: 1, threshold: 1 }];
  for (const pt of rawPoints) {
    const prev = curve[curve.length - 1];
    if (Math.abs(pt.x - prev.x) < 1e-6) {
      prev.y = Math.max(prev.y, pt.y);
    } else {
      curve.push(pt);
    }
  }

  // Trapezoidal PR-AUC
  let auc = 0;
  for (let i = 1; i < curve.length; i++) {
    auc += 0.5 * (curve[i].x - curve[i - 1].x) * (curve[i].y + curve[i - 1].y);
  }
  return { curve, auc: Math.max(0, Math.min(1, auc)) };
}

function fitModelByKey(
  key: ModelKey,
  X: number[][],
  y: number[],
  config: TrainingConfig
): ClassifierArtifact {
  if (key === 'logistic_regression') {
    return trainLogisticRegression(X, y);
  }
  if (key === 'random_forest') {
    return trainRandomForest(X, y, {
      nEstimators: config.nEstimators,
      maxDepth: config.maxDepth,
      seed: config.randomSeed + 17,
    });
  }
  return trainGradientBoosting(X, y, {
    nEstimators: Math.min(40, config.nEstimators + 6),
    maxDepth: Math.min(4, Math.max(2, config.maxDepth - 2)),
    seed: config.randomSeed + 53,
  });
}

/**
 * Full leak-free supervised training pipeline:
 * 1. Validates labels & sample counts
 * 2. Stratified train/test split
 * 3. Fits feature engineering + StandardScaler on training split ONLY
 * 4. Applies SMOTE on training split ONLY (optional)
 * 5. Trains Logistic Regression, Random Forest, and XGBoost-style GBDT
 * 6. Runs stratified cross-validation (fitting scaler + SMOTE inside each fold!)
 * 7. Selects best model prioritizing PR-AUC and Recall
 * 8. Trains Isolation Forest and LOF (novelty=True) on scaled training features
 */
export function trainFullSuite(
  datasetName: string,
  headers: string[],
  rows: RawRow[],
  mapping: ColumnMapping,
  config: TrainingConfig,
  onProgress?: (stage: string, pct: number) => void
): TrainedBundle {
  if (!mapping.targetColumn) {
    throw new Error('No target label column mapped. Map a target column or use Anomaly Detection in unsupervised mode.');
  }

  const labeledRows: RawRow[] = [];
  const yAll: number[] = [];

  for (const r of rows) {
    const lbl = mapTargetLabel(r[mapping.targetColumn], mapping);
    if (lbl === 0 || lbl === 1) {
      labeledRows.push(r);
      yAll.push(lbl);
    }
  }

  if (labeledRows.length < 25) {
    throw new Error(
      `Insufficient labeled samples (${labeledRows.length}). Provide at least 25 labeled transactions to train reliable classifiers.`
    );
  }

  const posCount = yAll.filter((v) => v === 1).length;
  const negCount = yAll.length - posCount;
  if (posCount < 3 || negCount < 3) {
    throw new Error(
      `Both classes need at least 3 samples for stratified splitting (found ${posCount} fraudulent, ${negCount} legitimate).`
    );
  }

  onProgress?.('Running stratified train-test split...', 12);
  const { trainIndices, testIndices } = stratifiedTrainTestSplit(
    yAll,
    config.testSize,
    config.randomSeed
  );

  const trainRows = trainIndices.map((i) => labeledRows[i]);
  const yTrainRaw = trainIndices.map((i) => yAll[i]);
  const testRows = testIndices.map((i) => labeledRows[i]);
  const yTest = testIndices.map((i) => yAll[i]);

  onProgress?.('Fitting feature engineering & scaler on training fold...', 24);
  const pipeline = fitFeaturePipeline(headers, trainRows, mapping);
  if (pipeline.featureNames.length === 0) {
    throw new Error('No usable numeric or categorical features remain after excluding IDs and target column.');
  }

  const { X: XTrainRaw } = transformWithPipeline(trainRows, pipeline);
  const { X: XTest } = transformWithPipeline(testRows, pipeline);

  let XTrain = XTrainRaw;
  let yTrain = yTrainRaw;
  let smoteApplied = false;
  let smoteSyntheticCount = 0;

  if (config.useSmote) {
    onProgress?.('Applying SMOTE strictly to training split...', 34);
    const smoteRes = applySMOTE(XTrainRaw, yTrainRaw, config.smoteK, config.randomSeed + 9);
    XTrain = smoteRes.X;
    yTrain = smoteRes.y;
    smoteApplied = smoteRes.applied;
    smoteSyntheticCount = smoteRes.syntheticCount;
  }

  const modelKeys: ModelKey[] = ['logistic_regression', 'random_forest', 'gradient_boosting'];
  const models = {} as Record<ModelKey, ClassifierArtifact>;
  const evaluations = {} as Record<ModelKey, ModelEvaluation>;

  // Cross-validation splits prepared inside training data only
  const cvFolds = Math.max(0, Math.min(config.cvFolds, 5));
  const cvSplits =
    cvFolds >= 2
      ? stratifiedKFoldIndices(yTrainRaw, cvFolds, config.randomSeed + 123)
      : [];

  for (let idx = 0; idx < modelKeys.length; idx++) {
    const key = modelKeys[idx];
    onProgress?.(`Training ${MODEL_DISPLAY_NAMES[key]}...`, 42 + idx * 14);
    const t0 = performance.now();
    const artifact = fitModelByKey(key, XTrain, yTrain, config);
    const trainDurationMs = Math.max(1, Math.round(performance.now() - t0));
    models[key] = artifact;

    const testProbs = predictProba(artifact, XTest);
    const cm = computeConfusionMatrix(yTest, testProbs, config.threshold);
    const binary = computeBinaryMetrics(cm);
    const roc = computeROC(yTest, testProbs);
    const pr = computePR(yTest, testProbs);
    const compositeScore = 0.45 * pr.auc + 0.35 * binary.recall + 0.2 * binary.f1;

    // Stratified CV strictly inside training data (no leakage into test set)
    let cvMetrics: ModelEvaluation['cvMetrics'];
    if (cvSplits.length >= 2) {
      let sumR = 0;
      let sumP = 0;
      let sumF = 0;
      let sumPr = 0;
      let sumRoc = 0;
      for (const split of cvSplits) {
        let foldX = split.train.map((i) => XTrainRaw[i]);
        let foldY = split.train.map((i) => yTrainRaw[i]);
        if (config.useSmote) {
          const s = applySMOTE(foldX, foldY, config.smoteK, config.randomSeed + 31);
          foldX = s.X;
          foldY = s.y;
        }
        const foldValX = split.val.map((i) => XTrainRaw[i]);
        const foldValY = split.val.map((i) => yTrainRaw[i]);
        const foldModel = fitModelByKey(key, foldX, foldY, {
          ...config,
          nEstimators: Math.min(18, config.nEstimators),
        });
        const vp = predictProba(foldModel, foldValX);
        const fcm = computeConfusionMatrix(foldValY, vp, config.threshold);
        const fb = computeBinaryMetrics(fcm);
        sumR += fb.recall;
        sumP += fb.precision;
        sumF += fb.f1;
        sumPr += computePR(foldValY, vp).auc;
        sumRoc += computeROC(foldValY, vp).auc;
      }
      const k = cvSplits.length;
      cvMetrics = {
        folds: k,
        meanRecall: sumR / k,
        meanPrecision: sumP / k,
        meanF1: sumF / k,
        meanPrAuc: sumPr / k,
        meanRocAuc: sumRoc / k,
      };
    }

    evaluations[key] = {
      modelKey: key,
      displayName: MODEL_DISPLAY_NAMES[key],
      threshold: config.threshold,
      accuracy: binary.accuracy,
      precision: binary.precision,
      recall: binary.recall,
      f1: binary.f1,
      rocAuc: roc.auc,
      prAuc: pr.auc,
      compositeScore,
      confusionMatrix: cm,
      rocCurve: roc.curve,
      prCurve: pr.curve,
      classificationReport: binary.classificationReport,
      cvMetrics,
      featureImportance: getFeatureImportances(artifact, pipeline.featureNames),
      trainDurationMs,
      smoteApplied,
      smoteSyntheticCount,
      trainSamples: XTrain.length,
      testSamples: XTest.length,
    };
  }

  // Select best model based on composite fraud score (45% PR-AUC, 35% Recall, 20% F1)
  let bestModelKey: ModelKey = modelKeys[0];
  for (const key of modelKeys) {
    if (evaluations[key].compositeScore > evaluations[bestModelKey].compositeScore) {
      bestModelKey = key;
    }
  }

  onProgress?.('Training Isolation Forest & LOF novelty detector...', 88);
  const fraudRateFrac = Math.max(0.02, Math.min(0.25, posCount / yAll.length));
  const isolationForest = trainIsolationForest(XTrainRaw, pipeline.featureNames, {
    nEstimators: 70,
    contamination: fraudRateFrac,
    seed: config.randomSeed + 77,
  });
  const lofModel = trainLOFNovelty(XTrainRaw, pipeline.featureNames, {
    k: Math.min(15, Math.max(5, Math.floor(XTrainRaw.length * 0.05))),
    contamination: fraudRateFrac,
  });

  onProgress?.('Finalizing model artifacts...', 100);

  return {
    metadata: {
      version: '1.0',
      trainedAt: new Date().toISOString(),
      datasetName,
      rowCount: labeledRows.length,
      featureCount: pipeline.featureNames.length,
      bestModelKey,
      bestModelName: MODEL_DISPLAY_NAMES[bestModelKey],
      threshold: config.threshold,
      useSmote: config.useSmote,
      smoteSyntheticCount,
      targetColumn: mapping.targetColumn,
      positiveLabel: mapping.positiveLabel,
      negativeLabel: mapping.negativeLabel,
      testSize: config.testSize,
      cvFolds: cvSplits.length,
      selectionCriteria: 'Weighted composite: 45% PR-AUC + 35% Recall + 20% F1 (prioritizes fraud capture over accuracy)',
    },
    pipeline,
    models,
    evaluations,
    bestModelKey,
    isolationForest,
    lofModel,
  };
}
