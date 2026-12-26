import { scoreIsolationForest, scoreLOFNovelty } from './anomaly';
import { predictProba } from './classifiers';
import { isMissing, mapTargetLabel, parseNumericValue } from './dataPipeline';
import { transformWithPipeline } from './featureEngineering';
import type {
  AnomalyRowResult,
  ColumnMapping,
  IsolationForestModel,
  LOFModel,
  ModelKey,
  RawRow,
  RiskLevel,
  RiskThresholds,
  ScoredTransaction,
  TrainedBundle,
} from './types';

export const DEFAULT_RISK_THRESHOLDS: RiskThresholds = {
  lowMax: 29,
  mediumMax: 69,
  predictionThreshold: 0.5,
};

export function classifyRiskLevel(score: number, thresholds: RiskThresholds): RiskLevel {
  if (score <= thresholds.lowMax) return 'Low';
  if (score <= thresholds.mediumMax) return 'Medium';
  return 'High';
}

/**
 * Calculates a 0-100 risk score from the supervised classifier probability.
 * Anomaly detection outputs are kept separate as additional risk indicators
 * and are NOT represented as calibrated fraud probabilities.
 */
export function scoreTransactionsWithBundle(
  rows: RawRow[],
  bundle: TrainedBundle,
  thresholds: RiskThresholds,
  modelKey?: ModelKey,
  customIforest?: IsolationForestModel | null,
  customLof?: LOFModel | null
): ScoredTransaction[] {
  if (rows.length === 0) return [];
  const activeKey = modelKey ?? bundle.bestModelKey;
  const classifier = bundle.models[activeKey];
  if (!classifier) return [];

  const pipeline = bundle.pipeline;
  const mapping = pipeline.columnMapping;
  const { X } = transformWithPipeline(rows, pipeline);
  const probs = predictProba(classifier, X);

  const iforest = customIforest !== undefined ? customIforest : bundle.isolationForest;
  const lof = customLof !== undefined ? customLof : bundle.lofModel;

  const iforestScores = iforest ? scoreIsolationForest(iforest, X) : null;
  const lofScores = lof ? scoreLOFNovelty(lof, X) : null;

  return rows.map((row, idx) => {
    const prob = Math.max(0, Math.min(1, probs[idx] ?? 0));
    const baseScore = Math.round(prob * 100);
    const riskLevel = classifyRiskLevel(baseScore, thresholds);
    const predictionStatus = prob >= thresholds.predictionThreshold ? 'Fraudulent' : 'Legitimate';

    const amount = mapping.amountColumn ? parseNumericValue(row[mapping.amountColumn]) : null;
    const timestamp =
      mapping.timestampColumn && !isMissing(row[mapping.timestampColumn])
        ? row[mapping.timestampColumn]
        : null;
    const customerId =
      mapping.customerColumn && !isMissing(row[mapping.customerColumn])
        ? row[mapping.customerColumn]
        : null;
    const transactionId =
      mapping.idColumn && !isMissing(row[mapping.idColumn])
        ? row[mapping.idColumn]
        : `ROW-${String(idx + 1).padStart(5, '0')}`;
    const actualLabel = mapping.targetColumn ? mapTargetLabel(row[mapping.targetColumn], mapping) : null;

    const ifScore = iforestScores ? iforestScores[idx] : null;
    const ifAnom = iforest && ifScore !== null ? ifScore >= iforest.scoreThreshold : null;
    const lofScore = lofScores ? lofScores[idx] : null;
    const lofAnom = lof && lofScore !== null ? lofScore >= lof.scoreThreshold : null;
    const anomalyDetected = Boolean(ifAnom || lofAnom);

    const riskIndicators: string[] = [];
    if (prob >= 0.7) {
      riskIndicators.push(`High classifier fraud probability (${(prob * 100).toFixed(1)}%)`);
    } else if (prob >= thresholds.predictionThreshold) {
      riskIndicators.push(`Above prediction threshold (${(prob * 100).toFixed(1)}% vs ${(thresholds.predictionThreshold * 100).toFixed(0)}%)`);
    }

    if (amount !== null && amount >= pipeline.highValueThreshold) {
      riskIndicators.push(
        `High-value amount ($${amount.toLocaleString(undefined, { maximumFractionDigits: 2 })}, ≥ 90th pct $${pipeline.highValueThreshold.toFixed(0)})`
      );
    } else if (amount !== null && amount < 10) {
      riskIndicators.push(`Small card-testing range amount ($${amount.toFixed(2)})`);
    }

    if (customerId && amount !== null && pipeline.customerStats[customerId]) {
      const st = pipeline.customerStats[customerId];
      if (st.count >= 2 && amount > st.mean + 2 * st.std) {
        riskIndicators.push(`Amount exceeds customer baseline ($${st.mean.toFixed(0)} avg)`);
      }
    }

    if (timestamp && pipeline.timestampMode === 'iso') {
      const ms = Date.parse(timestamp);
      if (Number.isFinite(ms)) {
        const hour = new Date(ms).getUTCHours();
        if (hour < 6 || hour >= 22) {
          riskIndicators.push(`Off-hours transaction (${String(hour).padStart(2, '0')}:00 UTC)`);
        }
      }
    }

    // Add distinct anomaly indicators (never conflated with probability)
    if (ifAnom && ifScore !== null) {
      riskIndicators.push(`Isolation Forest outlier (score ${ifScore.toFixed(3)})`);
    }
    if (lofAnom && lofScore !== null) {
      riskIndicators.push(`LOF novelty outlier (factor ${lofScore.toFixed(2)})`);
    }

    if (row['Card_Present'] && row['Card_Present'].toLowerCase() === 'no') {
      riskIndicators.push('Card-not-present transaction');
    }

    if (riskIndicators.length === 0) {
      riskIndicators.push('Consistent with baseline legitimate patterns');
    }

    let alertDescription: string;
    if (predictionStatus === 'Fraudulent' && anomalyDetected) {
      alertDescription = `Flagged by classifier (${(prob * 100).toFixed(1)}% probability) and corroborated by unsupervised anomaly detector.`;
    } else if (predictionStatus === 'Fraudulent') {
      alertDescription = `Predicted fraudulent with ${(prob * 100).toFixed(1)}% model probability (${riskLevel} risk).`;
    } else if (anomalyDetected) {
      alertDescription = `Classified legitimate (${(prob * 100).toFixed(1)}%), but exhibits unusual pattern per anomaly detector.`;
    } else if (riskLevel === 'Medium') {
      alertDescription = `Elevated risk score (${baseScore}/100); recommended for secondary review.`;
    } else {
      alertDescription = `Normal transaction profile (${baseScore}/100 risk score).`;
    }

    return {
      rowIndex: idx,
      transactionId,
      amount,
      timestamp,
      customerId,
      fraudProbability: prob,
      riskScore: baseScore,
      riskLevel,
      predictionStatus,
      actualLabel,
      iforestScore: ifScore,
      iforestAnomaly: ifAnom,
      lofScore,
      lofAnomaly: lofAnom,
      anomalyDetected,
      riskIndicators,
      alertDescription,
      raw: row,
    };
  });
}

export function buildAnomalyResults(
  rows: RawRow[],
  X: number[][],
  mapping: ColumnMapping,
  iforest: IsolationForestModel | null,
  lof: LOFModel | null
): AnomalyRowResult[] {
  const ifScores = iforest ? scoreIsolationForest(iforest, X) : null;
  const lofScores = lof ? scoreLOFNovelty(lof, X) : null;

  return rows.map((row, idx) => {
    const ifScore = ifScores ? ifScores[idx] : 0;
    const ifAnom = iforest ? ifScore >= iforest.scoreThreshold : false;
    const lofScore = lofScores ? lofScores[idx] : 1;
    const lofAnom = lof ? lofScore >= lof.scoreThreshold : false;

    return {
      rowIndex: idx,
      transactionId:
        mapping.idColumn && !isMissing(row[mapping.idColumn])
          ? row[mapping.idColumn]
          : `ROW-${String(idx + 1).padStart(5, '0')}`,
      amount: mapping.amountColumn ? parseNumericValue(row[mapping.amountColumn]) : null,
      timestamp:
        mapping.timestampColumn && !isMissing(row[mapping.timestampColumn])
          ? row[mapping.timestampColumn]
          : null,
      iforestScore: ifScore,
      iforestAnomaly: ifAnom,
      lofScore,
      lofAnomaly: lofAnom,
      combinedAnomaly: ifAnom || lofAnom,
      actualLabel: mapping.targetColumn ? mapTargetLabel(row[mapping.targetColumn], mapping) : null,
      raw: row,
    };
  });
}
