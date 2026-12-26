import { downloadCSV, downloadJSON } from './csv';
import type {
  AnomalyRowResult,
  DatasetInfo,
  ModelEvaluation,
  ScoredTransaction,
  TrainedBundle,
} from './types';

export function exportPredictionsCSV(
  scored: ScoredTransaction[],
  filename = 'fraudshield_predictions.csv'
): void {
  const headers = [
    'Transaction_ID',
    'Timestamp',
    'Customer_ID',
    'Amount',
    'Fraud_Probability',
    'Risk_Score',
    'Risk_Level',
    'Prediction_Status',
    'IsolationForest_Score',
    'IsolationForest_Anomaly',
    'LOF_Score',
    'LOF_Anomaly',
    'Actual_Label',
    'Risk_Indicators',
    'Alert_Description',
  ];

  const rows = scored.map((s) => ({
    Transaction_ID: s.transactionId,
    Timestamp: s.timestamp ?? '',
    Customer_ID: s.customerId ?? '',
    Amount: s.amount !== null ? s.amount.toFixed(2) : '',
    Fraud_Probability: s.fraudProbability.toFixed(4),
    Risk_Score: s.riskScore,
    Risk_Level: s.riskLevel,
    Prediction_Status: s.predictionStatus,
    IsolationForest_Score: s.iforestScore !== null ? s.iforestScore.toFixed(4) : '',
    IsolationForest_Anomaly: s.iforestAnomaly !== null ? (s.iforestAnomaly ? 'Yes' : 'No') : '',
    LOF_Score: s.lofScore !== null ? s.lofScore.toFixed(4) : '',
    LOF_Anomaly: s.lofAnomaly !== null ? (s.lofAnomaly ? 'Yes' : 'No') : '',
    Actual_Label: s.actualLabel !== null ? s.actualLabel : '',
    Risk_Indicators: s.riskIndicators.join(' | '),
    Alert_Description: s.alertDescription,
  }));

  downloadCSV(headers, rows, filename);
}

export function exportSuspiciousCSV(scored: ScoredTransaction[]): void {
  const suspicious = scored.filter(
    (s) => s.predictionStatus === 'Fraudulent' || s.riskLevel === 'High' || s.anomalyDetected
  );
  exportPredictionsCSV(suspicious, 'fraudshield_suspicious_transactions.csv');
}

export function exportAnomaliesCSV(results: AnomalyRowResult[]): void {
  const headers = [
    'Transaction_ID',
    'Timestamp',
    'Amount',
    'IsolationForest_Score',
    'IsolationForest_Anomaly',
    'LOF_Novelty_Score',
    'LOF_Anomaly',
    'Combined_Anomaly',
    'Actual_Label',
  ];
  const rows = results.map((r) => ({
    Transaction_ID: r.transactionId,
    Timestamp: r.timestamp ?? '',
    Amount: r.amount !== null ? r.amount.toFixed(2) : '',
    IsolationForest_Score: r.iforestScore.toFixed(4),
    IsolationForest_Anomaly: r.iforestAnomaly ? 'Yes' : 'No',
    LOF_Novelty_Score: r.lofScore.toFixed(4),
    LOF_Anomaly: r.lofAnomaly ? 'Yes' : 'No',
    Combined_Anomaly: r.combinedAnomaly ? 'Yes' : 'No',
    Actual_Label: r.actualLabel !== null ? r.actualLabel : '',
  }));
  downloadCSV(headers, rows, 'fraudshield_anomalies.csv');
}

export function exportModelMetricsCSV(bundle: TrainedBundle): void {
  const headers = [
    'Model',
    'Selected_Best',
    'Threshold',
    'Accuracy',
    'Precision',
    'Recall',
    'F1_Score',
    'ROC_AUC',
    'PR_AUC',
    'Composite_Score',
    'TP',
    'FP',
    'TN',
    'FN',
    'SMOTE_Applied',
    'SMOTE_Synthetic_Samples',
    'CV_Folds',
    'CV_Mean_Recall',
    'CV_Mean_PR_AUC',
    'Train_Duration_Ms',
  ];

  const evals: ModelEvaluation[] = Object.values(bundle.evaluations);
  const rows = evals.map((ev) => ({
    Model: ev.displayName,
    Selected_Best: ev.modelKey === bundle.bestModelKey ? 'Yes' : 'No',
    Threshold: ev.threshold.toFixed(2),
    Accuracy: ev.accuracy.toFixed(4),
    Precision: ev.precision.toFixed(4),
    Recall: ev.recall.toFixed(4),
    F1_Score: ev.f1.toFixed(4),
    ROC_AUC: ev.rocAuc.toFixed(4),
    PR_AUC: ev.prAuc.toFixed(4),
    Composite_Score: ev.compositeScore.toFixed(4),
    TP: ev.confusionMatrix.tp,
    FP: ev.confusionMatrix.fp,
    TN: ev.confusionMatrix.tn,
    FN: ev.confusionMatrix.fn,
    SMOTE_Applied: ev.smoteApplied ? 'Yes' : 'No',
    SMOTE_Synthetic_Samples: ev.smoteSyntheticCount,
    CV_Folds: ev.cvMetrics?.folds ?? 0,
    CV_Mean_Recall: ev.cvMetrics ? ev.cvMetrics.meanRecall.toFixed(4) : '',
    CV_Mean_PR_AUC: ev.cvMetrics ? ev.cvMetrics.meanPrAuc.toFixed(4) : '',
    Train_Duration_Ms: ev.trainDurationMs,
  }));

  downloadCSV(headers, rows, 'fraudshield_model_performance.csv');
}

export function exportTransactionAnalysisReport(datasetInfo: DatasetInfo): void {
  const report = {
    reportType: 'Transaction Analysis Report',
    generatedAt: new Date().toISOString(),
    application: 'FraudShield AI (AI-DS-009)',
    dataset: {
      name: datasetInfo.name,
      source: datasetInfo.source,
      rowCount: datasetInfo.rowCount,
      columnCount: datasetInfo.columnCount,
      duplicateCount: datasetInfo.duplicateCount,
      totalMissingCells: datasetInfo.totalMissingCells,
      classDistribution: datasetInfo.classDistribution,
    },
    columnProfiles: datasetInfo.profiles,
    warnings: datasetInfo.warnings,
  };
  downloadJSON(report, 'fraudshield_transaction_analysis_report.json');
}

export function exportFraudDetectionReport(
  datasetInfo: DatasetInfo,
  bundle: TrainedBundle | null,
  scored: ScoredTransaction[]
): void {
  const highRisk = scored.filter((s) => s.riskLevel === 'High').length;
  const mediumRisk = scored.filter((s) => s.riskLevel === 'Medium').length;
  const lowRisk = scored.filter((s) => s.riskLevel === 'Low').length;
  const fraudulent = scored.filter((s) => s.predictionStatus === 'Fraudulent').length;
  const anomalous = scored.filter((s) => s.anomalyDetected).length;
  const totalAmount = scored.reduce((a, b) => a + (b.amount ?? 0), 0);
  const flaggedAmount = scored
    .filter((s) => s.predictionStatus === 'Fraudulent')
    .reduce((a, b) => a + (b.amount ?? 0), 0);

  const report = {
    reportType: 'Fraud Detection Summary Report',
    generatedAt: new Date().toISOString(),
    application: 'FraudShield AI (AI-DS-009)',
    dataset: {
      name: datasetInfo.name,
      rowCount: datasetInfo.rowCount,
      columnCount: datasetInfo.columnCount,
    },
    model: bundle ? bundle.metadata : null,
    summaryMetrics: {
      transactionsScored: scored.length,
      predictedFraudulent: fraudulent,
      predictedLegitimate: scored.length - fraudulent,
      fraudRatePercent: scored.length > 0 ? Number(((fraudulent / scored.length) * 100).toFixed(2)) : 0,
      highRiskCount: highRisk,
      mediumRiskCount: mediumRisk,
      lowRiskCount: lowRisk,
      anomalousTransactions: anomalous,
      totalVolume: Number(totalAmount.toFixed(2)),
      flaggedFraudVolume: Number(flaggedAmount.toFixed(2)),
    },
    topAlerts: scored
      .filter((s) => s.predictionStatus === 'Fraudulent' || s.anomalyDetected)
      .sort((a, b) => b.riskScore - a.riskScore)
      .slice(0, 50)
      .map((s) => ({
        transactionId: s.transactionId,
        amount: s.amount,
        fraudProbability: Number(s.fraudProbability.toFixed(4)),
        riskScore: s.riskScore,
        riskLevel: s.riskLevel,
        anomalyDetected: s.anomalyDetected,
        indicators: s.riskIndicators,
      })),
  };
  downloadJSON(report, 'fraudshield_detection_summary_report.json');
}
