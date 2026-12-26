import React, { useMemo } from 'react';
import { Download, FileSpreadsheet, FileJson, ShieldAlert, BarChart3, Radar, Package } from 'lucide-react';
import { downloadJSON } from '../../ml/csv';
import {
  exportAnomaliesCSV,
  exportFraudDetectionReport,
  exportModelMetricsCSV,
  exportPredictionsCSV,
  exportSuspiciousCSV,
  exportTransactionAnalysisReport,
} from '../../ml/reports';
import type { AnomalyRowResult, DatasetInfo, ScoredTransaction, TrainedBundle } from '../../ml/types';

interface FraudReportsPageProps {
  datasetInfo: DatasetInfo | null;
  bundle: TrainedBundle | null;
  scored: ScoredTransaction[];
  anomalyResults: AnomalyRowResult[];
}

export const FraudReportsPage: React.FC<FraudReportsPageProps> = ({
  datasetInfo,
  bundle,
  scored,
  anomalyResults,
}) => {
  const stats = useMemo(() => {
    const suspicious = scored.filter(
      (s) => s.predictionStatus === 'Fraudulent' || s.riskLevel === 'High' || s.anomalyDetected
    ).length;
    const anomalous = anomalyResults.filter((r) => r.combinedAnomaly).length;
    return { suspicious, anomalous };
  }, [scored, anomalyResults]);

  const reportCards = [
    {
      title: 'Transaction Analysis Report',
      format: 'JSON',
      icon: FileJson,
      description:
        'Full schema profile, missing value counts, duplicates, class distribution, and data quality warnings with timestamp.',
      meta: datasetInfo ? `${datasetInfo.rowCount} rows · ${datasetInfo.columnCount} columns` : 'No dataset loaded',
      disabled: !datasetInfo,
      actionLabel: 'Download JSON',
      onClick: () => datasetInfo && exportTransactionAnalysisReport(datasetInfo),
    },
    {
      title: 'Fraud Detection Summary Report',
      format: 'JSON',
      icon: FileJson,
      description:
        'Executive report combining active model metadata, fraud volumes, risk tier breakdowns, and top 50 alerts.',
      meta: bundle && scored.length > 0 ? `${bundle.metadata.bestModelName} · ${scored.length} scored` : 'Train model to enable',
      disabled: !datasetInfo || scored.length === 0,
      actionLabel: 'Download JSON',
      onClick: () => datasetInfo && exportFraudDetectionReport(datasetInfo, bundle, scored),
    },
    {
      title: 'Suspicious Transactions Export',
      format: 'CSV',
      icon: ShieldAlert,
      description:
        'Filtered export of all records predicted fraudulent, classified High risk, or flagged as anomalies.',
      meta: scored.length > 0 ? `${stats.suspicious} suspicious record(s)` : 'No scored transactions',
      disabled: scored.length === 0,
      actionLabel: 'Download CSV',
      onClick: () => exportSuspiciousCSV(scored),
    },
    {
      title: 'Full Prediction Results',
      format: 'CSV',
      icon: FileSpreadsheet,
      description:
        'Complete row-level fraud probabilities, 0–100 risk scores, risk tiers, separate anomaly flags, and explanations.',
      meta: scored.length > 0 ? `${scored.length} prediction row(s)` : 'No predictions yet',
      disabled: scored.length === 0,
      actionLabel: 'Download CSV',
      onClick: () => exportPredictionsCSV(scored),
    },
    {
      title: 'Model Performance Metrics',
      format: 'CSV',
      icon: BarChart3,
      description:
        'Comparison of Logistic Regression, Random Forest, and XGBoost-style GBDT across Precision, Recall, F1, ROC-AUC, PR-AUC, and CV folds.',
      meta: bundle ? `${Object.keys(bundle.evaluations).length} evaluated models` : 'No models trained',
      disabled: !bundle,
      actionLabel: 'Download CSV',
      onClick: () => bundle && exportModelMetricsCSV(bundle),
    },
    {
      title: 'Anomaly Detection Results',
      format: 'CSV',
      icon: Radar,
      description:
        'Isolation Forest scores and LOF novelty detection factors for all evaluated transactions.',
      meta: anomalyResults.length > 0 ? `${stats.anomalous} outlier(s) of ${anomalyResults.length}` : 'Run anomaly detection',
      disabled: anomalyResults.length === 0,
      actionLabel: 'Download CSV',
      onClick: () => exportAnomaliesCSV(anomalyResults),
    },
  ];

  const artifactExports = [
    {
      name: 'fraud_model.json',
      desc: 'Best trained classifier + preprocessing pipeline & StandardScaler parameters',
      onClick: () =>
        bundle &&
        downloadJSON(
          {
            modelKey: bundle.bestModelKey,
            model: bundle.models[bundle.bestModelKey],
            pipeline: bundle.pipeline,
          },
          'fraud_model.json'
        ),
    },
    {
      name: 'isolation_forest.json',
      desc: 'Trained Isolation Forest tree ensemble & contamination threshold',
      disabled: !bundle?.isolationForest,
      onClick: () => bundle?.isolationForest && downloadJSON(bundle.isolationForest, 'isolation_forest.json'),
    },
    {
      name: 'lof_model.json',
      desc: 'LOF novelty detector reference points, LRDs, and k-distance table',
      disabled: !bundle?.lofModel,
      onClick: () => bundle?.lofModel && downloadJSON(bundle.lofModel, 'lof_model.json'),
    },
    {
      name: 'model_metadata.json',
      desc: 'Training timestamp, dataset info, feature names, target mapping, and selection metric',
      onClick: () => bundle && downloadJSON(bundle.metadata, 'model_metadata.json'),
    },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Fraud Reports &amp; Exports</h1>
        <p className="text-sm text-slate-600 mt-1">
          Generate timestamped analysis reports, export suspicious transaction lists, and download trained model artifacts.
        </p>
      </div>

      {/* Report Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
        {reportCards.map((card) => {
          const Icon = card.icon;
          return (
            <section
              key={card.title}
              className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between gap-4"
            >
              <div>
                <div className="flex items-center justify-between gap-2 mb-3">
                  <div className="w-8 h-8 rounded-md bg-blue-50 text-blue-700 flex items-center justify-center">
                    <Icon className="w-4 h-4" />
                  </div>
                  <span className="text-xs font-mono text-slate-500">{card.format}</span>
                </div>
                <h2 className="text-base font-semibold text-slate-900">{card.title}</h2>
                <p className="text-xs text-slate-600 leading-relaxed mt-1.5">{card.description}</p>
              </div>
              <div className="pt-3 border-t border-slate-100 flex items-center justify-between gap-2">
                <span className="text-xs text-slate-500 truncate">{card.meta}</span>
                <button
                  type="button"
                  disabled={card.disabled}
                  onClick={card.onClick}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:bg-slate-200 disabled:text-slate-500 rounded-md transition-colors cursor-pointer disabled:cursor-not-allowed whitespace-nowrap shrink-0"
                >
                  <Download className="w-3.5 h-3.5" />
                  {card.actionLabel}
                </button>
              </div>
            </section>
          );
        })}
      </div>

      {/* Individual Model Artifacts */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center gap-2.5">
          <Package className="w-4 h-4 text-blue-700" />
          <div>
            <h2 className="text-base font-semibold text-slate-900">Saved Model Artifacts</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Download individual artifact files containing trained weights, preprocessing state, and metadata
            </p>
          </div>
        </div>
        <div className="divide-y divide-slate-100">
          {artifactExports.map((art) => (
            <div key={art.name} className="px-5 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <div className="text-sm font-mono font-medium text-slate-900">{art.name}</div>
                <div className="text-xs text-slate-500 mt-0.5">{art.desc}</div>
              </div>
              <button
                type="button"
                disabled={!bundle || art.disabled}
                onClick={art.onClick}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-40 rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 self-start sm:self-center"
              >
                <Download className="w-3.5 h-3.5" />
                Download
              </button>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
