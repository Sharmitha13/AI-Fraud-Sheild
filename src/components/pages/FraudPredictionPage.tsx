import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Upload,
  ScanSearch,
  BrainCircuit,
} from 'lucide-react';
import { parseCSV } from '../../ml/csv';
import { exportPredictionsCSV } from '../../ml/reports';
import { scoreTransactionsWithBundle } from '../../ml/riskScoring';
import type {
  AppPage,
  ModelKey,
  RawRow,
  RiskThresholds,
  ScoredTransaction,
  TrainedBundle,
} from '../../ml/types';

interface FraudPredictionPageProps {
  bundle: TrainedBundle | null;
  thresholds: RiskThresholds;
  onUpdateThresholds: (next: RiskThresholds) => void;
  onNavigate: (page: AppPage) => void;
  onInspect: (tx: ScoredTransaction) => void;
  rows: RawRow[];
}

export const FraudPredictionPage: React.FC<FraudPredictionPageProps> = ({
  bundle,
  thresholds,
  onUpdateThresholds,
  onNavigate,
  onInspect,
  rows,
}) => {
  const [selectedModel, setSelectedModel] = useState<ModelKey>(bundle?.bestModelKey ?? 'random_forest');
  const [manualValues, setManualValues] = useState<Record<string, string>>({});
  const [manualResult, setManualResult] = useState<ScoredTransaction | null>(null);
  const [batchResults, setBatchResults] = useState<ScoredTransaction[]>([]);
  const [batchFileName, setBatchFileName] = useState<string | null>(null);
  const [batchError, setBatchError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (bundle) {
      setSelectedModel(bundle.bestModelKey);
    }
  }, [bundle]);

  // Build dynamic form fields based on the trained pipeline's expected inputs
  const formFields = useMemo(() => {
    if (!bundle) return [];
    const { pipeline } = bundle;
    const fields: {
      name: string;
      kind: 'numeric' | 'categorical' | 'timestamp' | 'id';
      options?: string[];
      defaultValue: string;
    }[] = [];

    if (pipeline.columnMapping.idColumn) {
      fields.push({
        name: pipeline.columnMapping.idColumn,
        kind: 'id',
        defaultValue: 'TXN-MANUAL-001',
      });
    }
    if (pipeline.columnMapping.timestampColumn) {
      fields.push({
        name: pipeline.columnMapping.timestampColumn,
        kind: 'timestamp',
        defaultValue:
          pipeline.timestampMode === 'iso'
            ? '2026-12-26 02:15:00'
            : '86400',
      });
    }
    for (const col of pipeline.numericColumns) {
      const idx = pipeline.specs.findIndex((s) => s.kind === 'numeric' && s.sourceColumn === col);
      const med = idx >= 0 ? pipeline.scaler.medians[idx] : 0;
      fields.push({
        name: col,
        kind: 'numeric',
        defaultValue: Number.isFinite(med) ? med.toFixed(2) : '0',
      });
    }
    for (const col of pipeline.categoricalColumns) {
      const levels = pipeline.categoricalLevels[col] ?? [];
      fields.push({
        name: col,
        kind: 'categorical',
        options: levels,
        defaultValue: pipeline.categoricalModes[col] ?? levels[0] ?? '',
      });
    }
    return fields;
  }, [bundle]);

  useEffect(() => {
    if (formFields.length > 0 && Object.keys(manualValues).length === 0) {
      const init: Record<string, string> = {};
      formFields.forEach((f) => {
        init[f.name] = f.defaultValue;
      });
      setManualValues(init);
    }
  }, [formFields, manualValues]);

  const handleLoadPreset = (kind: 'legit' | 'suspicious') => {
    if (!bundle || rows.length === 0) return;
    const mapping = bundle.pipeline.columnMapping;
    const targetRow = rows.find((r) => {
      if (!mapping.targetColumn) return true;
      const v = r[mapping.targetColumn]?.trim().toLowerCase();
      return kind === 'suspicious'
        ? v === mapping.positiveLabel.toLowerCase()
        : v === mapping.negativeLabel.toLowerCase();
    });
    if (!targetRow) return;
    const next: Record<string, string> = {};
    formFields.forEach((f) => {
      next[f.name] = targetRow[f.name] ?? f.defaultValue;
    });
    setManualValues(next);
  };

  const handlePredictManual = (e: React.FormEvent) => {
    e.preventDefault();
    if (!bundle) return;
    const row: RawRow = { ...manualValues };
    const scored = scoreTransactionsWithBundle([row], bundle, thresholds, selectedModel);
    setManualResult(scored[0] ?? null);
  };

  const handleBatchUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !bundle) return;
    setBatchError(null);
    setBatchFileName(null);

    if (!file.name.toLowerCase().endsWith('.csv')) {
      setBatchError('Invalid file format. Please upload a .csv file.');
      e.target.value = '';
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = typeof reader.result === 'string' ? reader.result : '';
        const parsed = parseCSV(text);
        if (parsed.rows.length === 0) {
          setBatchError(parsed.errors[0] ?? 'Uploaded CSV contains no rows.');
          return;
        }
        // Check overlap with expected features
        const expected = [
          ...bundle.pipeline.numericColumns,
          ...bundle.pipeline.categoricalColumns,
        ];
        const missingCols = expected.filter((c) => !parsed.headers.includes(c));
        if (missingCols.length > expected.length * 0.6) {
          setBatchError(
            `Schema mismatch: uploaded CSV is missing most trained features (${missingCols.slice(0, 5).join(', ')}).`
          );
          return;
        }

        const results = scoreTransactionsWithBundle(
          parsed.rows,
          bundle,
          thresholds,
          selectedModel
        );
        setBatchResults(results);
        setBatchFileName(file.name);
        if (missingCols.length > 0) {
          setBatchError(
            `Scored ${results.length} rows. Note: ${missingCols.length} missing column(s) were filled with training medians/modes.`
          );
        }
      } catch (err) {
        setBatchError(err instanceof Error ? err.message : 'Batch scoring failed.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleScoreCurrentDataset = () => {
    if (!bundle || rows.length === 0) return;
    setBatchError(null);
    const results = scoreTransactionsWithBundle(rows, bundle, thresholds, selectedModel);
    setBatchResults(results);
    setBatchFileName('Active loaded dataset');
  };

  if (!bundle) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center max-w-xl mx-auto mt-10">
        <h2 className="text-lg font-semibold text-slate-900">No trained fraud model found</h2>
        <p className="text-sm text-slate-600 mt-2">
          Train the classification models on a labeled transaction dataset before running single or batch predictions. FraudShield AI never uses placeholder or fabricated models.
        </p>
        <button
          type="button"
          onClick={() => onNavigate('training')}
          className="mt-5 inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors cursor-pointer"
        >
          <BrainCircuit className="w-4 h-4" />
          Go to Model Training
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Fraud Prediction</h1>
          <p className="text-sm text-slate-600 mt-1">
            Score single transactions manually or upload batch CSV files using identical training preprocessing.
          </p>
        </div>

        {/* Active model & threshold selector */}
        <div className="flex items-center gap-4 flex-wrap bg-white border border-slate-200 rounded-lg px-4 py-2.5">
          <label className="flex items-center gap-2 text-xs text-slate-600">
            <span className="font-medium">Model</span>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value as ModelKey)}
              className="border border-slate-300 rounded px-2 py-1 text-xs font-medium text-slate-900 bg-white"
            >
              {Object.values(bundle.evaluations).map((ev) => (
                <option key={ev.modelKey} value={ev.modelKey}>
                  {ev.displayName} {ev.modelKey === bundle.bestModelKey ? '(Best)' : ''}
                </option>
              ))}
            </select>
          </label>
          <label className="flex items-center gap-2 text-xs text-slate-600">
            <span className="font-medium">Threshold</span>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={thresholds.predictionThreshold}
              onChange={(e) =>
                onUpdateThresholds({ ...thresholds, predictionThreshold: Number(e.target.value) })
              }
              className="w-24 accent-blue-700"
            />
            <span className="font-mono tabular-nums font-semibold text-slate-900 w-9 text-right">
              {(thresholds.predictionThreshold * 100).toFixed(0)}%
            </span>
          </label>
        </div>
      </div>

      {/* Single Transaction Scoring */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <form
          onSubmit={handlePredictManual}
          className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Manual Transaction Input</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Features dynamically match the trained {bundle.metadata.featureCount}-feature pipeline
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleLoadPreset('legit')}
                className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded transition-colors cursor-pointer"
              >
                Sample Legit
              </button>
              <button
                type="button"
                onClick={() => handleLoadPreset('suspicious')}
                className="px-2.5 py-1 text-xs font-medium text-red-700 bg-red-50 hover:bg-red-100 rounded transition-colors cursor-pointer"
              >
                Sample Fraud
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
            {formFields.map((field) => (
              <label key={field.name} className="space-y-1">
                <span className="text-xs font-medium text-slate-600 truncate block" title={field.name}>
                  {field.name}
                </span>
                {field.kind === 'categorical' ? (
                  <select
                    value={manualValues[field.name] ?? field.defaultValue}
                    onChange={(e) =>
                      setManualValues({ ...manualValues, [field.name]: e.target.value })
                    }
                    className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded-md bg-white text-slate-900"
                  >
                    {(field.options ?? []).map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type={field.kind === 'numeric' ? 'number' : 'text'}
                    step="any"
                    value={manualValues[field.name] ?? field.defaultValue}
                    onChange={(e) =>
                      setManualValues({ ...manualValues, [field.name]: e.target.value })
                    }
                    className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600/30"
                  />
                )}
              </label>
            ))}
          </div>

          <div className="pt-2">
            <button
              type="submit"
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors cursor-pointer"
            >
              <ScanSearch className="w-4 h-4" />
              Run Fraud Prediction
            </button>
          </div>
        </form>

        {/* Manual Prediction Result Card */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 flex flex-col">
          <h2 className="text-base font-semibold text-slate-900 mb-4">Prediction Result</h2>
          {manualResult ? (
            <div className="space-y-5 flex-1">
              <div className="flex items-start justify-between gap-4 pb-4 border-b border-slate-200">
                <div>
                  <div className="text-xs text-slate-500">Fraud Risk Score</div>
                  <div
                    className={`text-4xl font-semibold font-mono tabular-nums mt-1 ${
                      manualResult.riskLevel === 'High'
                        ? 'text-red-700'
                        : manualResult.riskLevel === 'Medium'
                        ? 'text-amber-700'
                        : 'text-emerald-700'
                    }`}
                  >
                    {manualResult.riskScore}
                    <span className="text-base font-normal text-slate-400"> / 100</span>
                  </div>
                  <div className="text-xs font-semibold text-slate-700 mt-1">
                    {manualResult.riskLevel} Risk Tier
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xs text-slate-500">Fraud Probability</div>
                  <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                    {(manualResult.fraudProbability * 100).toFixed(1)}%
                  </div>
                  <div
                    className={`text-xs font-semibold mt-1 inline-flex items-center gap-1 ${
                      manualResult.predictionStatus === 'Fraudulent'
                        ? 'text-red-700'
                        : 'text-emerald-700'
                    }`}
                  >
                    {manualResult.predictionStatus === 'Fraudulent' ? (
                      <AlertTriangle className="w-3.5 h-3.5" />
                    ) : (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    )}
                    {manualResult.predictionStatus}
                  </div>
                </div>
              </div>

              {/* Risk Bar */}
              <div>
                <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className={`h-full transition-all duration-200 ${
                      manualResult.riskLevel === 'High'
                        ? 'bg-red-600'
                        : manualResult.riskLevel === 'Medium'
                        ? 'bg-amber-500'
                        : 'bg-emerald-600'
                    }`}
                    style={{ width: `${Math.max(2, manualResult.riskScore)}%` }}
                  />
                </div>
                <div className="flex justify-between text-[11px] font-mono text-slate-400 mt-1">
                  <span>0 (Low)</span>
                  <span>{thresholds.lowMax}</span>
                  <span>{thresholds.mediumMax}</span>
                  <span>100 (High)</span>
                </div>
              </div>

              <div className="bg-slate-50 border border-slate-200 rounded-md p-3.5 grid grid-cols-2 gap-3 text-xs">
                <div>
                  <div className="text-slate-500">Isolation Forest Score</div>
                  <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    {manualResult.iforestScore !== null ? manualResult.iforestScore.toFixed(4) : '—'}
                  </div>
                  <div className={manualResult.iforestAnomaly ? 'text-amber-700 font-medium' : 'text-slate-500'}>
                    {manualResult.iforestAnomaly ? 'Anomaly Flag' : 'Normal'}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">LOF Novelty Factor</div>
                  <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    {manualResult.lofScore !== null ? manualResult.lofScore.toFixed(3) : '—'}
                  </div>
                  <div className={manualResult.lofAnomaly ? 'text-amber-700 font-medium' : 'text-slate-500'}>
                    {manualResult.lofAnomaly ? 'Novelty Outlier' : 'Normal'}
                  </div>
                </div>
              </div>

              <div>
                <div className="text-xs font-semibold text-slate-900 mb-1.5">Relevant Risk Indicators</div>
                <ul className="space-y-1 text-xs text-slate-700">
                  {manualResult.riskIndicators.map((ind, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="text-slate-400">•</span>
                      <span>{ind}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          ) : (
            <div className="flex-1 flex items-center justify-center text-sm text-slate-500 border border-dashed border-slate-200 rounded-md p-6 text-center">
              Enter transaction details and run prediction to inspect fraud probability, risk score, and anomaly indicators.
            </div>
          )}
        </section>
      </div>

      {/* Batch Prediction Section */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Batch CSV Fraud Prediction</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {batchFileName
                ? `Showing ${batchResults.length} scored rows from ${batchFileName}`
                : 'Upload a CSV file containing multiple transactions or score the active loaded dataset.'}
            </p>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <input
              ref={fileRef}
              type="file"
              accept=".csv,text/csv"
              onChange={handleBatchUpload}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors cursor-pointer whitespace-nowrap"
            >
              <Upload className="w-3.5 h-3.5" />
              Upload Batch CSV
            </button>
            <button
              type="button"
              onClick={handleScoreCurrentDataset}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
            >
              Score Active Dataset
            </button>
            {batchResults.length > 0 && (
              <button
                type="button"
                onClick={() => exportPredictionsCSV(batchResults)}
                className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                Download CSV
              </button>
            )}
          </div>
        </div>

        {batchError && (
          <div className="px-5 py-3 bg-amber-50 border-b border-amber-200 text-xs text-amber-900">
            {batchError}
          </div>
        )}

        {batchResults.length > 0 ? (
          <div className="overflow-x-auto max-h-[380px] overflow-y-auto">
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <tr>
                  <th className="py-2.5 px-4">Transaction ID</th>
                  <th className="py-2.5 px-4 text-right">Amount</th>
                  <th className="py-2.5 px-4 text-right">Probability</th>
                  <th className="py-2.5 px-4 text-right">Risk Score</th>
                  <th className="py-2.5 px-4">Risk Tier</th>
                  <th className="py-2.5 px-4">Status</th>
                  <th className="py-2.5 px-4">Anomaly</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-[13px]">
                {batchResults
                  .slice()
                  .sort((a, b) => b.riskScore - a.riskScore)
                  .slice(0, 120)
                  .map((r) => (
                    <tr
                      key={`${r.transactionId}-${r.rowIndex}`}
                      onClick={() => onInspect(r)}
                      className="hover:bg-slate-50 cursor-pointer"
                    >
                      <td className="py-2 px-4 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                        {r.transactionId}
                      </td>
                      <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                        {r.amount !== null ? `$${r.amount.toFixed(2)}` : '—'}
                      </td>
                      <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                        {(r.fraudProbability * 100).toFixed(1)}%
                      </td>
                      <td
                        className={`py-2 px-4 text-right font-mono tabular-nums font-semibold whitespace-nowrap ${
                          r.riskLevel === 'High'
                            ? 'text-red-700'
                            : r.riskLevel === 'Medium'
                            ? 'text-amber-700'
                            : 'text-emerald-700'
                        }`}
                      >
                        {r.riskScore}
                      </td>
                      <td className="py-2 px-4 text-xs text-slate-700 whitespace-nowrap">{r.riskLevel}</td>
                      <td
                        className={`py-2 px-4 text-xs font-medium whitespace-nowrap ${
                          r.predictionStatus === 'Fraudulent' ? 'text-red-700' : 'text-emerald-700'
                        }`}
                      >
                        {r.predictionStatus}
                      </td>
                      <td className={`py-2 px-4 text-xs font-medium whitespace-nowrap ${r.anomalyDetected ? 'text-amber-700' : 'text-slate-500'}`}>
                        {r.anomalyDetected ? 'Outlier' : 'Normal'}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-8 text-center text-sm text-slate-500">
            No batch predictions yet. Upload a CSV or click Score Active Dataset.
          </div>
        )}
      </section>
    </div>
  );
};
