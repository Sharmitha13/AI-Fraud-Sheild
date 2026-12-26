import React, { useMemo, useRef, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
  LineChart,
  Line,
} from 'recharts';
import { BrainCircuit, Save, Download, Upload, Trash2, CheckCircle2, AlertCircle } from 'lucide-react';
import { downloadJSON } from '../../ml/csv';
import { trainFullSuite } from '../../ml/evaluation';
import { clearModelBundle, saveModelBundle, validateImportedBundle } from '../../ml/modelStore';
import type {
  ColumnMapping,
  DatasetInfo,
  ModelKey,
  RawRow,
  TrainedBundle,
  TrainingConfig,
} from '../../ml/types';

interface ModelTrainingPageProps {
  datasetInfo: DatasetInfo | null;
  headers: string[];
  rows: RawRow[];
  mapping: ColumnMapping;
  bundle: TrainedBundle | null;
  onTrained: (nextBundle: TrainedBundle) => void;
  onClearBundle: () => void;
}

export const ModelTrainingPage: React.FC<ModelTrainingPageProps> = ({
  datasetInfo,
  headers,
  rows,
  mapping,
  bundle,
  onTrained,
  onClearBundle,
}) => {
  const [config, setConfig] = useState<TrainingConfig>({
    testSize: 0.25,
    useSmote: true,
    smoteK: 5,
    cvFolds: 3,
    threshold: 0.5,
    randomSeed: 42,
    nEstimators: 28,
    maxDepth: 6,
  });
  const [isTraining, setIsTraining] = useState(false);
  const [progressStage, setProgressStage] = useState('');
  const [progressPct, setProgressPct] = useState(0);
  const [statusMsg, setStatusMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const [detailKey, setDetailKey] = useState<ModelKey>(bundle?.bestModelKey ?? 'gradient_boosting');
  const importRef = useRef<HTMLInputElement>(null);

  const handleTrainSuite = () => {
    setStatusMsg(null);
    if (!datasetInfo || rows.length === 0) {
      setStatusMsg({ type: 'err', text: 'Load a dataset first in Transaction Analysis.' });
      return;
    }
    if (!mapping.targetColumn) {
      setStatusMsg({
        type: 'err',
        text: 'No target label column mapped. Map a fraud target column for supervised training, or use Anomaly Detection for unlabeled data.',
      });
      return;
    }

    setIsTraining(true);
    setProgressStage('Initializing stratified training pipeline...');
    setProgressPct(5);

    setTimeout(() => {
      try {
        const result = trainFullSuite(
          datasetInfo.name,
          headers,
          rows,
          mapping,
          config,
          (stage, pct) => {
            setProgressStage(stage);
            setProgressPct(pct);
          }
        );
        onTrained(result);
        setDetailKey(result.bestModelKey);
        const saveRes = saveModelBundle(result);
        setStatusMsg({
          type: 'ok',
          text: `Trained all 3 classifiers + Isolation Forest + LOF (novelty=True). Best model: ${result.metadata.bestModelName}. ${saveRes.message}`,
        });
      } catch (err) {
        setStatusMsg({
          type: 'err',
          text: err instanceof Error ? err.message : 'Model training failed.',
        });
      } finally {
        setIsTraining(false);
        setProgressPct(0);
        setProgressStage('');
      }
    }, 30);
  };

  const handleSaveArtifacts = () => {
    if (!bundle) return;
    const res = saveModelBundle(bundle);
    setStatusMsg({ type: res.ok ? 'ok' : 'err', text: res.message });
  };

  const handleExportArtifacts = () => {
    if (!bundle) return;
    downloadJSON(bundle, 'fraudshield_model_artifacts.json');
    setStatusMsg({ type: 'ok', text: 'Exported complete model artifact bundle as JSON.' });
  };

  const handleImportArtifacts = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = validateImportedBundle(String(reader.result ?? ''));
        onTrained(parsed);
        setDetailKey(parsed.bestModelKey);
        saveModelBundle(parsed);
        setStatusMsg({
          type: 'ok',
          text: `Loaded artifact bundle: ${parsed.metadata.bestModelName} trained on ${parsed.metadata.datasetName}.`,
        });
      } catch (err) {
        setStatusMsg({
          type: 'err',
          text: err instanceof Error ? err.message : 'Failed to import model artifact file.',
        });
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleDeleteSaved = () => {
    clearModelBundle();
    onClearBundle();
    setStatusMsg({ type: 'ok', text: 'Cleared persisted model artifacts from local browser storage.' });
  };

  const evalList = useMemo(() => (bundle ? Object.values(bundle.evaluations) : []), [bundle]);

  const comparisonChartData = useMemo(
    () =>
      evalList.map((ev) => ({
        name: ev.displayName.replace('XGBoost-Style ', 'XGB '),
        Precision: Number((ev.precision * 100).toFixed(1)),
        Recall: Number((ev.recall * 100).toFixed(1)),
        F1: Number((ev.f1 * 100).toFixed(1)),
        'ROC-AUC': Number((ev.rocAuc * 100).toFixed(1)),
        'PR-AUC': Number((ev.prAuc * 100).toFixed(1)),
      })),
    [evalList]
  );

  const selectedEval = bundle ? bundle.evaluations[detailKey] ?? bundle.evaluations[bundle.bestModelKey] : null;

  const rocPlotData = useMemo(() => {
    if (!selectedEval) return [];
    return selectedEval.rocCurve.map((p) => ({
      fpr: Number(p.x.toFixed(3)),
      tpr: Number(p.y.toFixed(3)),
      baseline: Number(p.x.toFixed(3)),
    }));
  }, [selectedEval]);

  const prPlotData = useMemo(() => {
    if (!selectedEval) return [];
    return selectedEval.prCurve.map((p) => ({
      recall: Number(p.x.toFixed(3)),
      precision: Number(p.y.toFixed(3)),
    }));
  }, [selectedEval]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Model Training &amp; Performance
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Train Logistic Regression, Random Forest, and XGBoost-style GBDT with leak-free scaling and SMOTE inside training folds.
          </p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <input
            ref={importRef}
            type="file"
            accept=".json,application/json"
            onChange={handleImportArtifacts}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => importRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md cursor-pointer whitespace-nowrap"
          >
            <Upload className="w-3.5 h-3.5" />
            Load JSON
          </button>
          {bundle && (
            <>
              <button
                type="button"
                onClick={handleSaveArtifacts}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md cursor-pointer whitespace-nowrap"
              >
                <Save className="w-3.5 h-3.5" />
                Save Local
              </button>
              <button
                type="button"
                onClick={handleExportArtifacts}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                Export Artifacts
              </button>
              <button
                type="button"
                onClick={handleDeleteSaved}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-red-700 bg-white border border-slate-300 hover:bg-red-50 rounded-md cursor-pointer whitespace-nowrap"
                aria-label="Clear saved model artifacts"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </>
          )}
        </div>
      </div>

      {/* Training Controls */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4 items-end">
          <label className="space-y-1.5">
            <div className="flex justify-between text-xs font-medium text-slate-700">
              <span>Test Split Ratio</span>
              <span className="font-mono tabular-nums">{(config.testSize * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min="0.15"
              max="0.4"
              step="0.05"
              value={config.testSize}
              onChange={(e) => setConfig({ ...config, testSize: Number(e.target.value) })}
              className="w-full accent-blue-700"
            />
          </label>
          <label className="space-y-1.5">
            <div className="flex justify-between text-xs font-medium text-slate-700">
              <span>Prediction Threshold</span>
              <span className="font-mono tabular-nums">{(config.threshold * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min="0.2"
              max="0.8"
              step="0.05"
              value={config.threshold}
              onChange={(e) => setConfig({ ...config, threshold: Number(e.target.value) })}
              className="w-full accent-blue-700"
            />
          </label>
          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-700 block">Stratified CV Folds</span>
            <select
              value={config.cvFolds}
              onChange={(e) => setConfig({ ...config, cvFolds: Number(e.target.value) })}
              className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded-md bg-white text-slate-900"
            >
              <option value={0}>Hold-out Split Only</option>
              <option value={3}>3-Fold Stratified CV</option>
              <option value={5}>5-Fold Stratified CV</option>
            </select>
          </label>
          <label className="flex items-center gap-2 text-xs font-medium text-slate-700 pb-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={config.useSmote}
              onChange={(e) => setConfig({ ...config, useSmote: e.target.checked })}
              className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
            Apply SMOTE (k={config.smoteK}) to train fold
          </label>
          <button
            type="button"
            onClick={handleTrainSuite}
            disabled={isTraining}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <BrainCircuit className="w-4 h-4" />
            {isTraining ? 'Training Models...' : 'Train All 3 Models'}
          </button>
        </div>

        {isTraining && (
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs text-slate-600">
              <span>{progressStage}</span>
              <span className="font-mono tabular-nums">{progressPct}%</span>
            </div>
            <div className="h-1.5 bg-slate-100 rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-700 transition-all duration-150"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </div>
        )}

        {statusMsg && (
          <div
            className={`text-xs rounded-md px-3.5 py-2.5 border flex items-start gap-2 ${
              statusMsg.type === 'ok'
                ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                : 'bg-red-50 border-red-200 text-red-800'
            }`}
          >
            {statusMsg.type === 'ok' ? (
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
            ) : (
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            )}
            <span>{statusMsg.text}</span>
          </div>
        )}
      </section>

      {bundle && (
        <>
          {/* Best model banner */}
          <div className="bg-[#0B1628] text-slate-100 rounded-lg px-5 py-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div>
              <div className="text-xs text-blue-300 font-medium">Selected Best Model</div>
              <div className="text-lg font-semibold mt-0.5">{bundle.metadata.bestModelName}</div>
              <div className="text-xs text-slate-400 mt-1">
                {bundle.metadata.selectionCriteria} · SMOTE:{' '}
                {bundle.metadata.useSmote
                  ? `Enabled (+${bundle.metadata.smoteSyntheticCount} synthetic training samples)`
                  : 'Disabled'}
              </div>
            </div>
            <div className="flex items-center gap-6 font-mono tabular-nums text-sm">
              <div>
                <div className="text-[11px] font-sans text-slate-400">PR-AUC</div>
                <div className="font-semibold text-white">
                  {(bundle.evaluations[bundle.bestModelKey].prAuc * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-[11px] font-sans text-slate-400">Recall</div>
                <div className="font-semibold text-white">
                  {(bundle.evaluations[bundle.bestModelKey].recall * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-[11px] font-sans text-slate-400">ROC-AUC</div>
                <div className="font-semibold text-white">
                  {(bundle.evaluations[bundle.bestModelKey].rocAuc * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          </div>

          {/* Model Comparison Table + Grouped Bar Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden min-w-0">
              <div className="px-5 py-4 border-b border-slate-200">
                <h2 className="text-base font-semibold text-slate-900">Hold-Out Test Comparison</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Click any model row to inspect its ROC curve, PR curve, confusion matrix, and feature importance
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                    <tr>
                      <th className="py-2.5 px-4">Algorithm</th>
                      <th className="py-2.5 px-3 text-right">Acc.</th>
                      <th className="py-2.5 px-3 text-right">Prec.</th>
                      <th className="py-2.5 px-3 text-right">Recall</th>
                      <th className="py-2.5 px-3 text-right">F1</th>
                      <th className="py-2.5 px-3 text-right">ROC-AUC</th>
                      <th className="py-2.5 px-4 text-right">PR-AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-[13px]">
                    {evalList.map((ev) => {
                      const isBest = ev.modelKey === bundle.bestModelKey;
                      const isSelected = ev.modelKey === detailKey;
                      return (
                        <tr
                          key={ev.modelKey}
                          onClick={() => setDetailKey(ev.modelKey)}
                          className={`cursor-pointer transition-colors ${
                            isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                          }`}
                        >
                          <td className="py-3 px-4 whitespace-nowrap">
                            <span className="font-medium text-slate-900">{ev.displayName}</span>
                            {isBest && (
                              <span className="text-xs text-blue-700 font-medium"> · Best</span>
                            )}
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                            {(ev.accuracy * 100).toFixed(1)}%
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                            {(ev.precision * 100).toFixed(1)}%
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                            {(ev.recall * 100).toFixed(1)}%
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                            {(ev.f1 * 100).toFixed(1)}%
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                            {(ev.rocAuc * 100).toFixed(1)}%
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums font-semibold text-blue-700">
                            {(ev.prAuc * 100).toFixed(1)}%
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              {selectedEval?.cvMetrics && (
                <div className="px-5 py-3 bg-slate-50 border-t border-slate-200 text-xs text-slate-600 flex flex-wrap gap-x-5 gap-y-1 font-mono tabular-nums">
                  <span className="font-sans font-medium text-slate-700">
                    {selectedEval.cvMetrics.folds}-Fold Stratified CV ({selectedEval.displayName}):
                  </span>
                  <span>Recall {(selectedEval.cvMetrics.meanRecall * 100).toFixed(1)}%</span>
                  <span>Precision {(selectedEval.cvMetrics.meanPrecision * 100).toFixed(1)}%</span>
                  <span>F1 {(selectedEval.cvMetrics.meanF1 * 100).toFixed(1)}%</span>
                  <span>PR-AUC {(selectedEval.cvMetrics.meanPrAuc * 100).toFixed(1)}%</span>
                </div>
              )}
            </section>

            <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 min-w-0">
              <h2 className="text-base font-semibold text-slate-900 mb-3">Metric Comparison (%)</h2>
              <div className="h-[240px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={comparisonChartData} margin={{ top: 6, right: 8, left: -16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475569' }} tickLine={false} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#64748B' }} tickLine={false} axisLine={false} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0B1628',
                        border: '1px solid #1E293B',
                        borderRadius: '6px',
                        color: '#F8FAFC',
                        fontSize: '12px',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <Bar dataKey="Recall" fill="#DC2626" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Precision" fill="#1D4ED8" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="PR-AUC" fill="#0F766E" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          {selectedEval && (
            <>
              {/* Detailed Evaluation: ROC, PR Curves, Confusion Matrix */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <section className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 min-w-0">
                  <div className="mb-3">
                    <h3 className="text-sm font-semibold text-slate-900">
                      ROC Curve · {selectedEval.displayName}
                    </h3>
                    <p className="text-xs text-slate-500 font-mono tabular-nums mt-0.5">
                      AUC = {selectedEval.rocAuc.toFixed(4)}
                    </p>
                  </div>
                  <div className="h-[220px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={rocPlotData} margin={{ top: 5, right: 8, left: -18, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 10, fill: '#64748B' }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: '#64748B' }} />
                        <Tooltip contentStyle={{ fontSize: '11px' }} />
                        <Line type="monotone" dataKey="baseline" stroke="#94A3B8" strokeDasharray="4 4" dot={false} name="Random" />
                        <Line type="monotone" dataKey="tpr" stroke="#1D4ED8" strokeWidth={2.2} dot={false} name="TPR" />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </section>

                <section className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 min-w-0">
                  <div className="mb-3">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Precision-Recall Curve · {selectedEval.displayName}
                    </h3>
                    <p className="text-xs text-slate-500 font-mono tabular-nums mt-0.5">
                      PR-AUC = {selectedEval.prAuc.toFixed(4)}
                    </p>
                  </div>
                  <div className="h-[220px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={prPlotData} margin={{ top: 5, right: 8, left: -18, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="recall" type="number" domain={[0, 1]} tick={{ fontSize: 10, fill: '#64748B' }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: '#64748B' }} />
                        <Tooltip contentStyle={{ fontSize: '11px' }} />
                        <Line type="monotone" dataKey="precision" stroke="#0F766E" strokeWidth={2.2} dot={false} name="Precision" />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </section>

                {/* Confusion Matrix */}
                <section className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5">
                  <h3 className="text-sm font-semibold text-slate-900 mb-3">
                    Confusion Matrix (n={selectedEval.testSamples})
                  </h3>
                  <div className="grid grid-cols-2 gap-2.5 text-center">
                    <div className="bg-emerald-50 border border-emerald-200 rounded-md p-4">
                      <div className="text-[11px] font-medium text-emerald-800">True Negative (TN)</div>
                      <div className="text-2xl font-semibold font-mono tabular-nums text-emerald-900 mt-1">
                        {selectedEval.confusionMatrix.tn}
                      </div>
                      <div className="text-[11px] text-emerald-700 mt-0.5">Correct Legit</div>
                    </div>
                    <div className="bg-amber-50 border border-amber-200 rounded-md p-4">
                      <div className="text-[11px] font-medium text-amber-800">False Positive (FP)</div>
                      <div className="text-2xl font-semibold font-mono tabular-nums text-amber-900 mt-1">
                        {selectedEval.confusionMatrix.fp}
                      </div>
                      <div className="text-[11px] text-amber-700 mt-0.5">False Alarm</div>
                    </div>
                    <div className="bg-red-50 border border-red-200 rounded-md p-4">
                      <div className="text-[11px] font-medium text-red-800">False Negative (FN)</div>
                      <div className="text-2xl font-semibold font-mono tabular-nums text-red-900 mt-1">
                        {selectedEval.confusionMatrix.fn}
                      </div>
                      <div className="text-[11px] text-red-700 mt-0.5">Missed Fraud</div>
                    </div>
                    <div className="bg-blue-50 border border-blue-200 rounded-md p-4">
                      <div className="text-[11px] font-medium text-blue-800">True Positive (TP)</div>
                      <div className="text-2xl font-semibold font-mono tabular-nums text-blue-900 mt-1">
                        {selectedEval.confusionMatrix.tp}
                      </div>
                      <div className="text-[11px] text-blue-700 mt-0.5">Caught Fraud</div>
                    </div>
                  </div>
                </section>
              </div>

              {/* Classification Report + Feature Importance */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg overflow-hidden">
                  <div className="px-5 py-4 border-b border-slate-200">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Classification Report · {selectedEval.displayName}
                    </h3>
                  </div>
                  <table className="w-full text-left border-collapse text-[13px]">
                    <thead className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                      <tr>
                        <th className="py-2.5 px-4">Class</th>
                        <th className="py-2.5 px-3 text-right">Precision</th>
                        <th className="py-2.5 px-3 text-right">Recall</th>
                        <th className="py-2.5 px-3 text-right">F1</th>
                        <th className="py-2.5 px-4 text-right">Support</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {selectedEval.classificationReport.map((row) => (
                        <tr key={row.label}>
                          <td className="py-2.5 px-4 font-sans font-medium text-slate-800">{row.label}</td>
                          <td className="py-2.5 px-3 text-right text-slate-700">{row.precision.toFixed(3)}</td>
                          <td className="py-2.5 px-3 text-right text-slate-700">{row.recall.toFixed(3)}</td>
                          <td className="py-2.5 px-3 text-right text-slate-700">{row.f1.toFixed(3)}</td>
                          <td className="py-2.5 px-4 text-right text-slate-600">{row.support}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </section>

                <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5 min-w-0">
                  <div className="mb-3">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Top Feature Importance · {selectedEval.displayName}
                    </h3>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Normalized contribution weights across engineered and encoded features
                    </p>
                  </div>
                  <div className="h-[260px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={selectedEval.featureImportance.slice(0, 10).map((f) => ({
                          feature: f.feature.length > 22 ? `${f.feature.slice(0, 20)}…` : f.feature,
                          importance: Number((f.importance * 100).toFixed(2)),
                        }))}
                        layout="vertical"
                        margin={{ top: 4, right: 16, left: 20, bottom: 0 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                        <XAxis type="number" tick={{ fontSize: 10, fill: '#64748B' }} unit="%" />
                        <YAxis type="category" dataKey="feature" width={135} tick={{ fontSize: 11, fill: '#334155' }} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0B1628',
                            border: '1px solid #1E293B',
                            borderRadius: '6px',
                            color: '#F8FAFC',
                            fontSize: '12px',
                          }}
                        />
                        <Bar dataKey="importance" name="Importance (%)" fill="#1D4ED8" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </section>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
};
