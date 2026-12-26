import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from 'recharts';
import { Download, Radar } from 'lucide-react';
import { KpiCard } from '../KpiCard';
import { trainIsolationForest, trainLOFNovelty } from '../../ml/anomaly';
import { fitFeaturePipeline, transformWithPipeline } from '../../ml/featureEngineering';
import { exportAnomaliesCSV } from '../../ml/reports';
import { buildAnomalyResults } from '../../ml/riskScoring';
import type {
  AnomalyRowResult,
  ColumnMapping,
  IsolationForestModel,
  LOFModel,
  RawRow,
} from '../../ml/types';

interface AnomalyDetectionPageProps {
  headers: string[];
  rows: RawRow[];
  mapping: ColumnMapping;
  iforest: IsolationForestModel | null;
  lofModel: LOFModel | null;
  onTrainedAnomaly: (
    nextIforest: IsolationForestModel,
    nextLof: LOFModel,
    results: AnomalyRowResult[]
  ) => void;
  anomalyResults: AnomalyRowResult[];
}

export const AnomalyDetectionPage: React.FC<AnomalyDetectionPageProps> = ({
  headers,
  rows,
  mapping,
  iforest,
  lofModel,
  onTrainedAnomaly,
  anomalyResults,
}) => {
  const [contamination, setContamination] = useState(0.08);
  const [nEstimators, setNEstimators] = useState(80);
  const [lofK, setLofK] = useState(15);
  const [filterMode, setFilterMode] = useState<'all' | 'either' | 'iforest' | 'lof' | 'both'>('either');
  const [isTraining, setIsTraining] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleTrain = () => {
    setError(null);
    if (rows.length < 15) {
      setError('Need at least 15 transactions to train Isolation Forest and LOF novelty detector.');
      return;
    }
    setIsTraining(true);
    setTimeout(() => {
      try {
        const pipe = fitFeaturePipeline(headers, rows, mapping);
        if (pipe.featureNames.length === 0) {
          throw new Error('No usable numeric or categorical features available.');
        }
        const { X } = transformWithPipeline(rows, pipe);
        const newIF = trainIsolationForest(X, pipe.featureNames, {
          nEstimators,
          contamination,
          seed: 707,
        });
        const newLOF = trainLOFNovelty(X, pipe.featureNames, {
          k: Math.min(lofK, Math.max(2, X.length - 1)),
          contamination,
        });
        const scored = buildAnomalyResults(rows, X, mapping, newIF, newLOF);
        onTrainedAnomaly(newIF, newLOF, scored);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Anomaly detection training failed.');
      } finally {
        setIsTraining(false);
      }
    }, 30);
  };

  const summary = useMemo(() => {
    const total = anomalyResults.length;
    const ifCount = anomalyResults.filter((r) => r.iforestAnomaly).length;
    const lofCount = anomalyResults.filter((r) => r.lofAnomaly).length;
    const bothCount = anomalyResults.filter((r) => r.iforestAnomaly && r.lofAnomaly).length;
    const anyCount = anomalyResults.filter((r) => r.combinedAnomaly).length;
    return { total, ifCount, lofCount, bothCount, anyCount };
  }, [anomalyResults]);

  const scatterNormal = useMemo(
    () =>
      anomalyResults
        .filter((r) => !r.combinedAnomaly)
        .map((r) => ({
          x: Number(r.iforestScore.toFixed(4)),
          y: Number(Math.min(5, r.lofScore).toFixed(3)),
          id: r.transactionId,
          amount: r.amount,
        })),
    [anomalyResults]
  );

  const scatterAnom = useMemo(
    () =>
      anomalyResults
        .filter((r) => r.combinedAnomaly)
        .map((r) => ({
          x: Number(r.iforestScore.toFixed(4)),
          y: Number(Math.min(5, r.lofScore).toFixed(3)),
          id: r.transactionId,
          amount: r.amount,
        })),
    [anomalyResults]
  );

  const filteredTable = useMemo(() => {
    return anomalyResults
      .filter((r) => {
        if (filterMode === 'all') return true;
        if (filterMode === 'either') return r.combinedAnomaly;
        if (filterMode === 'iforest') return r.iforestAnomaly;
        if (filterMode === 'lof') return r.lofAnomaly;
        return r.iforestAnomaly && r.lofAnomaly;
      })
      .sort((a, b) => b.iforestScore - a.iforestScore)
      .slice(0, 100);
  }, [anomalyResults, filterMode]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Anomaly Detection</h1>
          <p className="text-sm text-slate-600 mt-1">
            Unsupervised outlier detection using Isolation Forest and Local Outlier Factor (configured with novelty detection for unseen transactions).
          </p>
        </div>
        {anomalyResults.length > 0 && (
          <button
            type="button"
            onClick={() => exportAnomaliesCSV(anomalyResults)}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Export Anomaly CSV
          </button>
        )}
      </div>

      {/* Sensitivity & Training Controls */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-5 items-end">
          <label className="space-y-1.5">
            <div className="flex justify-between text-xs font-medium text-slate-700">
              <span>Sensitivity (Contamination)</span>
              <span className="font-mono tabular-nums">{(contamination * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min="0.02"
              max="0.25"
              step="0.01"
              value={contamination}
              onChange={(e) => setContamination(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </label>
          <label className="space-y-1.5">
            <div className="flex justify-between text-xs font-medium text-slate-700">
              <span>Isolation Trees</span>
              <span className="font-mono tabular-nums">{nEstimators}</span>
            </div>
            <input
              type="range"
              min="30"
              max="140"
              step="10"
              value={nEstimators}
              onChange={(e) => setNEstimators(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </label>
          <label className="space-y-1.5">
            <div className="flex justify-between text-xs font-medium text-slate-700">
              <span>LOF Neighbors (k)</span>
              <span className="font-mono tabular-nums">{lofK}</span>
            </div>
            <input
              type="range"
              min="5"
              max="30"
              step="1"
              value={lofK}
              onChange={(e) => setLofK(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </label>
          <div>
            <button
              type="button"
              onClick={handleTrain}
              disabled={isTraining || rows.length === 0}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
            >
              <Radar className="w-4 h-4" />
              {isTraining ? 'Training Detectors...' : 'Train Anomaly Models'}
            </button>
          </div>
        </div>
        {error && (
          <div className="mt-3 text-xs text-red-700 bg-red-50 border border-red-200 rounded-md px-3 py-2">
            {error}
          </div>
        )}
        <p className="text-xs text-slate-500 mt-3">
          Note: Works with or without fraud labels (unsupervised mode). Anomaly scores quantify structural isolation and local density deviation—not calibrated fraud probabilities.
        </p>
      </section>

      {/* Summary KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard
          label="Transactions Evaluated"
          value={summary.total.toLocaleString()}
          detail={iforest ? `IF thresh ${iforest.scoreThreshold.toFixed(3)}` : 'Not trained'}
        />
        <KpiCard
          label="Isolation Forest Outliers"
          value={summary.ifCount.toLocaleString()}
          detail="Path-length anomaly detector"
          tone={summary.ifCount > 0 ? 'warning' : 'default'}
        />
        <KpiCard
          label="LOF Novelty Outliers"
          value={summary.lofCount.toLocaleString()}
          detail={lofModel ? `k=${lofModel.k} · thresh ${lofModel.scoreThreshold.toFixed(2)}` : 'novelty=True'}
          tone={summary.lofCount > 0 ? 'warning' : 'default'}
        />
        <KpiCard
          label="Consensus Outliers (Both)"
          value={summary.bothCount.toLocaleString()}
          detail={`${summary.anyCount} flagged by either model`}
          tone={summary.bothCount > 0 ? 'danger' : 'default'}
        />
      </div>

      {/* Scatter Plot */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Isolation Score vs. LOF Novelty Factor</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Dashed reference lines show calibrated thresholds at {(contamination * 100).toFixed(0)}% contamination (LOF capped at 5.0 for readability)
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs text-slate-600">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-blue-600 inline-block" /> Normal
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-600 inline-block" /> Anomaly
            </span>
          </div>
        </div>

        {anomalyResults.length > 0 ? (
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 16, left: -10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  type="number"
                  dataKey="x"
                  name="Isolation Forest Score"
                  domain={['auto', 'auto']}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  name="LOF Factor"
                  domain={[0.5, 'auto']}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                />
                <ZAxis range={[36, 36]} />
                {iforest && (
                  <ReferenceLine
                    x={iforest.scoreThreshold}
                    stroke="#DC2626"
                    strokeDasharray="4 4"
                    label={{ value: 'IF Threshold', position: 'insideTopRight', fontSize: 10, fill: '#DC2626' }}
                  />
                )}
                {lofModel && (
                  <ReferenceLine
                    y={Math.min(5, lofModel.scoreThreshold)}
                    stroke="#D97706"
                    strokeDasharray="4 4"
                    label={{ value: 'LOF Threshold', position: 'insideBottomRight', fontSize: 10, fill: '#D97706' }}
                  />
                )}
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  contentStyle={{
                    backgroundColor: '#0B1628',
                    border: '1px solid #1E293B',
                    borderRadius: '6px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                />
                <Scatter name="Normal" data={scatterNormal} fill="#2563EB" fillOpacity={0.55} />
                <Scatter name="Anomaly" data={scatterAnom} fill="#D97706" fillOpacity={0.9} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="h-[260px] flex items-center justify-center text-sm text-slate-500 border border-dashed border-slate-200 rounded-md">
            Click Train Anomaly Models to compute Isolation Forest and LOF novelty scores.
          </div>
        )}
      </section>

      {/* Suspicious Records Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Suspicious Transaction Records</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Showing {filteredTable.length} matching records sorted by Isolation Forest score
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md overflow-x-auto">
            {[
              { id: 'either', label: 'Any Outlier' },
              { id: 'both', label: 'Both Models' },
              { id: 'iforest', label: 'IF Only' },
              { id: 'lof', label: 'LOF Only' },
              { id: 'all', label: 'All' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilterMode(tab.id as typeof filterMode)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                  filterMode === tab.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
        {filteredTable.length > 0 ? (
          <div className="overflow-x-auto max-h-[380px] overflow-y-auto">
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <tr>
                  <th className="py-2.5 px-4">Transaction ID</th>
                  <th className="py-2.5 px-4 text-right">Amount</th>
                  <th className="py-2.5 px-4 text-right">IF Score</th>
                  <th className="py-2.5 px-4">IF Label</th>
                  <th className="py-2.5 px-4 text-right">LOF Factor</th>
                  <th className="py-2.5 px-4">LOF Label</th>
                  <th className="py-2.5 px-4">Actual Label</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-[13px]">
                {filteredTable.map((r) => (
                  <tr key={`${r.transactionId}-${r.rowIndex}`} className="hover:bg-slate-50">
                    <td className="py-2 px-4 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                      {r.transactionId}
                    </td>
                    <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {r.amount !== null ? `$${r.amount.toFixed(2)}` : '—'}
                    </td>
                    <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-800 whitespace-nowrap">
                      {r.iforestScore.toFixed(4)}
                    </td>
                    <td className={`py-2 px-4 text-xs font-medium whitespace-nowrap ${r.iforestAnomaly ? 'text-amber-700' : 'text-slate-500'}`}>
                      {r.iforestAnomaly ? 'Anomaly' : 'Normal'}
                    </td>
                    <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-800 whitespace-nowrap">
                      {r.lofScore.toFixed(3)}
                    </td>
                    <td className={`py-2 px-4 text-xs font-medium whitespace-nowrap ${r.lofAnomaly ? 'text-amber-700' : 'text-slate-500'}`}>
                      {r.lofAnomaly ? 'Novelty Outlier' : 'Normal'}
                    </td>
                    <td className="py-2 px-4 text-xs text-slate-600 whitespace-nowrap">
                      {r.actualLabel === null ? 'Unlabeled' : r.actualLabel === 1 ? 'Fraud (1)' : 'Legit (0)'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-8 text-center text-sm text-slate-500">
            No transactions match the selected anomaly filter.
          </div>
        )}
      </section>
    </div>
  );
};
