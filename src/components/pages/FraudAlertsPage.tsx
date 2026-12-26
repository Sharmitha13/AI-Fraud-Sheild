import React, { useMemo, useState } from 'react';
import { Download, BrainCircuit } from 'lucide-react';
import { KpiCard } from '../KpiCard';
import { exportPredictionsCSV } from '../../ml/reports';
import type { AppPage, RiskThresholds, ScoredTransaction } from '../../ml/types';

interface FraudAlertsPageProps {
  scored: ScoredTransaction[];
  thresholds: RiskThresholds;
  onUpdateThresholds: (next: RiskThresholds) => void;
  onInspect: (tx: ScoredTransaction) => void;
  onNavigate: (page: AppPage) => void;
}

type AlertFilter = 'all' | 'high' | 'medium' | 'low' | 'fraud' | 'anomaly';

export const FraudAlertsPage: React.FC<FraudAlertsPageProps> = ({
  scored,
  thresholds,
  onUpdateThresholds,
  onInspect,
  onNavigate,
}) => {
  const [filter, setFilter] = useState<AlertFilter>('high');
  const [search, setSearch] = useState('');

  const counts = useMemo(() => {
    return {
      all: scored.length,
      high: scored.filter((s) => s.riskLevel === 'High').length,
      medium: scored.filter((s) => s.riskLevel === 'Medium').length,
      low: scored.filter((s) => s.riskLevel === 'Low').length,
      fraud: scored.filter((s) => s.predictionStatus === 'Fraudulent').length,
      anomaly: scored.filter((s) => s.anomalyDetected).length,
    };
  }, [scored]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return scored
      .filter((s) => {
        if (filter === 'high' && s.riskLevel !== 'High') return false;
        if (filter === 'medium' && s.riskLevel !== 'Medium') return false;
        if (filter === 'low' && s.riskLevel !== 'Low') return false;
        if (filter === 'fraud' && s.predictionStatus !== 'Fraudulent') return false;
        if (filter === 'anomaly' && !s.anomalyDetected) return false;
        if (q) {
          return (
            s.transactionId.toLowerCase().includes(q) ||
            s.alertDescription.toLowerCase().includes(q) ||
            (s.customerId ?? '').toLowerCase().includes(q)
          );
        }
        return true;
      })
      .sort((a, b) => b.riskScore - a.riskScore);
  }, [scored, filter, search]);

  if (scored.length === 0) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center max-w-xl mx-auto mt-10">
        <h2 className="text-lg font-semibold text-slate-900">No prediction alerts generated yet</h2>
        <p className="text-sm text-slate-600 mt-2">
          Train the fraud detection models to score your dataset and generate real alerts across Low, Medium, and High risk tiers.
        </p>
        <button
          type="button"
          onClick={() => onNavigate('training')}
          className="mt-5 inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors cursor-pointer"
        >
          <BrainCircuit className="w-4 h-4" />
          Train Models
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Fraud Alerts</h1>
          <p className="text-sm text-slate-600 mt-1">
            Alerts generated directly from supervised fraud probabilities and unsupervised anomaly flags.
          </p>
        </div>
        <button
          type="button"
          onClick={() => exportPredictionsCSV(filtered, `fraudshield_alerts_${filter}.csv`)}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
        >
          <Download className="w-3.5 h-3.5" />
          Export Filtered Alerts
        </button>
      </div>

      {/* Configurable Risk Level Thresholds */}
      <section className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center gap-6 text-xs">
        <div className="font-semibold text-slate-900">Risk Tier Cutoffs</div>
        <label className="flex items-center gap-2 text-slate-700">
          <span>Low max</span>
          <input
            type="number"
            min={5}
            max={Math.min(60, thresholds.mediumMax - 5)}
            value={thresholds.lowMax}
            onChange={(e) => {
              const val = Math.max(5, Math.min(thresholds.mediumMax - 5, Number(e.target.value) || 29));
              onUpdateThresholds({ ...thresholds, lowMax: val });
            }}
            className="w-16 px-2 py-1 border border-slate-300 rounded font-mono tabular-nums text-slate-900"
          />
          <span className="text-slate-400 font-mono">0–{thresholds.lowMax}</span>
        </label>
        <label className="flex items-center gap-2 text-slate-700">
          <span>Medium max</span>
          <input
            type="number"
            min={Math.max(20, thresholds.lowMax + 5)}
            max={95}
            value={thresholds.mediumMax}
            onChange={(e) => {
              const val = Math.max(thresholds.lowMax + 5, Math.min(95, Number(e.target.value) || 69));
              onUpdateThresholds({ ...thresholds, mediumMax: val });
            }}
            className="w-16 px-2 py-1 border border-slate-300 rounded font-mono tabular-nums text-slate-900"
          />
          <span className="text-slate-400 font-mono">
            {thresholds.lowMax + 1}–{thresholds.mediumMax} (High: {thresholds.mediumMax + 1}–100)
          </span>
        </label>
        <label className="flex items-center gap-2 text-slate-700 ml-auto">
          <span>Decision threshold</span>
          <input
            type="range"
            min={0.1}
            max={0.9}
            step={0.05}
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
      </section>

      <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
        <KpiCard label="High Risk" value={counts.high.toLocaleString()} detail={`${thresholds.mediumMax + 1}–100 score`} tone="danger" />
        <KpiCard label="Medium Risk" value={counts.medium.toLocaleString()} detail={`${thresholds.lowMax + 1}–${thresholds.mediumMax} score`} tone="warning" />
        <KpiCard label="Low Risk" value={counts.low.toLocaleString()} detail={`0–${thresholds.lowMax} score`} tone="success" />
        <KpiCard label="Predicted Fraud" value={counts.fraud.toLocaleString()} detail={`Prob ≥ ${(thresholds.predictionThreshold * 100).toFixed(0)}%`} tone="danger" />
        <KpiCard label="Anomalous" value={counts.anomaly.toLocaleString()} detail="IF or LOF outlier" tone="accent" />
      </div>

      {/* Filter bar + Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md overflow-x-auto">
            {(
              [
                { id: 'high', label: `High (${counts.high})` },
                { id: 'medium', label: `Medium (${counts.medium})` },
                { id: 'low', label: `Low (${counts.low})` },
                { id: 'fraud', label: `Fraudulent (${counts.fraud})` },
                { id: 'anomaly', label: `Anomalous (${counts.anomaly})` },
                { id: 'all', label: `All (${counts.all})` },
              ] as { id: AlertFilter; label: string }[]
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
                className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                  filter === tab.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter by Transaction ID, customer, or reason..."
            className="px-3 py-1.5 text-xs border border-slate-300 rounded-md w-full lg:w-72 focus:outline-none focus:ring-2 focus:ring-blue-600/30"
          />
        </div>

        {filtered.length > 0 ? (
          <div className="overflow-x-auto max-h-[500px] overflow-y-auto">
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <tr>
                  <th className="py-2.5 px-4">Transaction ID</th>
                  <th className="py-2.5 px-3 text-right">Amount</th>
                  <th className="py-2.5 px-3 text-right">Fraud Prob.</th>
                  <th className="py-2.5 px-3 text-right">Risk Score</th>
                  <th className="py-2.5 px-3">Risk Level</th>
                  <th className="py-2.5 px-3">Status</th>
                  <th className="py-2.5 px-3">Anomaly</th>
                  <th className="py-2.5 px-4">Alert Description</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-[13px]">
                {filtered.slice(0, 150).map((item) => (
                  <tr
                    key={`${item.transactionId}-${item.rowIndex}`}
                    onClick={() => onInspect(item)}
                    className="hover:bg-slate-50 cursor-pointer transition-colors"
                  >
                    <td className="py-2.5 px-4 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                      {item.transactionId}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {item.amount !== null ? `$${item.amount.toFixed(2)}` : '—'}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {(item.fraudProbability * 100).toFixed(1)}%
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right font-mono tabular-nums font-semibold whitespace-nowrap ${
                        item.riskLevel === 'High'
                          ? 'text-red-700'
                          : item.riskLevel === 'Medium'
                          ? 'text-amber-700'
                          : 'text-emerald-700'
                      }`}
                    >
                      {item.riskScore}
                    </td>
                    <td className="py-2.5 px-3 text-xs font-medium text-slate-700 whitespace-nowrap">
                      {item.riskLevel}
                    </td>
                    <td
                      className={`py-2.5 px-3 text-xs font-medium whitespace-nowrap ${
                        item.predictionStatus === 'Fraudulent' ? 'text-red-700' : 'text-emerald-700'
                      }`}
                    >
                      {item.predictionStatus}
                    </td>
                    <td
                      className={`py-2.5 px-3 text-xs font-medium whitespace-nowrap ${
                        item.anomalyDetected ? 'text-amber-700' : 'text-slate-500'
                      }`}
                    >
                      {item.anomalyDetected ? 'Outlier' : 'Normal'}
                    </td>
                    <td className="py-2.5 px-4 text-xs text-slate-600 max-w-xs truncate">
                      {item.alertDescription}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-10 text-center text-sm text-slate-500">
            No alerts match the selected filter and search query.
          </div>
        )}
      </section>
    </div>
  );
};
