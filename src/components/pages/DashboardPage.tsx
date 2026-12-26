import React, { useMemo } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  AreaChart,
  Area,
  Cell,
} from 'recharts';
import { ArrowRight, Upload, BrainCircuit } from 'lucide-react';
import { KpiCard } from '../KpiCard';
import type { AppPage, DatasetInfo, RiskThresholds, ScoredTransaction, TrainedBundle } from '../../ml/types';

interface DashboardPageProps {
  datasetInfo: DatasetInfo | null;
  scored: ScoredTransaction[];
  bundle: TrainedBundle | null;
  thresholds: RiskThresholds;
  onNavigate: (page: AppPage) => void;
  onInspect: (tx: ScoredTransaction) => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  datasetInfo,
  scored,
  bundle,
  thresholds,
  onNavigate,
  onInspect,
}) => {
  const stats = useMemo(() => {
    const total = scored.length > 0 ? scored.length : datasetInfo?.rowCount ?? 0;
    const hasPredictions = scored.length > 0;

    const fraudulent = hasPredictions
      ? scored.filter((s) => s.predictionStatus === 'Fraudulent').length
      : datasetInfo?.classDistribution.fraudCount ?? 0;
    const legitimate = hasPredictions
      ? scored.filter((s) => s.predictionStatus === 'Legitimate').length
      : datasetInfo?.classDistribution.legitCount ?? 0;
    const highRisk = hasPredictions ? scored.filter((s) => s.riskLevel === 'High').length : 0;
    const suspicious = hasPredictions
      ? scored.filter((s) => s.anomalyDetected || s.riskLevel === 'High' || s.predictionStatus === 'Fraudulent').length
      : 0;
    const anomalousOnly = hasPredictions ? scored.filter((s) => s.anomalyDetected).length : 0;
    const fraudPct = total > 0 ? (fraudulent / total) * 100 : 0;
    const flaggedVolume = hasPredictions
      ? scored
          .filter((s) => s.predictionStatus === 'Fraudulent')
          .reduce((a, b) => a + (b.amount ?? 0), 0)
      : 0;

    return {
      total,
      fraudulent,
      legitimate,
      highRisk,
      suspicious,
      anomalousOnly,
      fraudPct,
      flaggedVolume,
      hasPredictions,
    };
  }, [scored, datasetInfo]);

  const distributionData = useMemo(() => {
    return [
      { name: 'Legitimate', count: stats.legitimate, fill: '#16A34A' },
      { name: 'Fraudulent', count: stats.fraudulent, fill: '#DC2626' },
      ...(stats.hasPredictions
        ? [{ name: 'Anomalous', count: stats.anomalousOnly, fill: '#D97706' }]
        : []),
    ];
  }, [stats]);

  const riskHistogram = useMemo(() => {
    const buckets = [
      { range: '0–19', count: 0, tone: 'low' },
      { range: '20–29', count: 0, tone: 'low' },
      { range: '30–49', count: 0, tone: 'mid' },
      { range: '50–69', count: 0, tone: 'mid' },
      { range: '70–84', count: 0, tone: 'high' },
      { range: '85–100', count: 0, tone: 'high' },
    ];
    for (const s of scored) {
      if (s.riskScore < 20) buckets[0].count++;
      else if (s.riskScore < 30) buckets[1].count++;
      else if (s.riskScore < 50) buckets[2].count++;
      else if (s.riskScore < 70) buckets[3].count++;
      else if (s.riskScore < 85) buckets[4].count++;
      else buckets[5].count++;
    }
    return buckets;
  }, [scored]);

  const trendData = useMemo(() => {
    if (scored.length === 0) return [];
    const byDay = new Map<string, { date: string; total: number; fraudulent: number; volume: number }>();
    for (const s of scored) {
      if (!s.timestamp) continue;
      const ms = Date.parse(s.timestamp);
      if (!Number.isFinite(ms)) continue;
      const dayKey = new Date(ms).toISOString().slice(0, 10);
      const entry = byDay.get(dayKey) ?? { date: dayKey.slice(5), total: 0, fraudulent: 0, volume: 0 };
      entry.total += 1;
      if (s.predictionStatus === 'Fraudulent') entry.fraudulent += 1;
      entry.volume += s.amount ?? 0;
      byDay.set(dayKey, entry);
    }
    return Array.from(byDay.entries())
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([, val]) => val);
  }, [scored]);

  const recentAlerts = useMemo(() => {
    return scored
      .filter((s) => s.predictionStatus === 'Fraudulent' || s.riskLevel === 'High' || s.anomalyDetected)
      .sort((a, b) => {
        if (b.riskScore !== a.riskScore) return b.riskScore - a.riskScore;
        return (b.timestamp ?? '').localeCompare(a.timestamp ?? '');
      })
      .slice(0, 8);
  }, [scored]);

  if (!datasetInfo) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center max-w-xl mx-auto mt-10">
        <h2 className="text-lg font-semibold text-slate-900">No transaction dataset loaded</h2>
        <p className="text-sm text-slate-600 mt-2">
          Upload a transaction CSV or load the bundled sample dataset to analyze activity, train models, and monitor fraud alerts.
        </p>
        <button
          type="button"
          onClick={() => onNavigate('analysis')}
          className="mt-5 inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors cursor-pointer"
        >
          <Upload className="w-4 h-4" />
          Go to Transaction Analysis
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Contextual header summary (no pill badges) */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Security Overview</h1>
          <p className="text-sm text-slate-600 mt-1 flex items-center gap-2 flex-wrap">
            <span>{datasetInfo.name}</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums">{stats.total.toLocaleString()} transactions</span>
            {bundle && (
              <>
                <span aria-hidden="true">·</span>
                <span>Model: {bundle.metadata.bestModelName}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  Threshold {(thresholds.predictionThreshold * 100).toFixed(0)}%
                </span>
              </>
            )}
          </p>
        </div>
        <div className="flex items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate('training')}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <BrainCircuit className="w-3.5 h-3.5" />
            {bundle ? 'Retrain Models' : 'Train Models'}
          </button>
          <button
            type="button"
            onClick={() => onNavigate('prediction')}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            Score Transaction
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* KPI Strip — dynamically calculated from actual loaded data and predictions */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-4">
        <KpiCard
          label="Total Analyzed"
          value={stats.total.toLocaleString()}
          detail={`${datasetInfo.columnCount} features`}
        />
        <KpiCard
          label={stats.hasPredictions ? 'Predicted Fraud' : 'Labeled Fraud'}
          value={stats.fraudulent.toLocaleString()}
          detail={
            stats.hasPredictions
              ? `$${stats.flaggedVolume.toLocaleString(undefined, { maximumFractionDigits: 0 })} flagged`
              : 'From target column'
          }
          tone="danger"
        />
        <KpiCard
          label={stats.hasPredictions ? 'Predicted Legitimate' : 'Labeled Legitimate'}
          value={stats.legitimate.toLocaleString()}
          detail={`${(100 - stats.fraudPct).toFixed(1)}% of total`}
          tone="success"
        />
        <KpiCard
          label="Fraud Rate"
          value={`${stats.fraudPct.toFixed(2)}%`}
          detail={stats.hasPredictions ? 'Model prediction share' : 'Dataset prevalence'}
          tone={stats.fraudPct > 10 ? 'danger' : 'accent'}
        />
        <KpiCard
          label="High-Risk (70–100)"
          value={stats.hasPredictions ? stats.highRisk.toLocaleString() : '—'}
          detail={stats.hasPredictions ? 'Immediate review tier' : 'Train model to score'}
          tone={stats.highRisk > 0 ? 'danger' : 'default'}
        />
        <KpiCard
          label="Suspicious Total"
          value={stats.hasPredictions ? stats.suspicious.toLocaleString() : '—'}
          detail={
            stats.hasPredictions
              ? `${stats.anomalousOnly} anomaly flag(s)`
              : 'Includes anomalies'
          }
          tone={stats.suspicious > 0 ? 'warning' : 'default'}
        />
      </div>

      {/* Main Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Trend over time */}
        <section className="lg:col-span-8 bg-white border border-slate-200 rounded-lg p-5 min-w-0">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Transaction Trends Over Time</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Daily transaction count compared against flagged fraudulent activity
              </p>
            </div>
            <div className="flex items-center gap-4 text-xs text-slate-600 shrink-0">
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-blue-600 inline-block" /> Total
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-red-600 inline-block" /> Fraudulent
              </span>
            </div>
          </div>

          {trendData.length > 0 ? (
            <div className="h-[260px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={trendData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <defs>
                    <linearGradient id="totalFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#1D4ED8" stopOpacity={0.18} />
                      <stop offset="95%" stopColor="#1D4ED8" stopOpacity={0.01} />
                    </linearGradient>
                    <linearGradient id="fraudFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#DC2626" stopOpacity={0.22} />
                      <stop offset="95%" stopColor="#DC2626" stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#64748B' }} tickLine={false} axisLine={{ stroke: '#CBD5E1' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#64748B' }} tickLine={false} axisLine={false} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0B1628',
                      border: '1px solid #1E293B',
                      borderRadius: '6px',
                      color: '#F8FAFC',
                      fontSize: '12px',
                    }}
                  />
                  <Area type="monotone" dataKey="total" name="Total" stroke="#1D4ED8" strokeWidth={2} fill="url(#totalFill)" />
                  <Area type="monotone" dataKey="fraudulent" name="Fraudulent" stroke="#DC2626" strokeWidth={2} fill="url(#fraudFill)" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-[260px] flex items-center justify-center text-sm text-slate-500 border border-dashed border-slate-200 rounded-md">
              No timestamp column mapped or no predictions computed yet.
            </div>
          )}
        </section>

        {/* Fraud vs Legitimate Distribution */}
        <section className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 min-w-0">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">Class Distribution</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {stats.hasPredictions
                ? 'Predicted classes and anomaly flags'
                : 'Ground-truth target label counts'}
            </p>
          </div>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={distributionData} margin={{ top: 8, right: 10, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#475569' }} tickLine={false} axisLine={{ stroke: '#CBD5E1' }} />
                <YAxis tick={{ fontSize: 11, fill: '#64748B' }} tickLine={false} axisLine={false} allowDecimals={false} />
                <Tooltip
                  cursor={{ fill: '#F1F5F9' }}
                  contentStyle={{
                    backgroundColor: '#0B1628',
                    border: '1px solid #1E293B',
                    borderRadius: '6px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="count" name="Transactions" radius={[4, 4, 0, 0]} maxBarSize={54}>
                  {distributionData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Bottom Row: Risk Distribution Histogram + Recent Alerts */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <section className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 min-w-0">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">Risk Score Distribution</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Low (0–{thresholds.lowMax}) · Medium ({thresholds.lowMax + 1}–{thresholds.mediumMax}) · High ({thresholds.mediumMax + 1}–100)
            </p>
          </div>
          {stats.hasPredictions ? (
            <div className="h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={riskHistogram} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis dataKey="range" tick={{ fontSize: 11, fill: '#64748B' }} tickLine={false} axisLine={{ stroke: '#CBD5E1' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#64748B' }} tickLine={false} axisLine={false} allowDecimals={false} />
                  <Tooltip
                    cursor={{ fill: '#F1F5F9' }}
                    contentStyle={{
                      backgroundColor: '#0B1628',
                      border: '1px solid #1E293B',
                      borderRadius: '6px',
                      color: '#F8FAFC',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="count" name="Transactions" radius={[4, 4, 0, 0]} maxBarSize={42}>
                    {riskHistogram.map((b, i) => (
                      <Cell
                        key={i}
                        fill={b.tone === 'high' ? '#DC2626' : b.tone === 'mid' ? '#D97706' : '#1D4ED8'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-[250px] flex flex-col items-center justify-center text-center px-4 border border-dashed border-slate-200 rounded-md">
              <p className="text-sm text-slate-600">Train a classification model to generate risk score distributions.</p>
              <button
                type="button"
                onClick={() => onNavigate('training')}
                className="mt-3 text-xs font-medium text-blue-700 hover:text-blue-800 cursor-pointer"
              >
                Open Model Training →
              </button>
            </div>
          )}
        </section>

        <section className="lg:col-span-8 bg-white border border-slate-200 rounded-lg overflow-hidden min-w-0 flex flex-col">
          <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Recent Fraud Alerts</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Highest-risk flagged transactions from current model predictions
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('alerts')}
              className="text-xs font-medium text-blue-700 hover:text-blue-800 whitespace-nowrap shrink-0 cursor-pointer"
            >
              View All Alerts →
            </button>
          </div>
          {recentAlerts.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                    <th className="py-2.5 px-4">Transaction ID</th>
                    <th className="py-2.5 px-4 text-right">Amount</th>
                    <th className="py-2.5 px-4 text-right">Probability</th>
                    <th className="py-2.5 px-4 text-right">Risk Score</th>
                    <th className="py-2.5 px-4">Status</th>
                    <th className="py-2.5 px-4">Anomaly</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-[13px]">
                  {recentAlerts.map((alert) => (
                    <tr
                      key={`${alert.transactionId}-${alert.rowIndex}`}
                      onClick={() => onInspect(alert)}
                      className="hover:bg-slate-50 cursor-pointer transition-colors"
                    >
                      <td className="py-2.5 px-4 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                        {alert.transactionId}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                        {alert.amount !== null ? `$${alert.amount.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : '—'}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                        {(alert.fraudProbability * 100).toFixed(1)}%
                      </td>
                      <td
                        className={`py-2.5 px-4 text-right font-mono tabular-nums font-semibold whitespace-nowrap ${
                          alert.riskLevel === 'High'
                            ? 'text-red-700'
                            : alert.riskLevel === 'Medium'
                            ? 'text-amber-700'
                            : 'text-emerald-700'
                        }`}
                      >
                        {alert.riskScore} / 100
                      </td>
                      <td className="py-2.5 px-4 whitespace-nowrap">
                        <span
                          className={`font-medium ${
                            alert.predictionStatus === 'Fraudulent' ? 'text-red-700' : 'text-emerald-700'
                          }`}
                        >
                          {alert.predictionStatus}
                        </span>
                        <span className="text-slate-400"> · </span>
                        <span className="text-slate-600">{alert.riskLevel}</span>
                      </td>
                      <td className={`py-2.5 px-4 whitespace-nowrap text-xs font-medium ${alert.anomalyDetected ? 'text-amber-700' : 'text-slate-500'}`}>
                        {alert.anomalyDetected ? 'Outlier' : 'Normal'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="flex-1 min-h-[200px] flex items-center justify-center text-sm text-slate-500 px-6 text-center">
              {stats.hasPredictions
                ? 'No transactions crossed the alert threshold for the current model and settings.'
                : 'No alerts yet. Train the fraud detection models to score your dataset.'}
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
