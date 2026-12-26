import React, { useEffect } from 'react';
import { X, AlertTriangle, CheckCircle2, Radar } from 'lucide-react';
import type { ScoredTransaction } from '../ml/types';

interface TransactionDrawerProps {
  transaction: ScoredTransaction | null;
  onClose: () => void;
}

export const TransactionDrawer: React.FC<TransactionDrawerProps> = ({ transaction, onClose }) => {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    if (transaction) {
      window.addEventListener('keydown', onKey);
    }
    return () => window.removeEventListener('keydown', onKey);
  }, [transaction, onClose]);

  if (!transaction) return null;

  const isFraud = transaction.predictionStatus === 'Fraudulent';
  const rawEntries = Object.entries(transaction.raw);

  return (
    <div className="fixed inset-0 z-50 flex justify-end" role="dialog" aria-modal="true" aria-label="Transaction Details">
      <button
        type="button"
        onClick={onClose}
        className="fixed inset-0 bg-slate-950/45 transition-opacity cursor-default"
        aria-label="Close transaction details"
      />
      <aside className="relative z-10 w-full max-w-lg bg-white h-full border-l border-slate-200 flex flex-col overflow-hidden">
        <div className="flex items-start justify-between gap-4 px-6 py-5 border-b border-slate-200 bg-slate-50">
          <div className="min-w-0">
            <div className="text-xs font-medium text-slate-500">Transaction Inspection</div>
            <h2 className="text-lg font-semibold text-slate-900 font-mono tabular-nums truncate mt-0.5">
              {transaction.transactionId}
            </h2>
            <div className="text-xs text-slate-500 mt-1 flex items-center gap-2 flex-wrap">
              <span>{transaction.timestamp ?? 'No timestamp'}</span>
              {transaction.customerId && (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono">{transaction.customerId}</span>
                </>
              )}
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-md text-slate-500 hover:text-slate-900 hover:bg-slate-200/70 transition-colors cursor-pointer shrink-0"
            aria-label="Close drawer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-6">
          {/* Primary classification summary */}
          <div className="grid grid-cols-2 gap-4 pb-5 border-b border-slate-200">
            <div>
              <div className="text-xs text-slate-500">Risk Score</div>
              <div
                className={`text-3xl font-semibold font-mono tabular-nums mt-1 ${
                  transaction.riskLevel === 'High'
                    ? 'text-red-700'
                    : transaction.riskLevel === 'Medium'
                    ? 'text-amber-700'
                    : 'text-emerald-700'
                }`}
              >
                {transaction.riskScore}
                <span className="text-sm font-normal text-slate-400"> / 100</span>
              </div>
              <div className="text-xs font-medium text-slate-700 mt-1">
                {transaction.riskLevel} Risk
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">Classifier Probability</div>
              <div className="text-3xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                {(transaction.fraudProbability * 100).toFixed(1)}%
              </div>
              <div className={`text-xs font-medium mt-1 flex items-center gap-1.5 ${isFraud ? 'text-red-700' : 'text-emerald-700'}`}>
                {isFraud ? <AlertTriangle className="w-3.5 h-3.5" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
                {transaction.predictionStatus}
                {transaction.actualLabel !== null && (
                  <span className="text-slate-500 font-normal">
                    · Actual: {transaction.actualLabel === 1 ? 'Fraud' : 'Legit'}
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Alert Explanation */}
          <div>
            <h3 className="text-sm font-semibold text-slate-900 mb-2">Assessment Summary</h3>
            <p className="text-sm text-slate-700 leading-relaxed">{transaction.alertDescription}</p>
          </div>

          {/* Separate Anomaly Detector Outputs */}
          <div className="pt-4 border-t border-slate-200">
            <div className="flex items-center gap-2 mb-3">
              <Radar className="w-4 h-4 text-blue-700" />
              <h3 className="text-sm font-semibold text-slate-900">
                Anomaly Detection Signals (Separate from Probability)
              </h3>
            </div>
            <div className="grid grid-cols-2 gap-4 bg-slate-50 border border-slate-200 rounded-lg p-4">
              <div>
                <div className="text-xs text-slate-500">Isolation Forest Score</div>
                <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                  {transaction.iforestScore !== null ? transaction.iforestScore.toFixed(4) : 'Not trained'}
                </div>
                <div className={`text-xs font-medium mt-0.5 ${transaction.iforestAnomaly ? 'text-amber-700' : 'text-slate-500'}`}>
                  {transaction.iforestAnomaly === null
                    ? '—'
                    : transaction.iforestAnomaly
                    ? 'Flagged Anomaly'
                    : 'Normal Range'}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">LOF Novelty Factor</div>
                <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                  {transaction.lofScore !== null ? transaction.lofScore.toFixed(3) : 'Not trained'}
                </div>
                <div className={`text-xs font-medium mt-0.5 ${transaction.lofAnomaly ? 'text-amber-700' : 'text-slate-500'}`}>
                  {transaction.lofAnomaly === null
                    ? '—'
                    : transaction.lofAnomaly
                    ? 'Novelty Outlier'
                    : 'Normal Density'}
                </div>
              </div>
            </div>
            <p className="text-xs text-slate-500 mt-2">
              Anomaly scores measure geometric isolation or local density deviation and are not calibrated fraud probabilities.
            </p>
          </div>

          {/* Risk Indicators */}
          <div className="pt-4 border-t border-slate-200">
            <h3 className="text-sm font-semibold text-slate-900 mb-2">Risk Indicators</h3>
            <ul className="space-y-1.5">
              {transaction.riskIndicators.map((ind, i) => (
                <li key={i} className="text-sm text-slate-700 flex items-start gap-2">
                  <span className="text-slate-400 select-none">•</span>
                  <span>{ind}</span>
                </li>
              ))}
            </ul>
          </div>

          {/* Raw record attributes */}
          <div className="pt-4 border-t border-slate-200">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">Raw Transaction Attributes</h3>
            <div className="border border-slate-200 rounded-lg divide-y divide-slate-200 overflow-hidden">
              {rawEntries.map(([key, value]) => (
                <div key={key} className="flex items-center justify-between gap-4 px-3.5 py-2 text-xs">
                  <span className="text-slate-500 font-medium truncate">{key}</span>
                  <span className="text-slate-900 font-mono tabular-nums text-right truncate max-w-[55%]">
                    {value === '' ? '—' : value}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </aside>
    </div>
  );
};
