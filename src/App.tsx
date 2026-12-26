import { useCallback, useEffect, useMemo, useState } from 'react';
import { Menu } from 'lucide-react';
import { Sidebar } from './components/Sidebar';
import { TransactionDrawer } from './components/TransactionDrawer';
import { DashboardPage } from './components/pages/DashboardPage';
import { TransactionAnalysisPage } from './components/pages/TransactionAnalysisPage';
import { FraudPredictionPage } from './components/pages/FraudPredictionPage';
import { AnomalyDetectionPage } from './components/pages/AnomalyDetectionPage';
import { ModelTrainingPage } from './components/pages/ModelTrainingPage';
import { FraudAlertsPage } from './components/pages/FraudAlertsPage';
import { FraudReportsPage } from './components/pages/FraudReportsPage';
import { autoDetectColumnMapping, profileDataset } from './ml/dataPipeline';
import { trainFullSuite } from './ml/evaluation';
import { transformWithPipeline } from './ml/featureEngineering';
import { loadModelBundle, saveModelBundle } from './ml/modelStore';
import {
  buildAnomalyResults,
  DEFAULT_RISK_THRESHOLDS,
  scoreTransactionsWithBundle,
} from './ml/riskScoring';
import { generateSampleDataset } from './ml/sampleData';
import type {
  AnomalyRowResult,
  AppPage,
  CleaningReport,
  ColumnMapping,
  IsolationForestModel,
  LOFModel,
  RawRow,
  RiskThresholds,
  ScoredTransaction,
  TrainedBundle,
} from './ml/types';

const PAGE_LABELS: Record<AppPage, string> = {
  dashboard: 'Dashboard',
  analysis: 'Transaction Analysis',
  prediction: 'Fraud Prediction',
  anomaly: 'Anomaly Detection',
  training: 'Model Training & Performance',
  alerts: 'Fraud Alerts',
  reports: 'Fraud Reports',
};

export default function App() {
  const [activePage, setActivePage] = useState<AppPage>('dashboard');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [datasetName, setDatasetName] = useState<string>('sample_transactions.csv');
  const [datasetSource, setDatasetSource] = useState<'sample' | 'uploaded'>('sample');
  const [headers, setHeaders] = useState<string[]>([]);
  const [rows, setRows] = useState<RawRow[]>([]);
  const [mapping, setMapping] = useState<ColumnMapping>({
    targetColumn: null,
    positiveLabel: '1',
    negativeLabel: '0',
    amountColumn: null,
    timestampColumn: null,
    idColumn: null,
    customerColumn: null,
    excludedColumns: [],
  });
  const [lastCleaningReport, setLastCleaningReport] = useState<CleaningReport | null>(null);

  const [bundle, setBundle] = useState<TrainedBundle | null>(null);
  const [customIforest, setCustomIforest] = useState<IsolationForestModel | null>(null);
  const [customLof, setCustomLof] = useState<LOFModel | null>(null);
  const [anomalyResults, setAnomalyResults] = useState<AnomalyRowResult[]>([]);
  const [thresholds, setThresholds] = useState<RiskThresholds>(DEFAULT_RISK_THRESHOLDS);
  const [inspectedTx, setInspectedTx] = useState<ScoredTransaction | null>(null);
  const [booting, setBooting] = useState(true);

  // Initial load: generate deterministic sample dataset, load persisted artifacts if present,
  // or genuinely train the full ML suite once on the sample data so the dashboard shows real results immediately.
  useEffect(() => {
    const sample = generateSampleDataset();
    const detected = autoDetectColumnMapping(sample.headers, sample.rows);
    setHeaders(sample.headers);
    setRows(sample.rows);
    setMapping(detected);
    setDatasetName('sample_transactions.csv');
    setDatasetSource('sample');

    const persisted = loadModelBundle();
    if (persisted) {
      setBundle(persisted);
      setCustomIforest(persisted.isolationForest);
      setCustomLof(persisted.lofModel);
      setThresholds((prev) => ({
        ...prev,
        predictionThreshold: persisted.metadata.threshold,
      }));
      try {
        const { X } = transformWithPipeline(sample.rows, persisted.pipeline);
        setAnomalyResults(
          buildAnomalyResults(
            sample.rows,
            X,
            persisted.pipeline.columnMapping,
            persisted.isolationForest,
            persisted.lofModel
          )
        );
      } catch {
        setAnomalyResults([]);
      }
      setBooting(false);
    } else {
      // Train genuine models asynchronously on first visit so UI renders immediately
      const timer = setTimeout(() => {
        try {
          const trained = trainFullSuite('sample_transactions.csv', sample.headers, sample.rows, detected, {
            testSize: 0.25,
            useSmote: true,
            smoteK: 5,
            cvFolds: 3,
            threshold: 0.5,
            randomSeed: 42,
            nEstimators: 24,
            maxDepth: 6,
          });
          setBundle(trained);
          setCustomIforest(trained.isolationForest);
          setCustomLof(trained.lofModel);
          saveModelBundle(trained);

          const { X } = transformWithPipeline(sample.rows, trained.pipeline);
          setAnomalyResults(
            buildAnomalyResults(sample.rows, X, detected, trained.isolationForest, trained.lofModel)
          );
        } catch {
          // Safe fallback: user can train manually from Model Training page
        } finally {
          setBooting(false);
        }
      }, 40);
      return () => clearTimeout(timer);
    }
  }, []);

  const datasetInfo = useMemo(() => {
    if (headers.length === 0) return null;
    return profileDataset(datasetName, datasetSource, headers, rows, mapping);
  }, [datasetName, datasetSource, headers, rows, mapping]);

  const scoredTransactions = useMemo(() => {
    if (!bundle || rows.length === 0) return [];
    try {
      return scoreTransactionsWithBundle(
        rows,
        bundle,
        thresholds,
        bundle.bestModelKey,
        customIforest,
        customLof
      );
    } catch {
      return [];
    }
  }, [rows, bundle, thresholds, customIforest, customLof]);

  const alertCount = useMemo(
    () =>
      scoredTransactions.filter(
        (s) => s.riskLevel === 'High' || s.predictionStatus === 'Fraudulent'
      ).length,
    [scoredTransactions]
  );

  const handleLoadDataset = useCallback(
    (name: string, source: 'sample' | 'uploaded', nextHeaders: string[], nextRows: RawRow[]) => {
      const detected = autoDetectColumnMapping(nextHeaders, nextRows);
      setDatasetName(name);
      setDatasetSource(source);
      setHeaders(nextHeaders);
      setRows(nextRows);
      setMapping(detected);
      setLastCleaningReport(null);
      setAnomalyResults([]);
      // Reset trained bundle if schema differs significantly
      if (bundle) {
        const expected = [...bundle.pipeline.numericColumns, ...bundle.pipeline.categoricalColumns];
        const overlap = expected.filter((c) => nextHeaders.includes(c)).length;
        if (overlap < expected.length * 0.5) {
          setBundle(null);
          setCustomIforest(null);
          setCustomLof(null);
        }
      }
    },
    [bundle]
  );

  const handleApplyCleanedRows = useCallback((cleanedRows: RawRow[], report: CleaningReport) => {
    setRows(cleanedRows);
    setLastCleaningReport(report);
  }, []);

  const handleTrainedSuite = useCallback((nextBundle: TrainedBundle) => {
    setBundle(nextBundle);
    setCustomIforest(nextBundle.isolationForest);
    setCustomLof(nextBundle.lofModel);
    setThresholds((prev) => ({ ...prev, predictionThreshold: nextBundle.metadata.threshold }));
    try {
      const { X } = transformWithPipeline(rows, nextBundle.pipeline);
      setAnomalyResults(
        buildAnomalyResults(
          rows,
          X,
          nextBundle.pipeline.columnMapping,
          nextBundle.isolationForest,
          nextBundle.lofModel
        )
      );
    } catch {
      // Ignore if dataset schema mismatch
    }
  }, [rows]);

  const handleClearBundle = useCallback(() => {
    setBundle(null);
    setCustomIforest(null);
    setCustomLof(null);
    setAnomalyResults([]);
  }, []);

  const handleTrainedAnomaly = useCallback(
    (nextIF: IsolationForestModel, nextLOF: LOFModel, results: AnomalyRowResult[]) => {
      setCustomIforest(nextIF);
      setCustomLof(nextLOF);
      setAnomalyResults(results);
      if (bundle) {
        const updated: TrainedBundle = {
          ...bundle,
          isolationForest: nextIF,
          lofModel: nextLOF,
        };
        setBundle(updated);
        saveModelBundle(updated);
      }
    },
    [bundle]
  );

  return (
    <div className="flex h-screen w-full overflow-hidden bg-[#F4F7FB]">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        alertCount={alertCount}
        datasetName={datasetInfo?.name ?? null}
        activeModelName={bundle?.metadata.bestModelName ?? null}
        rowCount={rows.length}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        {/* Clean Top Context Header */}
        <header className="h-14 shrink-0 bg-white border-b border-slate-200 px-4 lg:px-7 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 -ml-1.5 rounded-md text-slate-600 hover:bg-slate-100 cursor-pointer"
              aria-label="Open navigation menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0 truncate">
              <span className="text-slate-400 font-medium whitespace-nowrap">FraudShield AI</span>
              <span className="text-slate-300" aria-hidden="true">
                /
              </span>
              <span className="text-slate-900 font-semibold truncate">
                {PAGE_LABELS[activePage]}
              </span>
            </div>
          </div>

          <div className="text-xs text-slate-500 hidden sm:flex items-center gap-2 whitespace-nowrap shrink-0">
            {booting ? (
              <span>Preparing models...</span>
            ) : (
              <>
                <span className="font-mono tabular-nums">{rows.length.toLocaleString()} records</span>
                {bundle && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>Best: {bundle.metadata.bestModelName}</span>
                  </>
                )}
              </>
            )}
          </div>
        </header>

        {/* Scrollable Workspace Viewport */}
        <main className="flex-1 overflow-y-auto px-4 py-6 lg:px-7 lg:py-7">
          <div className="max-w-[1320px] mx-auto">
            {activePage === 'dashboard' && (
              <DashboardPage
                datasetInfo={datasetInfo}
                scored={scoredTransactions}
                bundle={bundle}
                thresholds={thresholds}
                onNavigate={setActivePage}
                onInspect={setInspectedTx}
              />
            )}
            {activePage === 'analysis' && (
              <TransactionAnalysisPage
                headers={headers}
                rows={rows}
                datasetInfo={datasetInfo}
                mapping={mapping}
                onLoadDataset={handleLoadDataset}
                onUpdateMapping={setMapping}
                onApplyCleanedRows={handleApplyCleanedRows}
                lastCleaningReport={lastCleaningReport}
              />
            )}
            {activePage === 'prediction' && (
              <FraudPredictionPage
                bundle={bundle}
                thresholds={thresholds}
                onUpdateThresholds={setThresholds}
                onNavigate={setActivePage}
                onInspect={setInspectedTx}
                rows={rows}
              />
            )}
            {activePage === 'anomaly' && (
              <AnomalyDetectionPage
                headers={headers}
                rows={rows}
                mapping={mapping}
                iforest={customIforest}
                lofModel={customLof}
                onTrainedAnomaly={handleTrainedAnomaly}
                anomalyResults={anomalyResults}
              />
            )}
            {activePage === 'training' && (
              <ModelTrainingPage
                datasetInfo={datasetInfo}
                headers={headers}
                rows={rows}
                mapping={mapping}
                bundle={bundle}
                onTrained={handleTrainedSuite}
                onClearBundle={handleClearBundle}
              />
            )}
            {activePage === 'alerts' && (
              <FraudAlertsPage
                scored={scoredTransactions}
                thresholds={thresholds}
                onUpdateThresholds={setThresholds}
                onInspect={setInspectedTx}
                onNavigate={setActivePage}
              />
            )}
            {activePage === 'reports' && (
              <FraudReportsPage
                datasetInfo={datasetInfo}
                bundle={bundle}
                scored={scoredTransactions}
                anomalyResults={anomalyResults}
              />
            )}
          </div>
        </main>
      </div>

      <TransactionDrawer transaction={inspectedTx} onClose={() => setInspectedTx(null)} />
    </div>
  );
}
