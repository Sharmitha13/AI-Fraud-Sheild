import React, { useMemo, useRef, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { Upload, Download, Sparkles, AlertCircle, CheckCircle2, RotateCcw } from 'lucide-react';
import { downloadCSV, downloadTextFile, parseCSV } from '../../ml/csv';
import {
  cleanDataset,
  getDistinctValues,
  mapTargetLabel,
  parseNumericValue,
} from '../../ml/dataPipeline';
import { generateSampleDataset } from '../../ml/sampleData';
import type {
  CleaningOptions,
  CleaningReport,
  ColumnMapping,
  DatasetInfo,
  RawRow,
} from '../../ml/types';

interface TransactionAnalysisPageProps {
  headers: string[];
  rows: RawRow[];
  datasetInfo: DatasetInfo | null;
  mapping: ColumnMapping;
  onLoadDataset: (name: string, source: 'sample' | 'uploaded', headers: string[], rows: RawRow[]) => void;
  onUpdateMapping: (next: ColumnMapping) => void;
  onApplyCleanedRows: (cleanedRows: RawRow[], report: CleaningReport) => void;
  lastCleaningReport: CleaningReport | null;
}

export const TransactionAnalysisPage: React.FC<TransactionAnalysisPageProps> = ({
  headers,
  rows,
  datasetInfo,
  mapping,
  onLoadDataset,
  onUpdateMapping,
  onApplyCleanedRows,
  lastCleaningReport,
}) => {
  const fileRef = useRef<HTMLInputElement>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [cleaningOptions, setCleaningOptions] = useState<CleaningOptions>({
    removeDuplicates: true,
    numericImputation: 'median',
    categoricalImputation: 'mode',
  });
  const [previewSearch, setPreviewSearch] = useState('');

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    setUploadNotice(null);

    if (!file.name.toLowerCase().endsWith('.csv')) {
      setUploadError('Invalid file format. Please upload a .csv file.');
      e.target.value = '';
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = typeof reader.result === 'string' ? reader.result : '';
        const parsed = parseCSV(text);
        if (parsed.rows.length === 0) {
          setUploadError(parsed.errors[0] ?? 'Uploaded CSV contains no transaction rows.');
          return;
        }
        onLoadDataset(file.name, 'uploaded', parsed.headers, parsed.rows);
        setUploadNotice(
          parsed.errors.length > 0
            ? `Loaded ${parsed.rows.length} rows with warnings: ${parsed.errors.join(' ')}`
            : `Loaded ${parsed.rows.length} rows and ${parsed.headers.length} columns from ${file.name}.`
        );
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Failed to parse CSV file.');
      }
    };
    reader.onerror = () => setUploadError('Could not read the selected file.');
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleReloadSample = () => {
    setUploadError(null);
    const sample = generateSampleDataset();
    onLoadDataset('sample_transactions.csv', 'sample', sample.headers, sample.rows);
    setUploadNotice(`Loaded ${sample.rows.length} sample financial transactions.`);
  };

  const handleDownloadSample = () => {
    const sample = generateSampleDataset();
    downloadTextFile(sample.csvText, 'sample_transactions.csv', 'text/csv;charset=utf-8;');
  };

  const handleCleanData = () => {
    if (rows.length === 0) return;
    const result = cleanDataset(headers, rows, cleaningOptions, mapping.targetColumn);
    onApplyCleanedRows(result.rows, result.report);
  };

  const handleDownloadCleaned = () => {
    if (rows.length === 0) return;
    downloadCSV(headers, rows, 'cleaned_transactions.csv');
  };

  const targetValues = useMemo(() => {
    if (!mapping.targetColumn) return [];
    return getDistinctValues(rows, mapping.targetColumn, 20);
  }, [rows, mapping.targetColumn]);

  const amountDistribution = useMemo(() => {
    if (!mapping.amountColumn || rows.length === 0) return [];
    const nums = rows
      .map((r) => ({
        amt: parseNumericValue(r[mapping.amountColumn!]),
        lbl: mapping.targetColumn ? mapTargetLabel(r[mapping.targetColumn], mapping) : null,
      }))
      .filter((d): d is { amt: number; lbl: number | null } => d.amt !== null);

    if (nums.length === 0) return [];
    const bins = [
      { label: '$0–50', min: 0, max: 50, legit: 0, fraud: 0 },
      { label: '$50–150', min: 50, max: 150, legit: 0, fraud: 0 },
      { label: '$150–400', min: 150, max: 400, legit: 0, fraud: 0 },
      { label: '$400–1k', min: 400, max: 1000, legit: 0, fraud: 0 },
      { label: '$1k–3k', min: 1000, max: 3000, legit: 0, fraud: 0 },
      { label: '$3k+', min: 3000, max: Infinity, legit: 0, fraud: 0 },
    ];
    for (const d of nums) {
      const b = bins.find((x) => d.amt >= x.min && d.amt < x.max) ?? bins[bins.length - 1];
      if (d.lbl === 1) b.fraud++;
      else b.legit++;
    }
    return bins;
  }, [rows, mapping]);

  const filteredPreview = useMemo(() => {
    const q = previewSearch.trim().toLowerCase();
    const list = q
      ? rows.filter((r) => Object.values(r).some((v) => v.toLowerCase().includes(q)))
      : rows;
    return list.slice(0, 40);
  }, [rows, previewSearch]);

  const toggleExcluded = (col: string) => {
    const exists = mapping.excludedColumns.includes(col);
    onUpdateMapping({
      ...mapping,
      excludedColumns: exists
        ? mapping.excludedColumns.filter((c) => c !== col)
        : [...mapping.excludedColumns, col],
    });
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Transaction Analysis</h1>
          <p className="text-sm text-slate-600 mt-1">
            Upload CSV datasets, configure column mappings, inspect data quality, and clean records before training.
          </p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <input
            ref={fileRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <Upload className="w-3.5 h-3.5" />
            Upload CSV
          </button>
          <button
            type="button"
            onClick={handleReloadSample}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Load Sample Data
          </button>
          <button
            type="button"
            onClick={handleDownloadSample}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Sample CSV
          </button>
        </div>
      </div>

      {uploadError && (
        <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-800 flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
          <span>{uploadError}</span>
        </div>
      )}
      {uploadNotice && (
        <div className="bg-emerald-50 border border-emerald-200 rounded-lg px-4 py-3 text-sm text-emerald-800 flex items-start gap-2.5">
          <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0" />
          <span>{uploadNotice}</span>
        </div>
      )}

      {datasetInfo && (
        <>
          {/* Dataset Summary Strip */}
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">Rows</div>
              <div className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                {datasetInfo.rowCount.toLocaleString()}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">Columns</div>
              <div className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                {datasetInfo.columnCount}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">Missing Cells</div>
              <div className={`text-xl font-semibold font-mono tabular-nums mt-1 ${datasetInfo.totalMissingCells > 0 ? 'text-amber-700' : 'text-emerald-700'}`}>
                {datasetInfo.totalMissingCells.toLocaleString()}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">Duplicate Rows</div>
              <div className={`text-xl font-semibold font-mono tabular-nums mt-1 ${datasetInfo.duplicateCount > 0 ? 'text-amber-700' : 'text-emerald-700'}`}>
                {datasetInfo.duplicateCount.toLocaleString()}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">Fraud Prevalence</div>
              <div className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                {datasetInfo.classDistribution.hasLabels
                  ? `${datasetInfo.classDistribution.fraudRate.toFixed(2)}%`
                  : 'Unlabeled'}
              </div>
            </div>
          </div>

          {datasetInfo.warnings.length > 0 && (
            <div className="bg-amber-50/70 border border-amber-200 rounded-lg px-4 py-3 space-y-1">
              {datasetInfo.warnings.map((w, i) => (
                <div key={i} className="text-xs text-amber-900 flex items-start gap-2">
                  <AlertCircle className="w-3.5 h-3.5 mt-0.5 shrink-0 text-amber-700" />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}

          {/* Column Mapping & Cleaning Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">Configurable Column Mapping</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Works with Kaggle Credit Card Fraud CSV and custom banking schemas. Leave Target empty for unsupervised anomaly mode.
                </p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-600">Target Fraud Column</span>
                  <select
                    value={mapping.targetColumn ?? ''}
                    onChange={(e) =>
                      onUpdateMapping({ ...mapping, targetColumn: e.target.value || null })
                    }
                    className="w-full px-3 py-2 border border-slate-300 rounded-md bg-white text-slate-900 text-xs focus:outline-none focus:ring-2 focus:ring-blue-600/30"
                  >
                    <option value="">None (Unsupervised Mode)</option>
                    {headers.map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-600">Transaction Amount Column</span>
                  <select
                    value={mapping.amountColumn ?? ''}
                    onChange={(e) =>
                      onUpdateMapping({ ...mapping, amountColumn: e.target.value || null })
                    }
                    className="w-full px-3 py-2 border border-slate-300 rounded-md bg-white text-slate-900 text-xs focus:outline-none focus:ring-2 focus:ring-blue-600/30"
                  >
                    <option value="">None</option>
                    {headers.map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                </label>

                {mapping.targetColumn && (
                  <>
                    <label className="space-y-1">
                      <span className="text-xs font-medium text-slate-600">Fraudulent Label Value (1)</span>
                      <select
                        value={mapping.positiveLabel}
                        onChange={(e) => onUpdateMapping({ ...mapping, positiveLabel: e.target.value })}
                        className="w-full px-3 py-2 border border-slate-300 rounded-md bg-white text-slate-900 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-blue-600/30"
                      >
                        {Array.from(new Set([...targetValues, mapping.positiveLabel])).map((v) => (
                          <option key={v} value={v}>
                            {v}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-xs font-medium text-slate-600">Legitimate Label Value (0)</span>
                      <select
                        value={mapping.negativeLabel}
                        onChange={(e) => onUpdateMapping({ ...mapping, negativeLabel: e.target.value })}
                        className="w-full px-3 py-2 border border-slate-300 rounded-md bg-white text-slate-900 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-blue-600/30"
                      >
                        {Array.from(new Set([...targetValues, mapping.negativeLabel])).map((v) => (
                          <option key={v} value={v}>
                            {v}
                          </option>
                        ))}
                      </select>
                    </label>
                  </>
                )}

                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-600">Timestamp / Time Column</span>
                  <select
                    value={mapping.timestampColumn ?? ''}
                    onChange={(e) =>
                      onUpdateMapping({ ...mapping, timestampColumn: e.target.value || null })
                    }
                    className="w-full px-3 py-2 border border-slate-300 rounded-md bg-white text-slate-900 text-xs focus:outline-none focus:ring-2 focus:ring-blue-600/30"
                  >
                    <option value="">None</option>
                    {headers.map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-600">Transaction ID (Excluded from ML)</span>
                  <select
                    value={mapping.idColumn ?? ''}
                    onChange={(e) =>
                      onUpdateMapping({ ...mapping, idColumn: e.target.value || null })
                    }
                    className="w-full px-3 py-2 border border-slate-300 rounded-md bg-white text-slate-900 text-xs focus:outline-none focus:ring-2 focus:ring-blue-600/30"
                  >
                    <option value="">None</option>
                    {headers.map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-600">Customer ID (Used for Velocity)</span>
                  <select
                    value={mapping.customerColumn ?? ''}
                    onChange={(e) =>
                      onUpdateMapping({ ...mapping, customerColumn: e.target.value || null })
                    }
                    className="w-full px-3 py-2 border border-slate-300 rounded-md bg-white text-slate-900 text-xs focus:outline-none focus:ring-2 focus:ring-blue-600/30"
                  >
                    <option value="">None</option>
                    {headers.map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            </section>

            {/* Cleaning & Preprocessing */}
            <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between gap-4">
              <div className="space-y-4">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">Data Cleaning &amp; Preprocessing</h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Clean missing cells and remove exact duplicate rows before exporting or training.
                  </p>
                </div>

                <label className="flex items-center gap-2.5 text-xs font-medium text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={cleaningOptions.removeDuplicates}
                    onChange={(e) =>
                      setCleaningOptions({ ...cleaningOptions, removeDuplicates: e.target.checked })
                    }
                    className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                  />
                  Remove duplicate transaction rows ({datasetInfo.duplicateCount} detected)
                </label>

                <div className="grid grid-cols-2 gap-3">
                  <label className="space-y-1">
                    <span className="text-xs font-medium text-slate-600">Numeric Missing Strategy</span>
                    <select
                      value={cleaningOptions.numericImputation}
                      onChange={(e) =>
                        setCleaningOptions({
                          ...cleaningOptions,
                          numericImputation: e.target.value as CleaningOptions['numericImputation'],
                        })
                      }
                      className="w-full px-2.5 py-2 border border-slate-300 rounded-md bg-white text-xs text-slate-900"
                    >
                      <option value="median">Median Imputation</option>
                      <option value="mean">Mean Imputation</option>
                      <option value="zero">Fill with 0</option>
                      <option value="drop">Drop Rows</option>
                    </select>
                  </label>
                  <label className="space-y-1">
                    <span className="text-xs font-medium text-slate-600">Categorical Strategy</span>
                    <select
                      value={cleaningOptions.categoricalImputation}
                      onChange={(e) =>
                        setCleaningOptions({
                          ...cleaningOptions,
                          categoricalImputation: e.target.value as CleaningOptions['categoricalImputation'],
                        })
                      }
                      className="w-full px-2.5 py-2 border border-slate-300 rounded-md bg-white text-xs text-slate-900"
                    >
                      <option value="mode">Mode Imputation</option>
                      <option value="unknown">Fill "Unknown"</option>
                      <option value="drop">Drop Rows</option>
                    </select>
                  </label>
                </div>

                {lastCleaningReport && (
                  <div className="text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-md px-3 py-2">
                    Cleaned: {lastCleaningReport.cleanedRows} rows kept · {lastCleaningReport.duplicatesRemoved} duplicates removed · {lastCleaningReport.cellsImputed} cells imputed · {lastCleaningReport.rowsDropped} dropped.
                  </div>
                )}
              </div>

              <div className="flex items-center gap-2.5 pt-2">
                <button
                  type="button"
                  onClick={handleCleanData}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors cursor-pointer whitespace-nowrap"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  Apply Cleaning
                </button>
                <button
                  type="button"
                  onClick={handleDownloadCleaned}
                  className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download Cleaned CSV
                </button>
              </div>
            </section>
          </div>

          {/* Amount Distribution & Column Profiling */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 min-w-0">
              <div className="mb-4">
                <h2 className="text-base font-semibold text-slate-900">Transaction Amount Analysis</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Volume buckets segmented by fraud label where available
                </p>
              </div>
              {amountDistribution.length > 0 ? (
                <div className="h-[260px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={amountDistribution} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                      <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#64748B' }} tickLine={false} />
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
                      <Bar dataKey="legit" name="Legitimate" stackId="a" fill="#1D4ED8" radius={[0, 0, 0, 0]} />
                      <Bar dataKey="fraud" name="Fraudulent" stackId="a" fill="#DC2626" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="h-[260px] flex items-center justify-center text-sm text-slate-500 border border-dashed border-slate-200 rounded-md">
                  Map a numeric amount column to visualize distribution.
                </div>
              )}
            </section>

            <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden min-w-0">
              <div className="px-5 py-4 border-b border-slate-200">
                <h2 className="text-base font-semibold text-slate-900">Data Types &amp; Missing Value Inspection</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Toggle columns to exclude from predictive modeling (identifier columns are excluded automatically)
                </p>
              </div>
              <div className="overflow-x-auto max-h-[300px] overflow-y-auto">
                <table className="w-full text-left border-collapse">
                  <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                    <tr>
                      <th className="py-2.5 px-4">Column</th>
                      <th className="py-2.5 px-3">Type</th>
                      <th className="py-2.5 px-3 text-right">Missing</th>
                      <th className="py-2.5 px-3 text-right">Unique</th>
                      <th className="py-2.5 px-3 text-right">Range / Mean</th>
                      <th className="py-2.5 px-4 text-right">Use in ML</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-xs">
                    {datasetInfo.profiles.map((p) => {
                      const isLockedOut =
                        p.name === mapping.targetColumn || p.name === mapping.idColumn;
                      const isExcluded = isLockedOut || mapping.excludedColumns.includes(p.name);
                      return (
                        <tr key={p.name} className="hover:bg-slate-50">
                          <td className="py-2 px-4 font-mono font-medium text-slate-900 whitespace-nowrap">
                            {p.name}
                          </td>
                          <td className="py-2 px-3 text-slate-600 capitalize whitespace-nowrap">
                            {p.dataType}
                          </td>
                          <td
                            className={`py-2 px-3 text-right font-mono tabular-nums whitespace-nowrap ${
                              p.missingCount > 0 ? 'text-amber-700 font-medium' : 'text-slate-500'
                            }`}
                          >
                            {p.missingCount} ({p.missingPercent.toFixed(1)}%)
                          </td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">
                            {p.uniqueCount}
                          </td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600 whitespace-nowrap">
                            {p.mean !== undefined
                              ? `${p.min?.toFixed(1)}..${p.max?.toFixed(1)} (μ ${p.mean.toFixed(1)})`
                              : p.sampleValues.slice(0, 2).join(', ') || '—'}
                          </td>
                          <td className="py-2 px-4 text-right whitespace-nowrap">
                            <input
                              type="checkbox"
                              disabled={isLockedOut}
                              checked={!isExcluded}
                              onChange={() => toggleExcluded(p.name)}
                              className="rounded border-slate-300 text-blue-700 focus:ring-blue-600 disabled:opacity-40"
                              aria-label={`Include ${p.name} in machine learning`}
                            />
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          {/* Dataset Preview Table */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900">Dataset Preview</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Showing first {filteredPreview.length} of {rows.length.toLocaleString()} records
                </p>
              </div>
              <input
                type="search"
                value={previewSearch}
                onChange={(e) => setPreviewSearch(e.target.value)}
                placeholder="Search any column value..."
                className="px-3 py-1.5 text-xs border border-slate-300 rounded-md w-full sm:w-64 focus:outline-none focus:ring-2 focus:ring-blue-600/30"
              />
            </div>
            <div className="overflow-x-auto max-h-[340px] overflow-y-auto">
              <table className="w-full text-left border-collapse">
                <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                  <tr>
                    {headers.map((h) => (
                      <th key={h} className="py-2.5 px-3.5 whitespace-nowrap">
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs font-mono tabular-nums">
                  {filteredPreview.map((r, i) => (
                    <tr key={i} className="hover:bg-slate-50">
                      {headers.map((h) => (
                        <td key={h} className="py-2 px-3.5 whitespace-nowrap text-slate-700">
                          {r[h] === '' ? <span className="text-amber-600">missing</span> : r[h]}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
