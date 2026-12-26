import type {
  CleaningOptions,
  CleaningReport,
  ColumnMapping,
  ColumnProfile,
  DataType,
  DatasetInfo,
  RawRow,
} from './types';

const TARGET_CANDIDATES = ['class', 'is_fraud', 'fraud', 'fraud_label', 'target', 'label', 'isfraud'];
const AMOUNT_CANDIDATES = ['amount', 'transaction_amount', 'tx_amount', 'amt', 'value', 'total'];
const TIMESTAMP_CANDIDATES = ['timestamp', 'time', 'date', 'datetime', 'tx_time', 'transaction_date', 'created_at'];
const ID_CANDIDATES = ['transaction_id', 'tx_id', 'txn_id', 'id', 'trans_id', 'step_id'];
const CUSTOMER_CANDIDATES = ['customer_id', 'cust_id', 'account_id', 'user_id', 'card_id', 'client_id'];

const POSITIVE_LABEL_CANDIDATES = ['1', 'yes', 'true', 'fraud', 'fraudulent', 'y', 'positive'];
const NEGATIVE_LABEL_CANDIDATES = ['0', 'no', 'false', 'legit', 'legitimate', 'normal', 'n', 'negative'];

export function isMissing(val: unknown): boolean {
  if (val === null || val === undefined) return true;
  const s = String(val).trim().toLowerCase();
  return s === '' || s === 'na' || s === 'n/a' || s === 'null' || s === 'none' || s === 'nan';
}

export function parseNumericValue(val: unknown): number | null {
  if (isMissing(val)) return null;
  const cleaned = String(val).replace(/[$,\s]/g, '');
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

export function isIsoLikeDate(val: string): boolean {
  if (!val || /^\d+(\.\d+)?$/.test(val.trim())) return false;
  const parsed = Date.parse(val);
  return Number.isFinite(parsed) && parsed > Date.UTC(1990, 0, 1) && parsed < Date.UTC(2100, 0, 1);
}

export function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

export function computeQuantile(values: number[], q: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

export function detectColumnType(name: string, rows: RawRow[]): DataType {
  const lower = name.toLowerCase();
  const nonMissing = rows.map((r) => r[name]).filter((v) => !isMissing(v));
  if (nonMissing.length === 0) return 'empty';

  const unique = new Set(nonMissing);
  const uniqueRatio = unique.size / nonMissing.length;

  // Check ISO-like timestamps first
  const dateHits = nonMissing.slice(0, 60).filter((v) => isIsoLikeDate(v)).length;
  const sampleCount = Math.min(60, nonMissing.length);
  if (dateHits / sampleCount >= 0.7) return 'timestamp';

  // Identifier heuristic
  if (
    ID_CANDIDATES.includes(lower) ||
    ((lower.endsWith('_id') || lower === 'id' || lower.includes('uuid')) && uniqueRatio > 0.75)
  ) {
    return 'identifier';
  }

  // Numeric detection
  const numHits = nonMissing.filter((v) => parseNumericValue(v) !== null).length;
  if (numHits / nonMissing.length >= 0.9) return 'numeric';

  return 'categorical';
}

export function autoDetectColumnMapping(headers: string[], rows: RawRow[]): ColumnMapping {
  const findCol = (candidates: string[]): string | null => {
    for (const c of candidates) {
      const exact = headers.find((h) => h.toLowerCase() === c);
      if (exact) return exact;
    }
    for (const c of candidates) {
      const partial = headers.find((h) => h.toLowerCase().includes(c));
      if (partial) return partial;
    }
    return null;
  };

  const targetColumn = findCol(TARGET_CANDIDATES);
  const amountColumn = findCol(AMOUNT_CANDIDATES);
  const timestampColumn = findCol(TIMESTAMP_CANDIDATES);
  const idColumn = findCol(ID_CANDIDATES);
  const customerColumn = findCol(CUSTOMER_CANDIDATES);

  let positiveLabel = '1';
  let negativeLabel = '0';

  if (targetColumn) {
    const distinct = Array.from(
      new Set(rows.map((r) => (isMissing(r[targetColumn]) ? '' : r[targetColumn].trim())).filter(Boolean))
    );
    const pos = distinct.find((v) => POSITIVE_LABEL_CANDIDATES.includes(v.toLowerCase()));
    const neg = distinct.find((v) => NEGATIVE_LABEL_CANDIDATES.includes(v.toLowerCase()));
    if (pos) positiveLabel = pos;
    if (neg) negativeLabel = neg;
    if (!pos && !neg && distinct.length === 2) {
      negativeLabel = distinct[0];
      positiveLabel = distinct[1];
    }
  }

  const excludedColumns: string[] = [];
  headers.forEach((h) => {
    if (h === idColumn) excludedColumns.push(h);
    else if (h !== targetColumn && h !== customerColumn && h !== timestampColumn && h !== amountColumn) {
      if (detectColumnType(h, rows) === 'identifier') {
        excludedColumns.push(h);
      }
    }
  });

  return {
    targetColumn,
    positiveLabel,
    negativeLabel,
    amountColumn,
    timestampColumn,
    idColumn,
    customerColumn,
    excludedColumns,
  };
}

export function getDistinctValues(rows: RawRow[], colName: string, limit = 50): string[] {
  const set = new Set<string>();
  for (const r of rows) {
    const v = r[colName];
    if (!isMissing(v)) {
      set.add(v.trim());
      if (set.size >= limit) break;
    }
  }
  return Array.from(set);
}

export function mapTargetLabel(val: unknown, mapping: ColumnMapping): number | null {
  if (!mapping.targetColumn || isMissing(val)) return null;
  const s = String(val).trim().toLowerCase();
  if (s === mapping.positiveLabel.trim().toLowerCase()) return 1;
  if (s === mapping.negativeLabel.trim().toLowerCase()) return 0;
  return null;
}

export function countDuplicates(headers: string[], rows: RawRow[]): number {
  const seen = new Set<string>();
  let duplicates = 0;
  for (const r of rows) {
    const key = headers.map((h) => (r[h] ?? '').trim()).join('\u0001');
    if (seen.has(key)) duplicates++;
    else seen.add(key);
  }
  return duplicates;
}

export function profileDataset(
  name: string,
  source: 'sample' | 'uploaded',
  headers: string[],
  rows: RawRow[],
  mapping: ColumnMapping
): DatasetInfo {
  const warnings: string[] = [];
  let totalMissingCells = 0;

  const profiles: ColumnProfile[] = headers.map((col) => {
    const values = rows.map((r) => r[col]);
    const missingCount = values.filter((v) => isMissing(v)).length;
    totalMissingCells += missingCount;
    const nonMissing = values.filter((v) => !isMissing(v));
    const uniqueCount = new Set(nonMissing).size;
    const dataType = detectColumnType(col, rows);
    const sampleValues = Array.from(new Set(nonMissing)).slice(0, 4);

    const profile: ColumnProfile = {
      name: col,
      dataType,
      missingCount,
      missingPercent: rows.length > 0 ? (missingCount / rows.length) * 100 : 0,
      uniqueCount,
      sampleValues,
    };

    if (dataType === 'numeric') {
      const nums = nonMissing.map((v) => parseNumericValue(v)).filter((n): n is number => n !== null);
      if (nums.length > 0) {
        const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
        const variance = nums.reduce((a, b) => a + (b - mean) ** 2, 0) / nums.length;
        profile.mean = mean;
        profile.std = Math.sqrt(variance);
        profile.min = Math.min(...nums);
        profile.max = Math.max(...nums);
        profile.median = computeMedian(nums);
      }
    }

    return profile;
  });

  const duplicateCount = countDuplicates(headers, rows);

  let fraudCount = 0;
  let legitCount = 0;
  let unknownCount = 0;
  const hasLabels = Boolean(mapping.targetColumn);

  if (mapping.targetColumn) {
    for (const r of rows) {
      const lbl = mapTargetLabel(r[mapping.targetColumn], mapping);
      if (lbl === 1) fraudCount++;
      else if (lbl === 0) legitCount++;
      else unknownCount++;
    }
    if (fraudCount === 0 && legitCount === 0) {
      warnings.push(
        `No rows matched target labels "${mapping.positiveLabel}" / "${mapping.negativeLabel}" in column "${mapping.targetColumn}". Check label mapping.`
      );
    } else if (fraudCount < 5 || legitCount < 5) {
      warnings.push(
        `Very few samples in minority class (${fraudCount} fraudulent, ${legitCount} legitimate). Stratified splits and SMOTE require sufficient minority examples.`
      );
    }
  } else {
    warnings.push(
      'No fraud label column mapped. Unsupervised anomaly detection (Isolation Forest & LOF) is available without labels.'
    );
  }

  if (totalMissingCells > 0) {
    warnings.push(`${totalMissingCells} missing cell(s) detected. You can clean or impute them in Transaction Analysis.`);
  }
  if (duplicateCount > 0) {
    warnings.push(`${duplicateCount} exact duplicate transaction row(s) detected.`);
  }

  const labeledTotal = fraudCount + legitCount;

  return {
    name,
    source,
    loadedAt: new Date().toISOString(),
    rowCount: rows.length,
    columnCount: headers.length,
    columns: headers,
    profiles,
    duplicateCount,
    totalMissingCells,
    classDistribution: {
      hasLabels,
      fraudCount,
      legitCount,
      unknownCount,
      fraudRate: labeledTotal > 0 ? (fraudCount / labeledTotal) * 100 : 0,
    },
    warnings,
  };
}

export function cleanDataset(
  headers: string[],
  rows: RawRow[],
  options: CleaningOptions,
  targetColumn: string | null
): { rows: RawRow[]; report: CleaningReport } {
  const originalRows = rows.length;
  let working = rows.map((r) => ({ ...r }));
  let duplicatesRemoved = 0;

  if (options.removeDuplicates) {
    const seen = new Set<string>();
    const deduped: RawRow[] = [];
    for (const r of working) {
      const key = headers.map((h) => (r[h] ?? '').trim()).join('\u0001');
      if (seen.has(key)) {
        duplicatesRemoved++;
      } else {
        seen.add(key);
        deduped.push(r);
      }
    }
    working = deduped;
  }

  // Compute imputation stats per column
  const colTypes = new Map<string, DataType>();
  const numFill = new Map<string, string>();
  const catFill = new Map<string, string>();

  for (const h of headers) {
    const type = detectColumnType(h, working);
    colTypes.set(h, type);
    if (type === 'numeric') {
      const nums = working
        .map((r) => parseNumericValue(r[h]))
        .filter((n): n is number => n !== null);
      if (options.numericImputation === 'mean' && nums.length > 0) {
        numFill.set(h, (nums.reduce((a, b) => a + b, 0) / nums.length).toFixed(4));
      } else if (options.numericImputation === 'median' && nums.length > 0) {
        numFill.set(h, computeMedian(nums).toFixed(4));
      } else {
        numFill.set(h, '0');
      }
    } else if (type === 'categorical') {
      const counts = new Map<string, number>();
      for (const r of working) {
        if (!isMissing(r[h])) {
          const v = r[h].trim();
          counts.set(v, (counts.get(v) ?? 0) + 1);
        }
      }
      let mode = 'Unknown';
      let best = 0;
      counts.forEach((cnt, val) => {
        if (cnt > best) {
          best = cnt;
          mode = val;
        }
      });
      catFill.set(h, options.categoricalImputation === 'mode' ? mode : 'Unknown');
    }
  }

  let rowsDropped = 0;
  let cellsImputed = 0;
  const cleaned: RawRow[] = [];

  for (const r of working) {
    let dropRow = false;
    const copy = { ...r };

    for (const h of headers) {
      if (h === targetColumn) continue;
      if (!isMissing(copy[h])) continue;
      const type = colTypes.get(h);
      if (type === 'numeric') {
        if (options.numericImputation === 'drop') {
          dropRow = true;
          break;
        }
        copy[h] = numFill.get(h) ?? '0';
        cellsImputed++;
      } else if (type === 'categorical') {
        if (options.categoricalImputation === 'drop') {
          dropRow = true;
          break;
        }
        copy[h] = catFill.get(h) ?? 'Unknown';
        cellsImputed++;
      }
    }

    if (dropRow) rowsDropped++;
    else cleaned.push(copy);
  }

  return {
    rows: cleaned,
    report: {
      originalRows,
      cleanedRows: cleaned.length,
      duplicatesRemoved,
      rowsDropped,
      cellsImputed,
      cleanedAt: new Date().toISOString(),
    },
  };
}
