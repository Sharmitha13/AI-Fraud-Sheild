import {
  computeMedian,
  computeQuantile,
  detectColumnType,
  isIsoLikeDate,
  isMissing,
  parseNumericValue,
} from './dataPipeline';
import type {
  ColumnMapping,
  EncodedFeatureSpec,
  EngineeredMatrix,
  FeaturePipelineState,
  RawRow,
} from './types';

function extractTimestampParts(
  rawVal: string | undefined,
  mode: 'iso' | 'seconds' | 'none'
): { hour: number; dayOfWeek: number; isNight: number } {
  if (!rawVal || isMissing(rawVal) || mode === 'none') {
    return { hour: 12, dayOfWeek: 3, isNight: 0 };
  }
  if (mode === 'iso') {
    const ms = Date.parse(rawVal);
    if (Number.isFinite(ms)) {
      const d = new Date(ms);
      const hour = d.getUTCHours();
      const dayOfWeek = d.getUTCDay();
      return { hour, dayOfWeek, isNight: hour < 6 || hour >= 22 ? 1 : 0 };
    }
  } else if (mode === 'seconds') {
    const secs = parseNumericValue(rawVal);
    if (secs !== null) {
      const totalHours = Math.floor(Math.abs(secs) / 3600);
      const hour = totalHours % 24;
      const dayOfWeek = Math.floor(totalHours / 24) % 7;
      return { hour, dayOfWeek, isNight: hour < 6 || hour >= 22 ? 1 : 0 };
    }
  }
  return { hour: 12, dayOfWeek: 3, isNight: 0 };
}

function detectTimestampMode(rows: RawRow[], timestampColumn: string | null): 'iso' | 'seconds' | 'none' {
  if (!timestampColumn) return 'none';
  const nonMissing = rows.map((r) => r[timestampColumn]).filter((v) => !isMissing(v)).slice(0, 40);
  if (nonMissing.length === 0) return 'none';
  const isoHits = nonMissing.filter((v) => isIsoLikeDate(v)).length;
  if (isoHits / nonMissing.length >= 0.6) return 'iso';
  const numHits = nonMissing.filter((v) => parseNumericValue(v) !== null).length;
  if (numHits / nonMissing.length >= 0.8) return 'seconds';
  return 'none';
}

function amountCategoryCode(amount: number): number {
  if (amount < 25) return 0; // Micro
  if (amount < 150) return 1; // Standard
  if (amount < 500) return 2; // Elevated
  return 3; // High
}

/**
 * Fits the feature engineering & StandardScaler pipeline strictly on training rows.
 * Excludes target column and identifier columns from predictive features.
 */
export function fitFeaturePipeline(
  headers: string[],
  trainRows: RawRow[],
  mapping: ColumnMapping
): FeaturePipelineState {
  const excluded = new Set<string>(mapping.excludedColumns);
  if (mapping.targetColumn) excluded.add(mapping.targetColumn);
  if (mapping.idColumn) excluded.add(mapping.idColumn);
  if (mapping.customerColumn) excluded.add(mapping.customerColumn);

  const numericColumns: string[] = [];
  const categoricalColumns: string[] = [];

  for (const h of headers) {
    if (excluded.has(h)) continue;
    if (h === mapping.timestampColumn) continue; // engineered into hour/day/night
    const type = detectColumnType(h, trainRows);
    if (type === 'numeric') {
      numericColumns.push(h);
    } else if (type === 'categorical') {
      // Skip ultra-high-cardinality text columns (> 25 unique levels)
      const uniq = new Set(trainRows.map((r) => (r[h] ?? '').trim()).filter(Boolean));
      if (uniq.size > 0 && uniq.size <= 25) {
        categoricalColumns.push(h);
      }
    }
  }

  const categoricalLevels: Record<string, string[]> = {};
  const categoricalModes: Record<string, string> = {};

  for (const col of categoricalColumns) {
    const counts = new Map<string, number>();
    for (const r of trainRows) {
      if (!isMissing(r[col])) {
        const v = r[col].trim();
        counts.set(v, (counts.get(v) ?? 0) + 1);
      }
    }
    const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
    categoricalModes[col] = sorted[0]?.[0] ?? 'Unknown';
    // Keep top 12 categories to prevent sparse explosion
    categoricalLevels[col] = sorted.slice(0, 12).map((e) => e[0]);
  }

  // Amount statistics fit on training rows only
  let globalAmountMean = 0;
  let globalAmountStd = 1;
  let highValueThreshold = 500;
  const customerStats: Record<string, { count: number; mean: number; std: number }> = {};

  if (mapping.amountColumn) {
    const amounts = trainRows
      .map((r) => parseNumericValue(r[mapping.amountColumn!]))
      .filter((n): n is number => n !== null);
    if (amounts.length > 0) {
      globalAmountMean = amounts.reduce((a, b) => a + b, 0) / amounts.length;
      const variance = amounts.reduce((a, b) => a + (b - globalAmountMean) ** 2, 0) / amounts.length;
      globalAmountStd = Math.max(1e-6, Math.sqrt(variance));
      highValueThreshold = computeQuantile(amounts, 0.9);
    }

    if (mapping.customerColumn) {
      const grouped = new Map<string, number[]>();
      for (const r of trainRows) {
        const cust = r[mapping.customerColumn];
        const amt = parseNumericValue(r[mapping.amountColumn]);
        if (!isMissing(cust) && amt !== null) {
          const key = cust.trim();
          const arr = grouped.get(key) ?? [];
          arr.push(amt);
          grouped.set(key, arr);
        }
      }
      grouped.forEach((vals, cust) => {
        const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
        const v = vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length;
        customerStats[cust] = {
          count: vals.length,
          mean,
          std: Math.max(1e-3, Math.sqrt(v)),
        };
      });
    }
  }

  const timestampMode = detectTimestampMode(trainRows, mapping.timestampColumn);

  // Build ordered feature specs
  const specs: EncodedFeatureSpec[] = [];
  for (const col of numericColumns) {
    specs.push({ name: col, sourceColumn: col, kind: 'numeric' });
  }

  if (timestampMode !== 'none') {
    specs.push({ name: 'tx_hour', sourceColumn: mapping.timestampColumn!, kind: 'engineered' });
    specs.push({ name: 'tx_day_of_week', sourceColumn: mapping.timestampColumn!, kind: 'engineered' });
    specs.push({ name: 'tx_is_night', sourceColumn: mapping.timestampColumn!, kind: 'engineered' });
  }

  if (mapping.amountColumn) {
    specs.push({ name: 'amount_log1p', sourceColumn: mapping.amountColumn, kind: 'engineered' });
    specs.push({ name: 'amount_category', sourceColumn: mapping.amountColumn, kind: 'engineered' });
    specs.push({ name: 'is_high_value', sourceColumn: mapping.amountColumn, kind: 'engineered' });
    if (mapping.customerColumn) {
      specs.push({ name: 'tx_frequency_customer', sourceColumn: mapping.customerColumn, kind: 'engineered' });
      specs.push({ name: 'amount_zscore_customer', sourceColumn: mapping.amountColumn, kind: 'engineered' });
    }
  }

  for (const col of categoricalColumns) {
    for (const lvl of categoricalLevels[col]) {
      specs.push({
        name: `${col}=${lvl}`,
        sourceColumn: col,
        kind: 'onehot',
        categoryValue: lvl,
      });
    }
  }

  const featureNames = specs.map((s) => s.name);

  // Build raw unscaled matrix for training rows to compute medians, means, stds
  const rawMatrix = buildRawMatrix(trainRows, {
    featureNames,
    specs,
    numericColumns,
    categoricalColumns,
    categoricalLevels,
    categoricalModes,
    highValueThreshold,
    globalAmountMean,
    globalAmountStd,
    customerStats,
    timestampMode,
    columnMapping: mapping,
    scaler: { means: [], stds: [], medians: [] },
  });

  const d = specs.length;
  const medians: number[] = new Array(d).fill(0);
  const means: number[] = new Array(d).fill(0);
  const stds: number[] = new Array(d).fill(1);

  for (let j = 0; j < d; j++) {
    const validVals: number[] = [];
    for (let i = 0; i < rawMatrix.length; i++) {
      const v = rawMatrix[i][j];
      if (Number.isFinite(v)) validVals.push(v);
    }
    const med = computeMedian(validVals);
    medians[j] = med;

    const imputed = rawMatrix.map((row) => (Number.isFinite(row[j]) ? row[j] : med));
    const mean = imputed.length > 0 ? imputed.reduce((a, b) => a + b, 0) / imputed.length : 0;
    const variance =
      imputed.length > 0
        ? imputed.reduce((a, b) => a + (b - mean) ** 2, 0) / imputed.length
        : 1;
    means[j] = mean;
    stds[j] = Math.sqrt(variance) > 1e-8 ? Math.sqrt(variance) : 1;
  }

  return {
    featureNames,
    specs,
    numericColumns,
    categoricalColumns,
    categoricalLevels,
    categoricalModes,
    highValueThreshold,
    globalAmountMean,
    globalAmountStd,
    customerStats,
    timestampMode,
    columnMapping: mapping,
    scaler: { means, stds, medians },
  };
}

function buildRawMatrix(rows: RawRow[], state: FeaturePipelineState): number[][] {
  const { specs, columnMapping, timestampMode, highValueThreshold, customerStats, globalAmountMean, globalAmountStd } = state;

  return rows.map((row) => {
    const amountRaw = columnMapping.amountColumn ? parseNumericValue(row[columnMapping.amountColumn]) : null;
    const amountForDerived = amountRaw !== null ? Math.max(0, amountRaw) : globalAmountMean;
    const tsParts = extractTimestampParts(
      columnMapping.timestampColumn ? row[columnMapping.timestampColumn] : undefined,
      timestampMode
    );
    const custKey = columnMapping.customerColumn && !isMissing(row[columnMapping.customerColumn])
      ? row[columnMapping.customerColumn].trim()
      : '';
    const custStat = custKey ? customerStats[custKey] : undefined;

    return specs.map((spec) => {
      if (spec.kind === 'numeric') {
        const val = parseNumericValue(row[spec.sourceColumn]);
        return val === null ? Number.NaN : val;
      }
      if (spec.kind === 'onehot') {
        const raw = isMissing(row[spec.sourceColumn])
          ? state.categoricalModes[spec.sourceColumn] ?? 'Unknown'
          : row[spec.sourceColumn].trim();
        return raw === spec.categoryValue ? 1 : 0;
      }
      // Engineered features
      switch (spec.name) {
        case 'tx_hour':
          return tsParts.hour;
        case 'tx_day_of_week':
          return tsParts.dayOfWeek;
        case 'tx_is_night':
          return tsParts.isNight;
        case 'amount_log1p':
          return Math.log1p(amountForDerived);
        case 'amount_category':
          return amountCategoryCode(amountForDerived);
        case 'is_high_value':
          return amountForDerived >= highValueThreshold ? 1 : 0;
        case 'tx_frequency_customer':
          return custStat ? custStat.count : 1;
        case 'amount_zscore_customer': {
          if (custStat && custStat.count >= 2) {
            return (amountForDerived - custStat.mean) / custStat.std;
          }
          return (amountForDerived - globalAmountMean) / globalAmountStd;
        }
        default:
          return 0;
      }
    });
  });
}

/**
 * Applies a previously fit feature pipeline & StandardScaler to new rows
 * (test set, batch uploads, or manual single-transaction predictions).
 */
export function transformWithPipeline(
  rows: RawRow[],
  state: FeaturePipelineState
): EngineeredMatrix {
  const raw = buildRawMatrix(rows, state);
  const { medians, means, stds } = state.scaler;

  const X = raw.map((vec) =>
    vec.map((val, j) => {
      const imputed = Number.isFinite(val) ? val : medians[j] ?? 0;
      const mean = means[j] ?? 0;
      const std = stds[j] && stds[j] > 1e-8 ? stds[j] : 1;
      const z = (imputed - mean) / std;
      // Clip extreme outliers at [-10, 10] for numerical stability
      return Math.max(-10, Math.min(10, z));
    })
  );

  return { X, featureNames: state.featureNames };
}
