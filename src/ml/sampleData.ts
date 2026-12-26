import { serializeCSV } from './csv';
import type { RawRow } from './types';

/** Deterministic seeded PRNG (mulberry32) */
export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number, mean = 0, std = 1): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + z * std;
}

const MERCHANT_CATEGORIES = [
  'Groceries',
  'Electronics',
  'Travel',
  'Dining',
  'Fuel',
  'Online Retail',
  'Wire Transfer',
  'Utilities',
];

const CHANNELS = ['POS Chip', 'Online Web', 'Mobile App', 'Contactless', 'ATM'];

const COUNTRIES = ['US', 'GB', 'CA', 'DE', 'SG', 'IN', 'NG', 'RO'];

export interface SampleDatasetBundle {
  headers: string[];
  rows: RawRow[];
  csvText: string;
}

/**
 * Generates a realistic, deterministic 450-row financial transaction dataset
 * suitable for immediate analysis, SMOTE training, anomaly detection, and CSV export.
 * Features approximate real-world banking & Kaggle Credit Card Fraud distributions.
 */
export function generateSampleDataset(seed = 202609, rowCount = 450): SampleDatasetBundle {
  const rng = createRng(seed);
  const headers = [
    'Transaction_ID',
    'Timestamp',
    'Customer_ID',
    'Amount',
    'Merchant_Category',
    'Channel',
    'Card_Present',
    'Country',
    'V1_Behavior',
    'V2_Velocity',
    'V3_DeviceTrust',
    'V4_GeoDeviation',
    'Class',
  ];

  const startMs = Date.UTC(2026, 11, 1, 0, 0, 0); // 1 Dec 2026
  const totalSpanMs = 24 * 24 * 3600 * 1000; // 24 days
  const customerPool = Array.from({ length: 65 }, (_, i) => `CUST-${String(1001 + i).padStart(4, '0')}`);

  const rows: RawRow[] = [];

  for (let i = 0; i < rowCount; i++) {
    const isFraud = rng() < 0.088; // ~8.8% fraud prevalence for meaningful evaluation
    const txId = `TXN-${String(100001 + i).padStart(6, '0')}`;
    const customerId = customerPool[Math.floor(rng() * customerPool.length)];

    // Legitimate transactions cluster during daytime; fraudulent skew late-night/early-morning
    const dayOffset = Math.floor(rng() * 24);
    const hour = isFraud
      ? (rng() < 0.62 ? Math.floor(rng() * 6) : Math.floor(rng() * 24))
      : Math.min(23, Math.max(0, Math.round(gaussian(rng, 14, 4.3))));
    const minute = Math.floor(rng() * 60);
    const second = Math.floor(rng() * 60);
    const tsMs = startMs + dayOffset * 86400000 + hour * 3600000 + minute * 60000 + second * 1000;
    const timestamp = new Date(Math.min(startMs + totalSpanMs, tsMs)).toISOString().replace('T', ' ').slice(0, 19);

    let amount: number;
    let merchant: string;
    let channel: string;
    let cardPresent: string;
    let country: string;
    let v1: number;
    let v2: number;
    let v3: number;
    let v4: number;

    if (isFraud) {
      // Blend of high-value transfers/electronics and smaller card-testing charges
      const isCardTest = rng() < 0.2;
      amount = isCardTest
        ? Math.max(1.2, Math.abs(gaussian(rng, 6.5, 4.5)))
        : Math.max(180, Math.exp(gaussian(rng, 6.95, 0.72)));
      const fraudMerchants = ['Wire Transfer', 'Electronics', 'Online Retail', 'Travel'];
      merchant = fraudMerchants[Math.floor(rng() * fraudMerchants.length)];
      channel = rng() < 0.74 ? 'Online Web' : rng() < 0.6 ? 'Mobile App' : 'ATM';
      cardPresent = rng() < 0.18 ? 'Yes' : 'No';
      country = rng() < 0.45 ? COUNTRIES[6 + Math.floor(rng() * 2)] : COUNTRIES[Math.floor(rng() * 6)];
      v1 = gaussian(rng, -2.15, 1.05);
      v2 = gaussian(rng, 2.05, 0.98);
      v3 = gaussian(rng, -1.75, 1.02);
      v4 = gaussian(rng, 1.85, 0.95);
    } else {
      amount = Math.max(4.5, Math.exp(gaussian(rng, 4.15, 0.88)));
      merchant = MERCHANT_CATEGORIES[Math.floor(rng() * MERCHANT_CATEGORIES.length)];
      channel = CHANNELS[Math.floor(rng() * CHANNELS.length)];
      cardPresent = channel === 'Online Web' ? 'No' : rng() < 0.84 ? 'Yes' : 'No';
      country = rng() < 0.92 ? COUNTRIES[Math.floor(rng() * 4)] : COUNTRIES[Math.floor(rng() * 6)];
      v1 = gaussian(rng, 0.2, 0.92);
      v2 = gaussian(rng, -0.18, 0.88);
      v3 = gaussian(rng, 0.16, 0.91);
      v4 = gaussian(rng, -0.15, 0.86);
    }

    // Small realistic amount of noise: ~1.5% missing values and occasional border cases
    const maybeMissingV3 = rng() < 0.015;

    rows.push({
      Transaction_ID: txId,
      Timestamp: timestamp,
      Customer_ID: customerId,
      Amount: amount.toFixed(2),
      Merchant_Category: merchant,
      Channel: channel,
      Card_Present: cardPresent,
      Country: country,
      V1_Behavior: v1.toFixed(4),
      V2_Velocity: v2.toFixed(4),
      V3_DeviceTrust: maybeMissingV3 ? '' : v3.toFixed(4),
      V4_GeoDeviation: v4.toFixed(4),
      Class: isFraud ? '1' : '0',
    });
  }

  // Sort chronologically by timestamp for clean dashboard trends
  rows.sort((a, b) => a.Timestamp.localeCompare(b.Timestamp));

  // Inject 3 realistic duplicate records so duplicate detection is demonstrable
  if (rows.length > 50) {
    rows.push({ ...rows[18] });
    rows.push({ ...rows[142] });
    rows.push({ ...rows[289] });
  }

  return {
    headers,
    rows,
    csvText: serializeCSV(headers, rows),
  };
}
