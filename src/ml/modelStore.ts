import type { TrainedBundle } from './types';

const STORAGE_KEY_BUNDLE = 'fraudshield_ai_trained_bundle_v1';
const STORAGE_KEY_META = 'fraudshield_ai_model_metadata_v1';

export interface SaveResult {
  ok: boolean;
  message: string;
  sizeKB?: number;
}

export function saveModelBundle(bundle: TrainedBundle): SaveResult {
  try {
    const serialized = JSON.stringify(bundle);
    const sizeKB = Math.round((serialized.length * 2) / 1024);
    localStorage.setItem(STORAGE_KEY_BUNDLE, serialized);
    localStorage.setItem(STORAGE_KEY_META, JSON.stringify(bundle.metadata));
    return {
      ok: true,
      sizeKB,
      message: `Saved fraud_model, isolation_forest, lof_model, and model_metadata locally (${sizeKB} KB).`,
    };
  } catch (err) {
    return {
      ok: false,
      message: `Could not persist model artifacts to browser storage: ${
        err instanceof Error ? err.message : 'storage quota exceeded'
      }. You can still export them as JSON.`,
    };
  }
}

export function loadModelBundle(): TrainedBundle | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_BUNDLE);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as TrainedBundle;
    if (!parsed || !parsed.models || !parsed.pipeline || !parsed.metadata) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function clearModelBundle(): void {
  localStorage.removeItem(STORAGE_KEY_BUNDLE);
  localStorage.removeItem(STORAGE_KEY_META);
}

export function validateImportedBundle(rawJson: string): TrainedBundle {
  const parsed = JSON.parse(rawJson) as TrainedBundle;
  if (!parsed.metadata || !parsed.pipeline || !parsed.models || !parsed.bestModelKey) {
    throw new Error('Invalid artifact file: missing metadata, pipeline, or model definitions.');
  }
  return parsed;
}
