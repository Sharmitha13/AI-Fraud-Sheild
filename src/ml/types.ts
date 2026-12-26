export type RawRow = Record<string, string>;

export type DataType = 'numeric' | 'categorical' | 'timestamp' | 'identifier' | 'empty';

export interface ColumnProfile {
  name: string;
  dataType: DataType;
  missingCount: number;
  missingPercent: number;
  uniqueCount: number;
  sampleValues: string[];
  mean?: number;
  std?: number;
  min?: number;
  max?: number;
  median?: number;
}

export interface ColumnMapping {
  targetColumn: string | null; // null => unsupervised mode
  positiveLabel: string; // e.g., '1', 'YES', 'fraudulent'
  negativeLabel: string; // e.g., '0', 'NO', 'legitimate'
  amountColumn: string | null;
  timestampColumn: string | null;
  idColumn: string | null;
  customerColumn: string | null;
  excludedColumns: string[]; // identifiers or ignored cols
}

export interface DatasetInfo {
  name: string;
  source: 'sample' | 'uploaded';
  loadedAt: string;
  rowCount: number;
  columnCount: number;
  columns: string[];
  profiles: ColumnProfile[];
  duplicateCount: number;
  totalMissingCells: number;
  classDistribution: {
    hasLabels: boolean;
    fraudCount: number;
    legitCount: number;
    unknownCount: number;
    fraudRate: number;
  };
  warnings: string[];
}

export interface CleaningOptions {
  removeDuplicates: boolean;
  numericImputation: 'median' | 'mean' | 'zero' | 'drop';
  categoricalImputation: 'mode' | 'unknown' | 'drop';
}

export interface CleaningReport {
  originalRows: number;
  cleanedRows: number;
  duplicatesRemoved: number;
  rowsDropped: number;
  cellsImputed: number;
  cleanedAt: string;
}

export interface EncodedFeatureSpec {
  name: string;
  sourceColumn: string;
  kind: 'numeric' | 'engineered' | 'onehot';
  categoryValue?: string;
}

export interface ScalerState {
  means: number[];
  stds: number[];
  medians: number[];
}

export interface FeaturePipelineState {
  featureNames: string[];
  specs: EncodedFeatureSpec[];
  numericColumns: string[];
  categoricalColumns: string[];
  categoricalLevels: Record<string, string[]>;
  categoricalModes: Record<string, string>;
  highValueThreshold: number; // fit on training split (90th percentile)
  globalAmountMean: number;
  globalAmountStd: number;
  customerStats: Record<string, { count: number; mean: number; std: number }>;
  timestampMode: 'iso' | 'seconds' | 'none';
  columnMapping: ColumnMapping;
  scaler: ScalerState;
}

export interface EngineeredMatrix {
  X: number[][];
  featureNames: string[];
}

export interface LogisticRegressionModel {
  type: 'logistic_regression';
  weights: number[];
  bias: number;
  learningRate: number;
  l2Lambda: number;
  iterations: number;
}

export interface TreeNode {
  isLeaf: boolean;
  value: number; // probability for RF leaf, residual delta for GBDT leaf
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

export interface RandomForestModel {
  type: 'random_forest';
  trees: TreeNode[];
  featureImportances: number[];
  nEstimators: number;
  maxDepth: number;
}

export interface GradientBoostingModel {
  type: 'gradient_boosting';
  baseLogOdds: number;
  learningRate: number;
  trees: TreeNode[];
  featureImportances: number[];
  nEstimators: number;
  maxDepth: number;
}

export type ClassifierArtifact =
  | LogisticRegressionModel
  | RandomForestModel
  | GradientBoostingModel;

export type ModelKey = 'logistic_regression' | 'random_forest' | 'gradient_boosting';

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface CurvePoint {
  x: number;
  y: number;
  threshold: number;
}

export interface ClassReportRow {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ModelEvaluation {
  modelKey: ModelKey;
  displayName: string;
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number;
  prAuc: number;
  compositeScore: number; // 0.45 * prAuc + 0.35 * recall + 0.20 * f1
  confusionMatrix: ConfusionMatrix;
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
  classificationReport: ClassReportRow[];
  cvMetrics?: {
    folds: number;
    meanRecall: number;
    meanPrecision: number;
    meanF1: number;
    meanPrAuc: number;
    meanRocAuc: number;
  };
  featureImportance: { feature: string; importance: number }[];
  trainDurationMs: number;
  smoteApplied: boolean;
  smoteSyntheticCount: number;
  trainSamples: number;
  testSamples: number;
}

export interface IsolationTreeNode {
  isLeaf: boolean;
  size: number;
  splitFeature?: number;
  splitValue?: number;
  left?: IsolationTreeNode;
  right?: IsolationTreeNode;
}

export interface IsolationForestModel {
  trees: IsolationTreeNode[];
  sampleSize: number;
  nEstimators: number;
  contamination: number;
  scoreThreshold: number; // threshold above which sample is anomalous
  featureNames: string[];
  trainedAt: string;
}

export interface LOFModel {
  referencePoints: number[][]; // stored training matrix for novelty detection
  referenceLRD: number[];
  referenceKDist: number[];
  k: number;
  contamination: number;
  scoreThreshold: number; // LOF ratio threshold above which point is anomalous
  novelty: true;
  featureNames: string[];
  trainedAt: string;
}

export interface AnomalyRowResult {
  rowIndex: number;
  transactionId: string;
  amount: number | null;
  timestamp: string | null;
  iforestScore: number; // 0..1 higher = more anomalous
  iforestAnomaly: boolean;
  lofScore: number; // >= 0 (>1 indicates sparser neighborhood; novelty detection)
  lofAnomaly: boolean;
  combinedAnomaly: boolean;
  actualLabel: number | null;
  raw: RawRow;
}

export interface RiskThresholds {
  lowMax: number; // default 29 => Low: 0-29
  mediumMax: number; // default 69 => Medium: 30-69, High: 70-100
  predictionThreshold: number; // default 0.50
}

export type RiskLevel = 'Low' | 'Medium' | 'High';

export interface ScoredTransaction {
  rowIndex: number;
  transactionId: string;
  amount: number | null;
  timestamp: string | null;
  customerId: string | null;
  fraudProbability: number; // 0..1 from supervised classifier
  riskScore: number; // 0..100
  riskLevel: RiskLevel;
  predictionStatus: 'Fraudulent' | 'Legitimate';
  actualLabel: number | null;
  iforestScore: number | null; // separate anomaly output (NOT a probability)
  iforestAnomaly: boolean | null;
  lofScore: number | null; // separate anomaly output (NOT a probability)
  lofAnomaly: boolean | null;
  anomalyDetected: boolean;
  riskIndicators: string[];
  alertDescription: string;
  raw: RawRow;
}

export interface TrainingConfig {
  testSize: number; // e.g., 0.25
  useSmote: boolean;
  smoteK: number;
  cvFolds: number;
  threshold: number;
  randomSeed: number;
  nEstimators: number;
  maxDepth: number;
}

export interface TrainedBundle {
  metadata: {
    version: string;
    trainedAt: string;
    datasetName: string;
    rowCount: number;
    featureCount: number;
    bestModelKey: ModelKey;
    bestModelName: string;
    threshold: number;
    useSmote: boolean;
    smoteSyntheticCount: number;
    targetColumn: string;
    positiveLabel: string;
    negativeLabel: string;
    testSize: number;
    cvFolds: number;
    selectionCriteria: string;
  };
  pipeline: FeaturePipelineState;
  models: Record<ModelKey, ClassifierArtifact>;
  evaluations: Record<ModelKey, ModelEvaluation>;
  bestModelKey: ModelKey;
  isolationForest: IsolationForestModel | null;
  lofModel: LOFModel | null;
}

export type AppPage =
  | 'dashboard'
  | 'analysis'
  | 'prediction'
  | 'anomaly'
  | 'training'
  | 'alerts'
  | 'reports';
