export type UserRole = 'admin' | 'dispatcher' | 'ml_engineer' | 'operator';

export interface UserProfile {
  id: string;
  name: string;
  email: string;
  role: UserRole;
  createdAt: string;
  lastLoginAt?: string;
}

export interface AuthStatus {
  needsSetup: boolean;
  hasPasscodeEnv: boolean;
  authenticated: boolean;
  user: UserProfile | null;
}

export type PriorityLevel = 'Critical' | 'High' | 'Medium' | 'Low';
export type CongestionLevel = 'Low' | 'Moderate' | 'High' | 'Severe';

export type MLTaskId = 'priority' | 'congestion' | 'eta' | 'accident';

export type ModelAlgorithm =
  | 'random_forest'
  | 'xgboost'
  | 'lightgbm'
  | 'catboost'
  | 'lstm'
  | 'gru'
  | 'logistic_regression';

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  importance: number;
}

export interface ShapContribution {
  feature: string;
  label: string;
  featureValue: string | number;
  shapValue: number;
  direction: 'increases' | 'decreases';
}

export interface CurvePoint {
  x: number;
  y: number;
  threshold?: number;
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][];
}

export interface ModelMetrics {
  taskId: MLTaskId;
  algorithm: ModelAlgorithm;
  displayName: string;
  isChampion: boolean;
  taskType: 'classification' | 'regression';
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1Score?: number;
  rocAuc?: number;
  prAuc?: number;
  rmse?: number;
  mae?: number;
  r2?: number;
  cvMean: number;
  cvStd: number;
  trainSamples: number;
  testSamples: number;
  trainingDurationMs: number;
  trainedAt: string;
  hyperparameters: Record<string, number | string>;
  featureImportances: FeatureImportanceItem[];
  confusionMatrix?: ConfusionMatrixData;
  rocCurve?: CurvePoint[];
  prCurve?: CurvePoint[];
}

export interface HyperoptTrial {
  id: string;
  taskId: MLTaskId;
  algorithm: ModelAlgorithm;
  trialNumber: number;
  params: Record<string, number | string>;
  cvScore: number;
  durationMs: number;
  timestamp: string;
}

export interface DriftFeatureMetric {
  feature: string;
  label: string;
  psi: number;
  ksStat: number;
  status: 'Nominal' | 'Moderate Drift' | 'Significant Drift';
  trainMean: number;
  liveMean: number;
}

export interface DriftReport {
  taskId: MLTaskId;
  overallPsi: number;
  status: 'Nominal' | 'Moderate Drift' | 'Significant Drift';
  retrainRecommended: boolean;
  sampleCount: number;
  checkedAt: string;
  features: DriftFeatureMetric[];
}

export interface ClusterProfile {
  clusterId: number;
  algorithm: 'K-Means' | 'DBSCAN';
  label: string;
  size: number;
  avgVehicleDensity: number;
  avgSpeedKmh: number;
  avgCongestionScore: number;
  dominantPeakHour: number;
  weatherSensitivity: string;
}

export interface DatasetSummary {
  id: string;
  name: string;
  taskId: MLTaskId | 'network';
  description: string;
  rowCount: number;
  trainCount: number;
  testCount: number;
  splitRatio: number;
  leakageCheckPassed: boolean;
  leakageNotes: string;
  columns: string[];
  uploadedAt: string;
  source: 'built-in' | 'uploaded';
  sampleRows: Record<string, string | number>[];
  correlations: { featureA: string; featureB: string; r: number }[];
}

export interface PriorityPredictionInput {
  severityScore: number;
  heartRate: number;
  spo2: number;
  systolicBp: number;
  patientAge: number;
  distanceKm: number;
  trafficDensity: number;
  weatherSeverity: number;
  roadCondition: number;
  signalCount: number;
  hourOfDay: number;
  algorithm?: ModelAlgorithm;
}

export interface PriorityPredictionResult {
  id: string;
  predictedPriority: PriorityLevel;
  priorityScore: number;
  confidence: number;
  classProbabilities: Record<PriorityLevel, number>;
  modelUsed: ModelAlgorithm;
  modelComparison: { algorithm: ModelAlgorithm; displayName: string; prediction: PriorityLevel; confidence: number }[];
  shapExplanation: ShapContribution[];
  baseValue: number;
  anomaly: { isAnomaly: boolean; score: number; reason: string };
  timestamp: string;
  dataSourceLabel: 'Simulated Real-Time Input' | 'Empirical Test Inference';
}

export interface CongestionPredictionInput {
  segmentId: string;
  hourOfDay: number;
  dayOfWeek: number;
  vehicleDensity: number;
  avgSpeedKmh: number;
  weatherSeverity: number;
  incidentNearby: number;
  algorithm?: ModelAlgorithm;
}

export interface CongestionHorizonForecast {
  horizonMinutes: 5 | 15 | 30 | 60;
  predictedLevel: CongestionLevel;
  congestionIndex: number;
  predictedSpeedKmh: number;
  confidence: number;
}

export interface CongestionPredictionResult {
  id: string;
  segmentId: string;
  segmentName: string;
  currentLevel: CongestionLevel;
  congestionIndex: number;
  confidence: number;
  horizons: CongestionHorizonForecast[];
  modelUsed: ModelAlgorithm;
  modelComparison: { algorithm: ModelAlgorithm; displayName: string; prediction: CongestionLevel; confidence: number }[];
  shapExplanation: ShapContribution[];
  anomaly: { isAnomaly: boolean; score: number; reason: string };
  timestamp: string;
}

export interface EtaPredictionInput {
  distanceKm: number;
  congestionIndex: number;
  avgSpeedKmh: number;
  weatherSeverity: number;
  signalCount: number;
  roadCondition: number;
  priorityLevel: PriorityLevel;
  algorithm?: ModelAlgorithm;
}

export interface EtaPredictionResult {
  id: string;
  predictedEtaMinutes: number;
  uncertaintyMinutes: number;
  ciLowerMinutes: number;
  ciUpperMinutes: number;
  baselineNoClearingEtaMinutes: number;
  estimatedDelayMinutes: number;
  modelUsed: ModelAlgorithm;
  modelComparison: { algorithm: ModelAlgorithm; displayName: string; etaMinutes: number; rmse: number }[];
  shapExplanation: ShapContribution[];
  baseValue: number;
  anomaly: { isAnomaly: boolean; score: number; reason: string };
  timestamp: string;
}

export interface AccidentPredictionInput {
  segmentId: string;
  trafficVolume: number;
  weatherSeverity: number;
  roadCondition: number;
  hourOfDay: number;
  historicalAccidents: number;
  avgSpeedKmh: number;
  visibilityKm: number;
  algorithm?: ModelAlgorithm;
}

export interface AccidentPredictionResult {
  id: string;
  segmentId: string;
  segmentName: string;
  accidentProbability: number;
  riskScore: number;
  riskTier: 'Low' | 'Moderate' | 'Elevated' | 'Critical';
  modelUsed: ModelAlgorithm;
  modelComparison: { algorithm: ModelAlgorithm; displayName: string; probability: number; rocAuc: number }[];
  shapExplanation: ShapContribution[];
  anomaly: { isAnomaly: boolean; score: number; reason: string };
  timestamp: string;
}

export interface RoadNode {
  id: string;
  name: string;
  lat: number;
  lng: number;
  isHospital?: boolean;
  hasSignal: boolean;
}

export interface RoadSegment {
  id: string;
  name: string;
  from: string;
  to: string;
  distanceKm: number;
  lanes: number;
  speedLimitKmh: number;
  baseTrafficDensity: number;
  historicalAccidents: number;
  roadCondition: number;
  signalCount: number;
  // ML-enriched runtime values
  predictedCongestion?: CongestionLevel;
  congestionIndex?: number;
  predictedSpeedKmh?: number;
  accidentRiskScore?: number;
  predictedTravelMinutes?: number;
}

export interface RoutePathDetails {
  strategy: 'shortest' | 'fastest_ml';
  nodeIds: string[];
  segmentIds: string[];
  coordinates: [number, number][];
  totalDistanceKm: number;
  estimatedMinutes: number;
  avgCongestionIndex: number;
  cumulativeRiskScore: number;
  signalCount: number;
  segments: RoadSegment[];
}

export interface RouteComparisonResult {
  originId: string;
  destinationId: string;
  priority: PriorityLevel;
  weatherSeverity: number;
  incidentSegmentId?: string;
  shortestRoute: RoutePathDetails;
  fastestMlRoute: RoutePathDetails;
  timeSavedMinutes: number;
  riskReductionPct: number;
  recommendationNote: string;
}

export type SignalPhase = 'GREEN_CORRIDOR' | 'YELLOW_TRANSITION' | 'RED_CROSS';

export interface SimIntersection {
  nodeId: string;
  name: string;
  lat: number;
  lng: number;
  distanceAlongRouteKm: number;
  fixedSignalPhase: SignalPhase;
  adaptiveSignalPhase: SignalPhase;
  rlActionLabel: string;
  queueVehiclesFixed: number;
  queueVehiclesAdaptive: number;
  preempted: boolean;
}

export interface SimState {
  sessionId: string;
  running: boolean;
  tick: number;
  modeLabel: 'Simulated Real-Time Control';
  priority: PriorityLevel;
  weatherSeverity: number;
  trafficLoad: number;
  originName: string;
  destinationName: string;
  totalDistanceKm: number;
  ambulanceAdaptiveProgressKm: number;
  ambulanceFixedProgressKm: number;
  adaptiveLat: number;
  adaptiveLng: number;
  fixedLat: number;
  fixedLng: number;
  adaptiveElapsedSec: number;
  fixedElapsedSec: number;
  adaptiveWaitSec: number;
  fixedWaitSec: number;
  timeSavedSec: number;
  rlRewardCumulative: number;
  activeRlRecommendation: string;
  routeCoordinates: [number, number][];
  intersections: SimIntersection[];
  historySeries: { tick: number; fixedWaitSec: number; adaptiveWaitSec: number; adaptiveSpeedKmh: number; fixedSpeedKmh: number }[];
}

export interface PredictionLogEntry {
  id: string;
  taskId: MLTaskId;
  algorithm: ModelAlgorithm;
  summaryInput: string;
  predictedOutput: string;
  numericPrediction: number;
  actualOutcome?: string;
  numericActual?: number;
  confidence: number;
  isAnomaly: boolean;
  topShapFeature: string;
  createdAt: string;
  createdBy: string;
}

export interface AnalyticsOverview {
  totalPredictions: number;
  avgEtaErrorMinutes: number;
  avgAdaptiveTimeSavedPct: number;
  championModelsCount: number;
  activeDriftAlerts: number;
  priorityDistribution: { level: PriorityLevel; count: number }[];
  hourlyTrafficProfile: { hour: string; density: number; avgSpeed: number; incidents: number }[];
  weatherImpact: { weather: string; avgEtaMinutes: number; accidentProbPct: number; congestionIdx: number }[];
  predictedVsActualEta: { id: string; label: string; predicted: number; actual: number; error: number }[];
  confidenceHistogram: { bucket: string; count: number }[];
  clearingEffectiveness: { scenario: string; fixedMinutes: number; adaptiveMinutes: number; savingsPct: number }[];
  clusters: ClusterProfile[];
  driftReports: DriftReport[];
  segmentRiskRanking: RoadSegment[];
}
