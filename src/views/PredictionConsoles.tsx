import { useState } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle } from 'lucide-react';
import { ShapChart } from '../components/ShapChart.tsx';
import { apiFetch } from '../lib/api.ts';
import type {
  AccidentPredictionResult,
  CongestionPredictionResult,
  EtaPredictionResult,
  ModelAlgorithm,
  PriorityLevel,
  PriorityPredictionResult,
  RoadSegment,
} from '../types/ems.ts';

interface PredictionConsoleProps {
  mode: 'priority' | 'congestion' | 'eta' | 'accident';
  segments: RoadSegment[];
  onPredictionLogged: () => void;
}

export function PredictionConsoles({ mode, segments, onPredictionLogged }: PredictionConsoleProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // 1. Priority State
  const [prioInput, setPrioInput] = useState({
    severityScore: 8.2,
    heartRate: 128,
    spo2: 89,
    systolicBp: 92,
    patientAge: 64,
    distanceKm: 6.8,
    trafficDensity: 0.72,
    weatherSeverity: 1,
    roadCondition: 0,
    signalCount: 9,
    hourOfDay: 17,
    algorithm: '' as '' | ModelAlgorithm,
  });
  const [prioResult, setPrioResult] = useState<PriorityPredictionResult | null>(null);

  // 2. Congestion State
  const [congInput, setCongInput] = useState({
    segmentId: segments[4]?.id || 'S5',
    hourOfDay: 17,
    dayOfWeek: 2,
    vehicleDensity: 0.74,
    avgSpeedKmh: 24,
    weatherSeverity: 1,
    incidentNearby: 0,
    algorithm: '' as '' | ModelAlgorithm,
  });
  const [congResult, setCongResult] = useState<CongestionPredictionResult | null>(null);

  // 3. ETA State
  const [etaInput, setEtaInput] = useState({
    distanceKm: 7.4,
    congestionIndex: 0.66,
    avgSpeedKmh: 28,
    weatherSeverity: 1,
    signalCount: 10,
    roadCondition: 0,
    priorityLevel: 'Critical' as PriorityLevel,
    algorithm: '' as '' | ModelAlgorithm,
  });
  const [etaResult, setEtaResult] = useState<EtaPredictionResult | null>(null);

  // 4. Accident Risk State
  const [accInput, setAccInput] = useState({
    segmentId: segments[7]?.id || 'S8',
    trafficVolume: 960,
    weatherSeverity: 2,
    roadCondition: 1,
    hourOfDay: 18,
    historicalAccidents: 15,
    avgSpeedKmh: 44,
    visibilityKm: 3.6,
    algorithm: '' as '' | ModelAlgorithm,
  });
  const [accResult, setAccResult] = useState<AccidentPredictionResult | null>(null);

  async function runPrediction() {
    setLoading(true);
    setError(null);
    try {
      if (mode === 'priority') {
        const res = await apiFetch<PriorityPredictionResult>('/api/predict/priority', {
          method: 'POST',
          body: JSON.stringify({
            ...prioInput,
            algorithm: prioInput.algorithm || undefined,
          }),
        });
        setPrioResult(res);
      } else if (mode === 'congestion') {
        const res = await apiFetch<CongestionPredictionResult>('/api/predict/congestion', {
          method: 'POST',
          body: JSON.stringify({
            ...congInput,
            algorithm: congInput.algorithm || undefined,
          }),
        });
        setCongResult(res);
      } else if (mode === 'eta') {
        const res = await apiFetch<EtaPredictionResult>('/api/predict/eta', {
          method: 'POST',
          body: JSON.stringify({
            ...etaInput,
            algorithm: etaInput.algorithm || undefined,
          }),
        });
        setEtaResult(res);
      } else {
        const res = await apiFetch<AccidentPredictionResult>('/api/predict/accident', {
          method: 'POST',
          body: JSON.stringify({
            ...accInput,
            algorithm: accInput.algorithm || undefined,
          }),
        });
        setAccResult(res);
      }
      onPredictionLogged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed');
    } finally {
      setLoading(false);
    }
  }

  const activeAnomaly =
    mode === 'priority'
      ? prioResult?.anomaly
      : mode === 'congestion'
        ? congResult?.anomaly
        : mode === 'eta'
          ? etaResult?.anomaly
          : accResult?.anomaly;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left Parameter Console */}
      <div className="lg:col-span-4 rounded-lg border border-slate-800 bg-[#111827] p-5">
        <div className="mb-4">
          <h2 className="text-base font-semibold text-slate-100">
            {mode === 'priority' && 'Ambulance Priority Triage Inputs'}
            {mode === 'congestion' && 'Corridor Congestion Parameters'}
            {mode === 'eta' && 'Ambulance ETA Regression Inputs'}
            {mode === 'accident' && 'Road Segment Accident Risk Inputs'}
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Configure patient, traffic, or environmental conditions and execute live ML inference.
          </p>
        </div>

        {mode === 'priority' && (
          <div className="space-y-3.5 text-xs">
            <div>
              <div className="mb-1 flex justify-between text-slate-300">
                <span>Emergency Severity Score</span>
                <span className="font-mono tabular-nums text-cyan-400">{prioInput.severityScore} / 10</span>
              </div>
              <input
                type="range"
                min={1}
                max={10}
                step={0.1}
                value={prioInput.severityScore}
                onChange={(e) => setPrioInput({ ...prioInput, severityScore: Number(e.target.value) })}
                className="w-full accent-cyan-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Heart Rate (bpm)</label>
                <input
                  type="number"
                  value={prioInput.heartRate}
                  onChange={(e) => setPrioInput({ ...prioInput, heartRate: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">SpO2 (%)</label>
                <input
                  type="number"
                  value={prioInput.spo2}
                  onChange={(e) => setPrioInput({ ...prioInput, spo2: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Systolic BP</label>
                <input
                  type="number"
                  value={prioInput.systolicBp}
                  onChange={(e) => setPrioInput({ ...prioInput, systolicBp: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Patient Age</label>
                <input
                  type="number"
                  value={prioInput.patientAge}
                  onChange={(e) => setPrioInput({ ...prioInput, patientAge: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Distance (km)</label>
                <input
                  type="number"
                  step="0.2"
                  value={prioInput.distanceKm}
                  onChange={(e) => setPrioInput({ ...prioInput, distanceKm: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Traffic Density</label>
                <input
                  type="number"
                  step="0.05"
                  min={0.05}
                  max={1}
                  value={prioInput.trafficDensity}
                  onChange={(e) => setPrioInput({ ...prioInput, trafficDensity: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Weather</label>
                <select
                  value={prioInput.weatherSeverity}
                  onChange={(e) => setPrioInput({ ...prioInput, weatherSeverity: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
                >
                  <option value={0}>Clear</option>
                  <option value={1}>Light Rain</option>
                  <option value={2}>Heavy Rain / Fog</option>
                  <option value={3}>Severe Storm</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Model Algorithm</label>
                <select
                  value={prioInput.algorithm}
                  onChange={(e) => setPrioInput({ ...prioInput, algorithm: e.target.value as '' | ModelAlgorithm })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
                >
                  <option value="">Auto (Champion)</option>
                  <option value="xgboost">XGBoost</option>
                  <option value="random_forest">Random Forest</option>
                  <option value="lightgbm">LightGBM</option>
                  <option value="catboost">CatBoost</option>
                </select>
              </div>
            </div>
          </div>
        )}

        {mode === 'congestion' && (
          <div className="space-y-3.5 text-xs">
            <div>
              <label className="mb-1 block text-slate-400">Target Road Segment</label>
              <select
                value={congInput.segmentId}
                onChange={(e) => setCongInput({ ...congInput, segmentId: e.target.value })}
                className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
              >
                {segments.map((s) => (
                  <option key={s.id} value={s.id}>{s.name}</option>
                ))}
              </select>
            </div>

            <div>
              <div className="mb-1 flex justify-between text-slate-300">
                <span>Vehicle Density</span>
                <span className="font-mono tabular-nums text-cyan-400">{Math.round(congInput.vehicleDensity * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.08}
                max={0.98}
                step={0.02}
                value={congInput.vehicleDensity}
                onChange={(e) => setCongInput({ ...congInput, vehicleDensity: Number(e.target.value) })}
                className="w-full accent-cyan-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Hour (0–23)</label>
                <input
                  type="number"
                  min={0}
                  max={23}
                  value={congInput.hourOfDay}
                  onChange={(e) => setCongInput({ ...congInput, hourOfDay: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Avg Speed (km/h)</label>
                <input
                  type="number"
                  value={congInput.avgSpeedKmh}
                  onChange={(e) => setCongInput({ ...congInput, avgSpeedKmh: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Weather</label>
                <select
                  value={congInput.weatherSeverity}
                  onChange={(e) => setCongInput({ ...congInput, weatherSeverity: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
                >
                  <option value={0}>Clear</option>
                  <option value={1}>Light Rain</option>
                  <option value={2}>Heavy Rain / Fog</option>
                  <option value={3}>Severe Storm</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Incident Nearby</label>
                <select
                  value={congInput.incidentNearby}
                  onChange={(e) => setCongInput({ ...congInput, incidentNearby: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
                >
                  <option value={0}>No Incident</option>
                  <option value={1}>Active Lane Blockage</option>
                </select>
              </div>
            </div>

            <div>
              <label className="mb-1 block text-slate-400">Model Algorithm</label>
              <select
                value={congInput.algorithm}
                onChange={(e) => setCongInput({ ...congInput, algorithm: e.target.value as '' | ModelAlgorithm })}
                className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
              >
                <option value="">Auto (Champion)</option>
                <option value="xgboost">XGBoost</option>
                <option value="random_forest">Random Forest</option>
                <option value="lstm">LSTM Sequence</option>
                <option value="gru">GRU Sequence</option>
              </select>
            </div>
          </div>
        )}

        {mode === 'eta' && (
          <div className="space-y-3.5 text-xs">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Distance (km)</label>
                <input
                  type="number"
                  step="0.2"
                  value={etaInput.distanceKm}
                  onChange={(e) => setEtaInput({ ...etaInput, distanceKm: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Avg Speed (km/h)</label>
                <input
                  type="number"
                  value={etaInput.avgSpeedKmh}
                  onChange={(e) => setEtaInput({ ...etaInput, avgSpeedKmh: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
            </div>

            <div>
              <div className="mb-1 flex justify-between text-slate-300">
                <span>Corridor Congestion Index</span>
                <span className="font-mono tabular-nums text-cyan-400">{Math.round(etaInput.congestionIndex * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.98}
                step={0.02}
                value={etaInput.congestionIndex}
                onChange={(e) => setEtaInput({ ...etaInput, congestionIndex: Number(e.target.value) })}
                className="w-full accent-cyan-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Traffic Signals</label>
                <input
                  type="number"
                  min={0}
                  max={35}
                  value={etaInput.signalCount}
                  onChange={(e) => setEtaInput({ ...etaInput, signalCount: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Priority Tier</label>
                <select
                  value={etaInput.priorityLevel}
                  onChange={(e) => setEtaInput({ ...etaInput, priorityLevel: e.target.value as PriorityLevel })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
                >
                  <option value="Critical">Critical</option>
                  <option value="High">High</option>
                  <option value="Medium">Medium</option>
                  <option value="Low">Low</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Weather</label>
                <select
                  value={etaInput.weatherSeverity}
                  onChange={(e) => setEtaInput({ ...etaInput, weatherSeverity: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
                >
                  <option value={0}>Clear</option>
                  <option value={1}>Light Rain</option>
                  <option value={2}>Heavy Rain / Fog</option>
                  <option value={3}>Severe Storm</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Model Algorithm</label>
                <select
                  value={etaInput.algorithm}
                  onChange={(e) => setEtaInput({ ...etaInput, algorithm: e.target.value as '' | ModelAlgorithm })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
                >
                  <option value="">Auto (Champion)</option>
                  <option value="xgboost">XGBoost Regressor</option>
                  <option value="random_forest">Random Forest Regressor</option>
                  <option value="lstm">LSTM Regressor</option>
                </select>
              </div>
            </div>
          </div>
        )}

        {mode === 'accident' && (
          <div className="space-y-3.5 text-xs">
            <div>
              <label className="mb-1 block text-slate-400">Road Segment</label>
              <select
                value={accInput.segmentId}
                onChange={(e) => setAccInput({ ...accInput, segmentId: e.target.value })}
                className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
              >
                {segments.map((s) => (
                  <option key={s.id} value={s.id}>{s.name}</option>
                ))}
              </select>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Volume (veh/hr)</label>
                <input
                  type="number"
                  value={accInput.trafficVolume}
                  onChange={(e) => setAccInput({ ...accInput, trafficVolume: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Visibility (km)</label>
                <input
                  type="number"
                  step="0.5"
                  value={accInput.visibilityKm}
                  onChange={(e) => setAccInput({ ...accInput, visibilityKm: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 font-mono text-slate-100 tabular-nums"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Weather</label>
                <select
                  value={accInput.weatherSeverity}
                  onChange={(e) => setAccInput({ ...accInput, weatherSeverity: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
                >
                  <option value={0}>Clear</option>
                  <option value={1}>Light Rain</option>
                  <option value={2}>Heavy Rain / Fog</option>
                  <option value={3}>Severe Storm</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Road Surface</label>
                <select
                  value={accInput.roadCondition}
                  onChange={(e) => setAccInput({ ...accInput, roadCondition: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
                >
                  <option value={0}>Dry / Good</option>
                  <option value={1}>Wet / Worn</option>
                  <option value={2}>Flooded / Degraded</option>
                </select>
              </div>
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Model Algorithm</label>
              <select
                value={accInput.algorithm}
                onChange={(e) => setAccInput({ ...accInput, algorithm: e.target.value as '' | ModelAlgorithm })}
                className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-1.5 text-slate-100"
              >
                <option value="">Auto (Champion)</option>
                <option value="xgboost">XGBoost</option>
                <option value="random_forest">Random Forest</option>
                <option value="logistic_regression">Logistic Regression</option>
              </select>
            </div>
          </div>
        )}

        {error && (
          <div className="mt-4 rounded border border-rose-900 bg-rose-950/50 px-3 py-2 text-xs text-rose-300">
            {error}
          </div>
        )}

        <button
          type="button"
          onClick={runPrediction}
          disabled={loading}
          className="mt-5 w-full rounded bg-cyan-500 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60"
        >
          {loading ? 'Running Trained ML Pipeline...' : 'Run ML Prediction & SHAP'}
        </button>
      </div>

      {/* Right Prediction Output & Explainability Stage */}
      <div className="lg:col-span-8 space-y-6">
        {activeAnomaly?.isAnomaly && (
          <div className="flex items-start gap-3 rounded-lg border border-amber-700/60 bg-amber-950/30 p-3.5 text-xs text-amber-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <div>
              <span className="font-semibold">Anomaly Detected (Score {activeAnomaly.score})</span>
              <span className="mx-2 text-amber-500">·</span>
              <span>{activeAnomaly.reason}</span>
            </div>
          </div>
        )}

        {/* Empty prompt state before first click */}
        {((mode === 'priority' && !prioResult) ||
          (mode === 'congestion' && !congResult) ||
          (mode === 'eta' && !etaResult) ||
          (mode === 'accident' && !accResult)) && (
          <div className="rounded-lg border border-slate-800 bg-[#111827] p-8 text-center">
            <h3 className="text-sm font-semibold text-slate-200">Ready for Trained Model Inference</h3>
            <p className="mx-auto mt-1.5 max-w-md text-xs text-slate-400">
              Adjust parameters on the left and execute prediction to inspect multi-model consensus, uncertainty intervals, anomaly scores, and local SHAP attributions.
            </p>
            <button
              type="button"
              onClick={runPrediction}
              className="mt-4 rounded bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
            >
              Execute Initial Inference
            </button>
          </div>
        )}

        {/* Priority Result */}
        {mode === 'priority' && prioResult && (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Predicted Priority Tier</div>
                <div
                  className={`mt-2 text-2xl font-bold ${
                    prioResult.predictedPriority === 'Critical'
                      ? 'text-rose-400'
                      : prioResult.predictedPriority === 'High'
                        ? 'text-amber-400'
                        : prioResult.predictedPriority === 'Medium'
                          ? 'text-cyan-400'
                          : 'text-emerald-400'
                  }`}
                >
                  {prioResult.predictedPriority}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  {prioResult.dataSourceLabel} · {prioResult.modelUsed}
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Priority Acuity Score</div>
                <div className="mt-2 font-mono text-2xl font-semibold text-slate-100 tabular-nums">
                  {prioResult.priorityScore} <span className="text-xs text-slate-400">/ 100</span>
                </div>
                <div className="mt-1 text-[11px] text-slate-400">Expected urgency weighted index</div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Prediction Confidence</div>
                <div className="mt-2 font-mono text-2xl font-semibold text-cyan-400 tabular-nums">
                  {(prioResult.confidence * 100).toFixed(1)}%
                </div>
                <div className="mt-1 font-mono text-[11px] text-slate-400 tabular-nums">
                  Crit {(prioResult.classProbabilities.Critical * 100).toFixed(0)}% · High {(prioResult.classProbabilities.High * 100).toFixed(0)}%
                </div>
              </div>
            </div>

            <ShapChart contributions={prioResult.shapExplanation} />

            <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
              <h3 className="mb-3 text-sm font-semibold text-slate-100">Multi-Model Consensus Comparison</h3>
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-4 font-medium">Algorithm</th>
                    <th className="py-2 pr-4 font-medium">Predicted Priority</th>
                    <th className="py-2 text-right font-medium">Confidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {prioResult.modelComparison.map((mc) => (
                    <tr key={mc.algorithm}>
                      <td className="py-2 pr-4 text-slate-200">{mc.displayName}</td>
                      <td className="py-2 pr-4 font-medium text-cyan-400">{mc.prediction}</td>
                      <td className="py-2 text-right font-mono text-slate-300 tabular-nums">
                        {(mc.confidence * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {/* Congestion Result */}
        {mode === 'congestion' && congResult && (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Current Segment Congestion</div>
                <div className="mt-2 text-2xl font-bold text-amber-400">{congResult.currentLevel}</div>
                <div className="mt-1 text-[11px] text-slate-400">{congResult.segmentName}</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Congestion Load Index</div>
                <div className="mt-2 font-mono text-2xl font-semibold text-slate-100 tabular-nums">
                  {(congResult.congestionIndex * 100).toFixed(1)}%
                </div>
                <div className="mt-1 text-[11px] text-slate-400">Model: {congResult.modelUsed}</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Classification Confidence</div>
                <div className="mt-2 font-mono text-2xl font-semibold text-cyan-400 tabular-nums">
                  {(congResult.confidence * 100).toFixed(1)}%
                </div>
                <div className="mt-1 text-[11px] text-slate-400">Multi-horizon LSTM/GRU enabled</div>
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
              <h3 className="mb-1 text-sm font-semibold text-slate-100">
                Multi-Horizon Traffic Forecast (+5 / +15 / +30 / +60 min)
              </h3>
              <p className="mb-3 text-xs text-slate-400">
                Time-series trajectory predicted by trained XGBoost, LSTM, and GRU sequence horizons
              </p>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={congResult.horizons.map((h) => ({
                      horizon: `+${h.horizonMinutes}m`,
                      congestionPct: Number((h.congestionIndex * 100).toFixed(1)),
                      speedKmh: h.predictedSpeedKmh,
                    }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="horizon" stroke="#64748B" tick={{ fill: '#CBD5E1', fontSize: 12 }} />
                    <YAxis unit="%" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                    <Area type="monotone" dataKey="congestionPct" name="Congestion (%)" stroke="#06B6D4" fill="#06B6D4" fillOpacity={0.2} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
              <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
                {congResult.horizons.map((h) => (
                  <div key={h.horizonMinutes} className="rounded border border-slate-800 bg-[#0B0E17] p-2.5 text-xs">
                    <div className="font-mono text-slate-400">+{h.horizonMinutes} min</div>
                    <div className="mt-1 font-semibold text-slate-100">{h.predictedLevel}</div>
                    <div className="font-mono text-[11px] text-cyan-400 tabular-nums">
                      {(h.congestionIndex * 100).toFixed(0)}% · {h.predictedSpeedKmh} km/h
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <ShapChart contributions={congResult.shapExplanation} />
          </>
        )}

        {/* ETA Result */}
        {mode === 'eta' && etaResult && (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">ML Predicted Arrival Time</div>
                <div className="mt-2 font-mono text-2xl font-semibold text-cyan-400 tabular-nums">
                  {etaResult.predictedEtaMinutes} <span className="text-xs text-slate-400">min</span>
                </div>
                <div className="mt-1 font-mono text-[11px] text-slate-400 tabular-nums">
                  95% CI: [{etaResult.ciLowerMinutes}m – {etaResult.ciUpperMinutes}m]
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Prediction Uncertainty (±)</div>
                <div className="mt-2 font-mono text-2xl font-semibold text-slate-100 tabular-nums">
                  ±{etaResult.uncertaintyMinutes} <span className="text-xs text-slate-400">min</span>
                </div>
                <div className="mt-1 text-[11px] text-slate-400">Ensemble / residual variance</div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Congestion Delay vs Free-Flow</div>
                <div className="mt-2 font-mono text-2xl font-semibold text-amber-400 tabular-nums">
                  +{etaResult.estimatedDelayMinutes} <span className="text-xs text-slate-400">min</span>
                </div>
                <div className="mt-1 font-mono text-[11px] text-slate-400 tabular-nums">
                  Unpreempted baseline: {etaResult.baselineNoClearingEtaMinutes}m
                </div>
              </div>
            </div>

            <ShapChart contributions={etaResult.shapExplanation} subtitle="Minutes added or subtracted relative to baseline training ETA" />

            <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
              <h3 className="mb-3 text-sm font-semibold text-slate-100">Regressor Algorithm Comparison</h3>
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-4 font-medium">Regressor</th>
                    <th className="py-2 pr-4 text-right font-medium">Predicted ETA</th>
                    <th className="py-2 text-right font-medium">Holdout RMSE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {etaResult.modelComparison.map((mc) => (
                    <tr key={mc.algorithm}>
                      <td className="py-2 pr-4 text-slate-200">{mc.displayName}</td>
                      <td className="py-2 pr-4 text-right font-mono text-cyan-400 tabular-nums">{mc.etaMinutes} min</td>
                      <td className="py-2 text-right font-mono text-slate-300 tabular-nums">{mc.rmse} min</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {/* Accident Risk Result */}
        {mode === 'accident' && accResult && (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Accident Risk Score</div>
                <div
                  className={`mt-2 font-mono text-2xl font-semibold tabular-nums ${
                    accResult.riskTier === 'Critical'
                      ? 'text-rose-400'
                      : accResult.riskTier === 'Elevated'
                        ? 'text-amber-400'
                        : 'text-emerald-400'
                  }`}
                >
                  {accResult.riskScore}%
                </div>
                <div className="mt-1 text-[11px] text-slate-400">Tier: {accResult.riskTier}</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Predicted Probability</div>
                <div className="mt-2 font-mono text-2xl font-semibold text-slate-100 tabular-nums">
                  {accResult.accidentProbability.toFixed(3)}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">{accResult.segmentName}</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="text-xs text-slate-400">Active Classifier</div>
                <div className="mt-2 text-lg font-semibold text-cyan-400">{accResult.modelUsed}</div>
                <div className="mt-1 text-[11px] text-slate-400">Calibrated incident hazard scoring</div>
              </div>
            </div>

            <ShapChart contributions={accResult.shapExplanation} />

            <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
              <h3 className="mb-3 text-sm font-semibold text-slate-100">Risk Model Consensus</h3>
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-4 font-medium">Model</th>
                    <th className="py-2 pr-4 text-right font-medium">Incident Probability</th>
                    <th className="py-2 text-right font-medium">Holdout ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {accResult.modelComparison.map((mc) => (
                    <tr key={mc.algorithm}>
                      <td className="py-2 pr-4 text-slate-200">{mc.displayName}</td>
                      <td className="py-2 pr-4 text-right font-mono text-amber-400 tabular-nums">
                        {(mc.probability * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 text-right font-mono text-slate-300 tabular-nums">{mc.rocAuc}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
