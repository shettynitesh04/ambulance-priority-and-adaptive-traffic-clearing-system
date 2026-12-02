import { useEffect, useState } from 'react';
import type { ChangeEvent, FormEvent } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download, FileSpreadsheet, Printer, RefreshCw, Trash2, UserPlus } from 'lucide-react';
import { apiFetch, downloadTextFile } from '../lib/api.ts';
import type {
  AnalyticsOverview,
  AuthStatus,
  DatasetSummary,
  HyperoptTrial,
  MLTaskId,
  ModelAlgorithm,
  ModelMetrics,
  PredictionLogEntry,
  UserProfile,
  UserRole,
} from '../types/ems.ts';

interface MlOpsAndAdminProps {
  mode: 'datasets' | 'training' | 'history' | 'users' | 'reports';
  datasets: DatasetSummary[];
  models: ModelMetrics[];
  trials: HyperoptTrial[];
  predictions: PredictionLogEntry[];
  analytics: AnalyticsOverview;
  authStatus: AuthStatus;
  onRequireAuth: () => void;
  onRefreshAll: () => Promise<void>;
}

export function MlOpsAndAdmin({
  mode,
  datasets,
  models,
  trials,
  predictions,
  analytics,
  authStatus,
  onRequireAuth,
  onRefreshAll,
}: MlOpsAndAdminProps) {
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Dataset Upload State
  const [selectedDsId, setSelectedDsId] = useState(datasets[0]?.id || '');
  const [uploadName, setUploadName] = useState('');
  const [uploadTask, setUploadTask] = useState<MLTaskId | 'network'>('priority');
  const [uploadCsv, setUploadCsv] = useState('');
  const [uploading, setUploading] = useState(false);

  // Training & Hyperopt State
  const [tuneTask, setTuneTask] = useState<MLTaskId>('priority');
  const [tuneAlg, setTuneAlg] = useState<ModelAlgorithm>('xgboost');
  const [nTrials, setNTrials] = useState(8);
  const [rfTrees, setRfTrees] = useState(24);
  const [xgbTrees, setXgbTrees] = useState(28);
  const [xgbLr, setXgbLr] = useState(0.16);
  const [busyTrain, setBusyTrain] = useState(false);

  // History State
  const [taskFilter, setTaskFilter] = useState<'all' | MLTaskId>('all');
  const [searchTerm, setSearchTerm] = useState('');
  const [editingActualId, setEditingActualId] = useState<string | null>(null);
  const [actualText, setActualText] = useState('');

  // Users State
  const [usersList, setUsersList] = useState<UserProfile[]>([]);
  const [newName, setNewName] = useState('');
  const [newEmail, setNewEmail] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [newRole, setNewRole] = useState<UserRole>('dispatcher');

  useEffect(() => {
    if (mode === 'users' && authStatus.authenticated && authStatus.user?.role === 'admin') {
      void loadUsers();
    }
  }, [mode, authStatus]);

  async function loadUsers() {
    try {
      const list = await apiFetch<UserProfile[]>('/api/users');
      setUsersList(list);
    } catch {
      // Ignore if non-admin
    }
  }

  function handleCsvFilePick(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!uploadName) setUploadName(file.name.replace(/\.csv$/i, ''));
    const reader = new FileReader();
    reader.onload = () => {
      setUploadCsv(String(reader.result || ''));
    };
    reader.readAsText(file);
  }

  async function submitDatasetUpload(e: FormEvent) {
    e.preventDefault();
    if (!authStatus.authenticated) {
      onRequireAuth();
      return;
    }
    setErrorMsg(null);
    setStatusMsg(null);
    setUploading(true);
    try {
      await apiFetch('/api/datasets/upload', {
        method: 'POST',
        body: JSON.stringify({ name: uploadName, taskId: uploadTask, csvContent: uploadCsv }),
      });
      setStatusMsg('Dataset validated, partitioned (80/20), and registered.');
      setUploadName('');
      setUploadCsv('');
      await onRefreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  }

  async function triggerRetrain() {
    if (!authStatus.authenticated) {
      onRequireAuth();
      return;
    }
    setErrorMsg(null);
    setStatusMsg(null);
    setBusyTrain(true);
    try {
      await apiFetch('/api/ml/train', {
        method: 'POST',
        body: JSON.stringify({
          customParams: {
            random_forest: { nEstimators: rfTrees, maxDepth: 6 },
            xgboost: { nEstimators: xgbTrees, learningRate: xgbLr, maxDepth: 4 },
          },
        }),
      });
      setStatusMsg('All 4 ML pipelines retrained on non-overlapping 80/20 splits and champion models updated.');
      await onRefreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Training failed');
    } finally {
      setBusyTrain(false);
    }
  }

  async function triggerHyperopt() {
    if (!authStatus.authenticated) {
      onRequireAuth();
      return;
    }
    setErrorMsg(null);
    setStatusMsg(null);
    setBusyTrain(true);
    try {
      const res = await apiFetch<{ bestTrial: HyperoptTrial }>('/api/ml/tune', {
        method: 'POST',
        body: JSON.stringify({ taskId: tuneTask, algorithm: tuneAlg, nTrials }),
      });
      setStatusMsg(
        `Completed ${nTrials} tuning trials for ${tuneTask}/${tuneAlg}. Best validation score: ${res.bestTrial.cvScore}.`,
      );
      await onRefreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Hyperparameter search failed');
    } finally {
      setBusyTrain(false);
    }
  }

  async function saveActualOutcome(id: string) {
    if (!authStatus.authenticated) {
      onRequireAuth();
      return;
    }
    setErrorMsg(null);
    try {
      const numeric = Number(actualText);
      await apiFetch(`/api/predictions/${id}/actual`, {
        method: 'PATCH',
        body: JSON.stringify({
          actualOutcome: actualText,
          numericActual: Number.isNaN(numeric) ? undefined : numeric,
        }),
      });
      setEditingActualId(null);
      setActualText('');
      await onRefreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Update failed');
    }
  }

  async function handleCreateUser(e: FormEvent) {
    e.preventDefault();
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      await apiFetch('/api/users', {
        method: 'POST',
        body: JSON.stringify({ name: newName, email: newEmail, password: newPassword, role: newRole }),
      });
      setNewName('');
      setNewEmail('');
      setNewPassword('');
      setStatusMsg('User account created.');
      await loadUsers();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to create user');
    }
  }

  async function handleRoleChange(id: string, role: UserRole) {
    setErrorMsg(null);
    try {
      await apiFetch(`/api/users/${id}/role`, {
        method: 'PATCH',
        body: JSON.stringify({ role }),
      });
      await loadUsers();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to update role');
    }
  }

  async function handleDeleteUser(id: string) {
    setErrorMsg(null);
    try {
      await apiFetch(`/api/users/${id}`, { method: 'DELETE' });
      await loadUsers();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to remove user');
    }
  }

  // Page 11: Dataset Management
  if (mode === 'datasets') {
    const activeDs = datasets.find((d) => d.id === selectedDsId) || datasets[0];
    return (
      <div className="space-y-6">
        {statusMsg && <div className="rounded border border-emerald-800 bg-emerald-950/40 px-4 py-2.5 text-xs text-emerald-300">{statusMsg}</div>}
        {errorMsg && <div className="rounded border border-rose-900 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-300">{errorMsg}</div>}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-7 rounded-lg border border-slate-800 bg-[#111827] p-4">
            <h2 className="mb-1 text-base font-semibold text-slate-100">Registered Training & Holdout Datasets</h2>
            <p className="mb-4 text-xs text-slate-400">
              Strict 80/20 non-overlapping train/test partitions with automated leakage verification
            </p>
            <div className="divide-y divide-slate-800">
              {datasets.map((ds) => (
                <div
                  key={ds.id}
                  onClick={() => setSelectedDsId(ds.id)}
                  className={`cursor-pointer py-3 px-2 rounded transition-colors ${
                    activeDs?.id === ds.id ? 'bg-cyan-500/10' : 'hover:bg-slate-800/40'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-medium text-slate-100">{ds.name}</span>
                    <span className="font-mono text-xs text-emerald-400">
                      {ds.leakageCheckPassed ? '● Leakage Audit Passed' : '▲ Audit Warning'}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">{ds.description}</p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-400 tabular-nums">
                    <span>{ds.rowCount} rows</span>
                    <span>·</span>
                    <span>Train: {ds.trainCount}</span>
                    <span>·</span>
                    <span>Test: {ds.testCount}</span>
                    <span>·</span>
                    <span className="capitalize">{ds.source}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <form onSubmit={submitDatasetUpload} className="lg:col-span-5 rounded-lg border border-slate-800 bg-[#111827] p-5 space-y-3.5 text-xs">
            <div className="flex items-center gap-2">
              <FileSpreadsheet className="h-4 w-4 text-cyan-400" />
              <h3 className="text-sm font-semibold text-slate-100">Upload Custom CSV Dataset</h3>
            </div>
            <p className="text-slate-400">
              Upload comma-separated telemetry records (min 15 rows) for automated schema profiling and 80/20 splitting.
            </p>
            <div>
              <label className="mb-1 block text-slate-300">Dataset Name</label>
              <input
                type="text"
                required
                value={uploadName}
                onChange={(e) => setUploadName(e.target.value)}
                placeholder="e.g., Downtown Peak Corridor Q4"
                className="w-full rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-slate-300">Target ML Task</label>
              <select
                value={uploadTask}
                onChange={(e) => setUploadTask(e.target.value as MLTaskId | 'network')}
                className="w-full rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-slate-100"
              >
                <option value="priority">Ambulance Priority</option>
                <option value="congestion">Traffic Congestion</option>
                <option value="eta">Ambulance ETA</option>
                <option value="accident">Accident Risk</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-slate-300">Choose CSV File</label>
              <input
                type="file"
                accept=".csv,text/csv"
                onChange={handleCsvFilePick}
                className="w-full text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:text-cyan-400"
              />
            </div>
            <div>
              <label className="mb-1 block text-slate-300">Or Paste CSV Content</label>
              <textarea
                rows={4}
                required
                value={uploadCsv}
                onChange={(e) => setUploadCsv(e.target.value)}
                placeholder="severityScore,heartRate,spo2,distanceKm,trafficDensity..."
                className="w-full rounded border border-slate-700 bg-[#0B0E17] p-2.5 font-mono text-[11px] text-slate-200"
              />
            </div>
            <button
              type="submit"
              disabled={uploading}
              className="w-full rounded bg-cyan-500 px-4 py-2 font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60"
            >
              {uploading ? 'Validating & Splitting...' : 'Validate & Register Dataset'}
            </button>
          </form>
        </div>

        {activeDs && (
          <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">Sample Partition Rows — {activeDs.name}</h3>
                <p className="text-xs text-slate-400">{activeDs.leakageNotes}</p>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    {activeDs.columns.slice(0, 9).map((col) => (
                      <th key={col} className="py-2 pr-3 font-mono font-medium">{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {activeDs.sampleRows.map((row, idx) => (
                    <tr key={idx}>
                      {activeDs.columns.slice(0, 9).map((col) => (
                        <td key={col} className="py-2 pr-3 font-mono text-slate-300 tabular-nums">
                          {String(row[col] ?? '-')}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    );
  }

  // Page 12: Model Training & Hyperparameter Evaluation
  if (mode === 'training') {
    const filteredTrials = trials.filter((t) => t.taskId === tuneTask);

    return (
      <div className="space-y-6">
        {statusMsg && <div className="rounded border border-emerald-800 bg-emerald-950/40 px-4 py-2.5 text-xs text-emerald-300">{statusMsg}</div>}
        {errorMsg && <div className="rounded border border-rose-900 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-300">{errorMsg}</div>}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-lg border border-slate-800 bg-[#111827] p-5 space-y-4 text-xs">
            <h2 className="text-base font-semibold text-slate-100">Automated Model Retraining Pipeline</h2>
            <p className="text-slate-400">
              Retrain all 14 models across Priority, Congestion, ETA, and Accident pipelines with strict 80/20 holdout evaluation and automatic champion promotion.
            </p>
            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">RF Estimators</label>
                <input
                  type="number"
                  min={10}
                  max={50}
                  value={rfTrees}
                  onChange={(e) => setRfTrees(Number(e.target.value))}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 font-mono text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">XGB Trees</label>
                <input
                  type="number"
                  min={10}
                  max={50}
                  value={xgbTrees}
                  onChange={(e) => setXgbTrees(Number(e.target.value))}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 font-mono text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">XGB Learning Rate</label>
                <input
                  type="number"
                  step="0.02"
                  min={0.04}
                  max={0.4}
                  value={xgbLr}
                  onChange={(e) => setXgbLr(Number(e.target.value))}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 font-mono text-slate-100"
                />
              </div>
            </div>
            <button
              type="button"
              onClick={triggerRetrain}
              disabled={busyTrain}
              className="inline-flex items-center gap-2 rounded bg-cyan-500 px-4 py-2.5 font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${busyTrain ? 'animate-spin' : ''}`} />
              {busyTrain ? 'Training Models...' : 'Execute Full Pipeline Retraining'}
            </button>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#111827] p-5 space-y-4 text-xs">
            <h2 className="text-base font-semibold text-slate-100">Hyperparameter Optimization Sweep</h2>
            <p className="text-slate-400">
              Execute multi-trial randomized / Bayesian-style hyperparameter search on validation splits without touching test holdout data.
            </p>
            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">ML Task</label>
                <select
                  value={tuneTask}
                  onChange={(e) => setTuneTask(e.target.value as MLTaskId)}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
                >
                  <option value="priority">Priority</option>
                  <option value="congestion">Congestion</option>
                  <option value="eta">ETA</option>
                  <option value="accident">Accident Risk</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Algorithm</label>
                <select
                  value={tuneAlg}
                  onChange={(e) => setTuneAlg(e.target.value as ModelAlgorithm)}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
                >
                  <option value="xgboost">XGBoost</option>
                  <option value="random_forest">Random Forest</option>
                  <option value="lightgbm">LightGBM</option>
                  <option value="catboost">CatBoost</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Trials</label>
                <input
                  type="number"
                  min={3}
                  max={15}
                  value={nTrials}
                  onChange={(e) => setNTrials(Number(e.target.value))}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 font-mono text-slate-100"
                />
              </div>
            </div>
            <button
              type="button"
              onClick={triggerHyperopt}
              disabled={busyTrain}
              className="rounded border border-cyan-500/60 bg-[#0B0E17] px-4 py-2.5 font-semibold text-cyan-400 hover:bg-cyan-500/10 disabled:opacity-60"
            >
              {busyTrain ? 'Running Trials...' : `Run ${nTrials} Tuning Trials`}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
            <h3 className="mb-3 text-sm font-semibold text-slate-100">Validation Score Across Tuning Trials ({tuneTask})</h3>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={[...filteredTrials].reverse()}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="trialNumber" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                  <YAxis domain={['auto', 'auto']} stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                  <Line type="monotone" dataKey="cvScore" name="Validation Score" stroke="#06B6D4" strokeWidth={2.5} dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
            <h3 className="mb-3 text-sm font-semibold text-slate-100">Experiment Trial Registry</h3>
            <div className="max-h-64 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-3 font-medium">Trial</th>
                    <th className="py-2 pr-3 font-medium">Algorithm</th>
                    <th className="py-2 pr-3 font-medium">Parameters</th>
                    <th className="py-2 text-right font-medium">Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filteredTrials.slice(0, 12).map((tr) => (
                    <tr key={tr.id}>
                      <td className="py-2 pr-3 font-mono text-slate-400">#{tr.trialNumber}</td>
                      <td className="py-2 pr-3 text-slate-200">{tr.algorithm}</td>
                      <td className="py-2 pr-3 font-mono text-[11px] text-slate-400">
                        n={tr.params.nEstimators}, d={tr.params.maxDepth}, lr={tr.params.learningRate}
                      </td>
                      <td className="py-2 text-right font-mono text-cyan-400 tabular-nums">{tr.cvScore}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Page 13: Prediction History & Ground Truth Logging
  if (mode === 'history') {
    const filtered = predictions.filter((p) => {
      if (taskFilter !== 'all' && p.taskId !== taskFilter) return false;
      if (
        searchTerm &&
        !p.summaryInput.toLowerCase().includes(searchTerm.toLowerCase()) &&
        !p.predictedOutput.toLowerCase().includes(searchTerm.toLowerCase()) &&
        !p.id.toLowerCase().includes(searchTerm.toLowerCase())
      ) {
        return false;
      }
      return true;
    });

    return (
      <div className="space-y-4">
        {errorMsg && <div className="rounded border border-rose-900 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-300">{errorMsg}</div>}

        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="flex flex-wrap items-center gap-1 rounded-lg border border-slate-800 bg-[#0B0E17] p-1">
            {(['all', 'priority', 'congestion', 'eta', 'accident'] as const).map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => setTaskFilter(t)}
                className={`rounded px-3 py-1.5 text-xs font-medium capitalize transition-colors ${
                  taskFilter === t ? 'bg-cyan-500 text-slate-950' : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {t}
              </button>
            ))}
          </div>

          <input
            type="text"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="Filter by ID, input summary, or prediction..."
            className="w-full max-w-xs rounded border border-slate-700 bg-[#0B0E17] px-3 py-1.5 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
          />
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          {filtered.length === 0 ? (
            <div className="py-12 text-center text-xs text-slate-400">
              No logged predictions match your current filter. Run an inference in any Prediction Console to record live entries.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2.5 pr-3 font-medium">Run ID</th>
                    <th className="py-2.5 pr-3 font-medium">Pipeline</th>
                    <th className="py-2.5 pr-3 font-medium">Input Summary</th>
                    <th className="py-2.5 pr-3 font-medium">Prediction</th>
                    <th className="py-2.5 pr-3 text-right font-medium">Confidence</th>
                    <th className="py-2.5 pr-3 font-medium">Top SHAP Driver</th>
                    <th className="py-2.5 pr-3 font-medium">Observed Actual</th>
                    <th className="py-2.5 text-right font-medium">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filtered.map((p) => (
                    <tr key={p.id} className="hover:bg-slate-800/35">
                      <td className="py-2.5 pr-3 font-mono text-slate-300">{p.id}</td>
                      <td className="py-2.5 pr-3 capitalize text-slate-300">{p.taskId}</td>
                      <td className="py-2.5 pr-3 text-slate-400">{p.summaryInput}</td>
                      <td className="py-2.5 pr-3 font-medium text-cyan-400">
                        {p.predictedOutput}
                        {p.isAnomaly && <span className="ml-2 text-amber-400">▲ Anomaly</span>}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono text-slate-300 tabular-nums">
                        {(p.confidence * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">{p.topShapFeature}</td>
                      <td className="py-2.5 pr-3">
                        {editingActualId === p.id ? (
                          <div className="flex items-center gap-1.5">
                            <input
                              type="text"
                              value={actualText}
                              onChange={(e) => setActualText(e.target.value)}
                              placeholder="Actual outcome"
                              className="w-24 rounded border border-slate-700 bg-[#0B0E17] px-2 py-1 text-xs text-slate-100"
                            />
                            <button
                              type="button"
                              onClick={() => saveActualOutcome(p.id)}
                              className="rounded bg-cyan-500 px-2 py-1 text-[11px] font-semibold text-slate-950"
                            >
                              Save
                            </button>
                          </div>
                        ) : p.actualOutcome ? (
                          <span className="font-mono text-emerald-400">{p.actualOutcome}</span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => {
                              setEditingActualId(p.id);
                              setActualText('');
                            }}
                            className="text-cyan-400 hover:underline"
                          >
                            Log Actual
                          </button>
                        )}
                      </td>
                      <td className="py-2.5 text-right font-mono text-[11px] text-slate-500 tabular-nums">
                        {new Date(p.createdAt).toLocaleTimeString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    );
  }

  // Page 14: User Management & RBAC Authentication
  if (mode === 'users') {
    return (
      <div className="space-y-6">
        {statusMsg && <div className="rounded border border-emerald-800 bg-emerald-950/40 px-4 py-2.5 text-xs text-emerald-300">{statusMsg}</div>}
        {errorMsg && <div className="rounded border border-rose-900 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-300">{errorMsg}</div>}

        {!authStatus.authenticated ? (
          <div className="rounded-lg border border-slate-800 bg-[#111827] p-8 text-center">
            <h2 className="text-base font-semibold text-slate-100">
              {authStatus.needsSetup ? 'First-Run Administrator Claim Required' : 'Administrator Sign-In Required'}
            </h2>
            <p className="mx-auto mt-1.5 max-w-md text-xs text-slate-400">
              {authStatus.needsSetup
                ? 'Create the initial administrator account to manage dispatchers, ML engineers, and traffic operators.'
                : 'Sign in with an Admin account to view and manage team role assignments.'}
            </p>
            <button
              type="button"
              onClick={onRequireAuth}
              className="mt-4 rounded bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
            >
              {authStatus.needsSetup ? 'Claim Primary Admin Account' : 'Sign In'}
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="lg:col-span-7 rounded-lg border border-slate-800 bg-[#111827] p-5">
              <h2 className="mb-1 text-base font-semibold text-slate-100">Active Session & Role Permissions</h2>
              <p className="mb-4 text-xs text-slate-400">
                Signed in as <span className="text-slate-200">{authStatus.user?.name}</span> ({authStatus.user?.email}) · Role:{' '}
                <span className="font-mono text-cyan-400">{authStatus.user?.role}</span>
              </p>

              {authStatus.user?.role === 'admin' ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-slate-400">
                      <tr>
                        <th className="py-2 pr-3 font-medium">Name</th>
                        <th className="py-2 pr-3 font-medium">Email</th>
                        <th className="py-2 pr-3 font-medium">Role</th>
                        <th className="py-2 text-right font-medium">Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {usersList.map((u) => (
                        <tr key={u.id}>
                          <td className="py-2.5 pr-3 font-medium text-slate-200">{u.name}</td>
                          <td className="py-2.5 pr-3 font-mono text-slate-400">{u.email}</td>
                          <td className="py-2.5 pr-3">
                            <select
                              value={u.role}
                              onChange={(e) => handleRoleChange(u.id, e.target.value as UserRole)}
                              className="rounded border border-slate-700 bg-[#0B0E17] px-2 py-1 text-xs text-slate-200"
                            >
                              <option value="admin">admin</option>
                              <option value="dispatcher">dispatcher</option>
                              <option value="ml_engineer">ml_engineer</option>
                              <option value="operator">operator</option>
                            </select>
                          </td>
                          <td className="py-2.5 text-right">
                            <button
                              type="button"
                              onClick={() => handleDeleteUser(u.id)}
                              className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-rose-400"
                              aria-label={`Remove ${u.email}`}
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="rounded border border-slate-800 bg-[#0B0E17] p-4 text-xs text-slate-300">
                  Your current role permits operational dispatch inference and simulation telemetry. Contact an administrator to manage team user accounts.
                </div>
              )}
            </div>

            {authStatus.user?.role === 'admin' && (
              <form onSubmit={handleCreateUser} className="lg:col-span-5 rounded-lg border border-slate-800 bg-[#111827] p-5 space-y-3.5 text-xs">
                <div className="flex items-center gap-2">
                  <UserPlus className="h-4 w-4 text-cyan-400" />
                  <h3 className="text-sm font-semibold text-slate-100">Provision Team Account</h3>
                </div>
                <div>
                  <label className="mb-1 block text-slate-300">Full Name</label>
                  <input
                    type="text"
                    required
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                    className="w-full rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-300">Email</label>
                  <input
                    type="email"
                    required
                    value={newEmail}
                    onChange={(e) => setNewEmail(e.target.value)}
                    className="w-full rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-300">Initial Password (min 8 chars)</label>
                  <input
                    type="password"
                    required
                    minLength={8}
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                    className="w-full rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-300">Assigned Role</label>
                  <select
                    value={newRole}
                    onChange={(e) => setNewRole(e.target.value as UserRole)}
                    className="w-full rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-slate-100"
                  >
                    <option value="dispatcher">Dispatcher</option>
                    <option value="ml_engineer">ML Engineer</option>
                    <option value="operator">Traffic Operator</option>
                    <option value="admin">Admin</option>
                  </select>
                </div>
                <button
                  type="submit"
                  className="w-full rounded bg-cyan-500 px-4 py-2 font-semibold text-slate-950 hover:bg-cyan-400"
                >
                  Create Account
                </button>
              </form>
            )}
          </div>
        )}
      </div>
    );
  }

  // Page 15: Reports & Export Module
  function exportModelsCsv() {
    const header = 'taskId,algorithm,displayName,isChampion,accuracy,f1Score,rocAuc,rmse,mae,r2,cvMean,trainSamples,testSamples\n';
    const rows = models
      .map(
        (m) =>
          `${m.taskId},${m.algorithm},"${m.displayName}",${m.isChampion},${m.accuracy ?? ''},${m.f1Score ?? ''},${m.rocAuc ?? ''},${m.rmse ?? ''},${m.mae ?? ''},${m.r2 ?? ''},${m.cvMean},${m.trainSamples},${m.testSamples}`,
      )
      .join('\n');
    downloadTextFile(`aegisroute_models_benchmark_${Date.now()}.csv`, header + rows, 'text/csv');
  }

  function exportPredictionsCsv() {
    const header = 'id,taskId,algorithm,summaryInput,predictedOutput,confidence,topShapFeature,actualOutcome,createdAt\n';
    const rows = predictions
      .map(
        (p) =>
          `${p.id},${p.taskId},${p.algorithm},"${p.summaryInput}","${p.predictedOutput}",${p.confidence},"${p.topShapFeature}","${p.actualOutcome ?? ''}",${p.createdAt}`,
      )
      .join('\n');
    downloadTextFile(`aegisroute_prediction_history_${Date.now()}.csv`, header + rows, 'text/csv');
  }

  function exportFullAuditJson() {
    const bundle = {
      generatedAt: new Date().toISOString(),
      analyticsSummary: analytics,
      trainedModels: models,
      recentPredictions: predictions,
    };
    downloadTextFile(`aegisroute_system_audit_${Date.now()}.json`, JSON.stringify(bundle, null, 2), 'application/json');
  }

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-slate-800 bg-[#111827] p-6">
        <h2 className="text-base font-semibold text-slate-100">Reports & Audit Export Module</h2>
        <p className="mt-1 text-xs text-slate-400">
          Generate downloadable benchmark matrices, prediction history logs, and full operational telemetry bundles.
        </p>

        <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="rounded border border-slate-800 bg-[#0B0E17] p-4">
            <h3 className="text-sm font-semibold text-slate-100">ML Model Benchmark CSV</h3>
            <p className="mt-1 text-xs text-slate-400">
              All {models.length} trained algorithms with accuracy, F1, ROC-AUC, RMSE, and 4-fold CV scores.
            </p>
            <button
              type="button"
              onClick={exportModelsCsv}
              className="mt-4 inline-flex items-center gap-1.5 rounded bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
            >
              <Download className="h-3.5 w-3.5" /> Export Models CSV
            </button>
          </div>

          <div className="rounded border border-slate-800 bg-[#0B0E17] p-4">
            <h3 className="text-sm font-semibold text-slate-100">Prediction Audit Log CSV</h3>
            <p className="mt-1 text-xs text-slate-400">
              Export {predictions.length} inference runs including SHAP drivers, confidence, and recorded actuals.
            </p>
            <button
              type="button"
              onClick={exportPredictionsCsv}
              className="mt-4 inline-flex items-center gap-1.5 rounded bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
            >
              <Download className="h-3.5 w-3.5" /> Export Predictions CSV
            </button>
          </div>

          <div className="rounded border border-slate-800 bg-[#0B0E17] p-4">
            <h3 className="text-sm font-semibold text-slate-100">Complete JSON & Print Audit</h3>
            <p className="mt-1 text-xs text-slate-400">
              Download full JSON snapshot including drift PSI, cluster profiles, and segment risk rankings.
            </p>
            <div className="mt-4 flex flex-wrap gap-2">
              <button
                type="button"
                onClick={exportFullAuditJson}
                className="inline-flex items-center gap-1.5 rounded border border-cyan-500/60 px-3 py-2 text-xs font-medium text-cyan-400 hover:bg-cyan-500/10"
              >
                <Download className="h-3.5 w-3.5" /> JSON Bundle
              </button>
              <button
                type="button"
                onClick={() => window.print()}
                className="inline-flex items-center gap-1.5 rounded border border-slate-700 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                <Printer className="h-3.5 w-3.5" /> Print View
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
