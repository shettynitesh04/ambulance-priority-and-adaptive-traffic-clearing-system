import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { AnalyticsOverview, DatasetSummary, MLTaskId, ModelMetrics } from '../types/ems.ts';

interface MlAnalyticsProps {
  mode: 'performance' | 'explainability' | 'analytics';
  models: ModelMetrics[];
  analytics: AnalyticsOverview;
  datasets: DatasetSummary[];
}

export function MlAnalyticsAndExplainability({
  mode,
  models,
  analytics,
  datasets,
}: MlAnalyticsProps) {
  const [selectedTask, setSelectedTask] = useState<MLTaskId>('priority');
  const taskModels = models.filter((m) => m.taskId === selectedTask);
  const [selectedModelIdx, setSelectedModelIdx] = useState(0);
  const activeModel = taskModels[selectedModelIdx] || taskModels[0];

  if (mode === 'performance') {
    const isClassification = activeModel?.taskType === 'classification';

    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">ML Model Performance Benchmark</h2>
            <p className="text-xs text-slate-400">
              Genuine holdout test evaluations (20% partition) and 4-fold cross-validation metrics
            </p>
          </div>
          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-[#0B0E17] p-1">
            {(['priority', 'congestion', 'eta', 'accident'] as MLTaskId[]).map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => {
                  setSelectedTask(t);
                  setSelectedModelIdx(0);
                }}
                className={`rounded px-3 py-1.5 text-xs font-medium capitalize transition-colors whitespace-nowrap shrink-0 ${
                  selectedTask === t ? 'bg-cyan-500 text-slate-950' : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {t}
              </button>
            ))}
          </div>
        </div>

        {/* Comparison Table */}
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2.5 pr-4 font-medium">Model</th>
                  <th className="py-2.5 pr-4 font-medium">Selection</th>
                  {isClassification ? (
                    <>
                      <th className="py-2.5 pr-4 text-right font-medium">Accuracy</th>
                      <th className="py-2.5 pr-4 text-right font-medium">Precision</th>
                      <th className="py-2.5 pr-4 text-right font-medium">Recall</th>
                      <th className="py-2.5 pr-4 text-right font-medium">F1-Score</th>
                      <th className="py-2.5 pr-4 text-right font-medium">ROC-AUC</th>
                    </>
                  ) : (
                    <>
                      <th className="py-2.5 pr-4 text-right font-medium">RMSE</th>
                      <th className="py-2.5 pr-4 text-right font-medium">MAE</th>
                      <th className="py-2.5 pr-4 text-right font-medium">R²</th>
                    </>
                  )}
                  <th className="py-2.5 text-right font-medium">4-Fold CV</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {taskModels.map((m, idx) => (
                  <tr
                    key={m.algorithm}
                    onClick={() => setSelectedModelIdx(idx)}
                    className={`cursor-pointer transition-colors ${
                      idx === selectedModelIdx ? 'bg-cyan-500/10' : 'hover:bg-slate-800/35'
                    }`}
                  >
                    <td className="py-2.5 pr-4 font-medium text-slate-100">{m.displayName}</td>
                    <td className="py-2.5 pr-4 text-xs">
                      {m.isChampion ? (
                        <span className="font-semibold text-cyan-400">Champion</span>
                      ) : (
                        <span className="text-slate-500">Candidate</span>
                      )}
                    </td>
                    {isClassification ? (
                      <>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-200">
                          {((m.accuracy ?? 0) * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-300">
                          {((m.precision ?? 0) * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-300">
                          {((m.recall ?? 0) * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-cyan-400">
                          {((m.f1Score ?? 0) * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-emerald-400">
                          {(m.rocAuc ?? 0).toFixed(3)}
                        </td>
                      </>
                    ) : (
                      <>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-cyan-400">{m.rmse}m</td>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-200">{m.mae}m</td>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-emerald-400">{m.r2}</td>
                      </>
                    )}
                    <td className="py-2.5 text-right font-mono tabular-nums text-slate-300">
                      {isClassification
                        ? `${(m.cvMean * 100).toFixed(1)}% ± ${(m.cvStd * 100).toFixed(1)}%`
                        : `${m.cvMean} ± ${m.cvStd}m`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Confusion Matrix + ROC / Precision-Recall Curves */}
        {isClassification && activeModel?.confusionMatrix && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
              <h3 className="mb-1 text-sm font-semibold text-slate-100">
                Confusion Matrix ({activeModel.displayName})
              </h3>
              <p className="mb-4 text-xs text-slate-400">Rows: Actual · Columns: Predicted</p>
              <div className="overflow-x-auto">
                <table className="w-full text-center text-xs">
                  <thead>
                    <tr>
                      <th className="p-1.5 text-left text-slate-500">Act \ Pred</th>
                      {activeModel.confusionMatrix.labels.map((lbl) => (
                        <th key={lbl} className="p-1.5 font-medium text-slate-300">{lbl}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {activeModel.confusionMatrix.matrix.map((row, rIdx) => {
                      const rowMax = Math.max(...row, 1);
                      return (
                        <tr key={rIdx}>
                          <td className="p-1.5 text-left font-medium text-slate-300">
                            {activeModel.confusionMatrix!.labels[rIdx]}
                          </td>
                          {row.map((val, cIdx) => {
                            const alpha = Math.max(0.12, val / rowMax);
                            const bg = rIdx === cIdx ? `rgba(6, 182, 212, ${alpha * 0.45})` : `rgba(244, 63, 94, ${alpha * 0.28})`;
                            return (
                              <td
                                key={cIdx}
                                style={{ backgroundColor: bg }}
                                className="border border-slate-800 p-2 font-mono text-slate-100 tabular-nums"
                              >
                                {val}
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
              <h3 className="mb-1 text-sm font-semibold text-slate-100">
                ROC Curve (AUC {activeModel.rocAuc})
              </h3>
              <p className="mb-3 text-xs text-slate-400">True Positive Rate vs. False Positive Rate</p>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeModel.rocCurve || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="x" name="FPR" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 10 }} />
                    <YAxis domain={[0, 1]} stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 10 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                    <Line type="monotone" dataKey="y" name="TPR" stroke="#06B6D4" strokeWidth={2.5} dot={{ r: 2 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
              <h3 className="mb-1 text-sm font-semibold text-slate-100">
                Precision-Recall Curve (AUC {activeModel.prAuc})
              </h3>
              <p className="mb-3 text-xs text-slate-400">Precision vs. Recall across probability thresholds</p>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeModel.prCurve || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="x" name="Recall" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 10 }} />
                    <YAxis domain={[0, 1]} stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 10 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                    <Line type="monotone" dataKey="y" name="Precision" stroke="#16A34A" strokeWidth={2.5} dot={{ r: 2 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }

  if (mode === 'explainability') {
    const primaryDataset = datasets.find((d) => d.taskId === selectedTask) || datasets[0];
    const corrPairs = primaryDataset?.correlations || [];

    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">Global Feature Importance & Correlation Matrix</h2>
            <p className="text-xs text-slate-400">
              Model-level split gain / weight attribution paired with empirical Pearson correlation coefficients
            </p>
          </div>
          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-[#0B0E17] p-1">
            {(['priority', 'congestion', 'eta', 'accident'] as MLTaskId[]).map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => setSelectedTask(t)}
                className={`rounded px-3 py-1.5 text-xs font-medium capitalize transition-colors ${
                  selectedTask === t ? 'bg-cyan-500 text-slate-950' : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {t}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
            <h3 className="mb-1 text-sm font-semibold text-slate-100">
              Global Feature Importance ({activeModel?.displayName})
            </h3>
            <p className="mb-3 text-xs text-slate-400">Normalized impurity / gain contribution across training trees</p>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={activeModel?.featureImportances || []} layout="vertical" margin={{ left: 20, right: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis type="number" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} />
                  <YAxis type="category" dataKey="label" width={165} stroke="#64748B" tick={{ fill: '#CBD5E1', fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                  <Bar dataKey="importance" name="Relative Gain" fill="#06B6D4" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
            <h3 className="mb-1 text-sm font-semibold text-slate-100">
              Top Feature Correlations ({primaryDataset?.name})
            </h3>
            <p className="mb-3 text-xs text-slate-400">Strongest pairwise linear relationships (Pearson r)</p>
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-3 font-medium">Feature A</th>
                    <th className="py-2 pr-3 font-medium">Feature B</th>
                    <th className="py-2 text-right font-medium">Pearson r</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {corrPairs
                    .filter((p) => p.featureA !== p.featureB)
                    .sort((a, b) => Math.abs(b.r) - Math.abs(a.r))
                    .slice(0, 12)
                    .map((p, i) => (
                      <tr key={i}>
                        <td className="py-2 pr-3 font-mono text-slate-200">{p.featureA}</td>
                        <td className="py-2 pr-3 font-mono text-slate-300">{p.featureB}</td>
                        <td
                          className={`py-2 text-right font-mono tabular-nums ${
                            p.r >= 0.4 ? 'text-rose-400' : p.r <= -0.4 ? 'text-cyan-400' : 'text-slate-400'
                          }`}
                        >
                          {p.r >= 0 ? `+${p.r}` : p.r}
                        </td>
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

  // Page 10: Historical Prediction Analytics (Peak-Hour, Weather, Clusters, Drift, Confidence)
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-100">Peak-Hour Traffic Density & Speed Profile</h3>
          <p className="mb-3 text-xs text-slate-400">24-hour empirical urban corridor load curve</p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={analytics.hourlyTrafficProfile}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="hour" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 10, fontFamily: 'JetBrains Mono' }} />
                <YAxis yAxisId="left" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 10 }} />
                <YAxis yAxisId="right" orientation="right" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line yAxisId="left" type="monotone" dataKey="density" name="Vehicle Density (0-1)" stroke="#F59E0B" strokeWidth={2} dot={false} />
                <Line yAxisId="right" type="monotone" dataKey="avgSpeed" name="Avg Speed (km/h)" stroke="#06B6D4" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-100">Weather Impact on ETA & Accident Probability</h3>
          <p className="mb-3 text-xs text-slate-400">Cross-dataset stratification by meteorological severity</p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.weatherImpact}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="weather" stroke="#64748B" tick={{ fill: '#CBD5E1', fontSize: 11 }} />
                <YAxis stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="avgEtaMinutes" name="Avg ETA (min)" fill="#06B6D4" radius={[4, 4, 0, 0]} />
                <Bar dataKey="accidentProbPct" name="Accident Risk (%)" fill="#DC2626" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Confidence Distribution & Adaptive Clearing Effectiveness */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-100">Model Confidence Distribution</h3>
          <p className="mb-3 text-xs text-slate-400">Holdout + live inference posterior confidence histogram</p>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.confidenceHistogram}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="bucket" stroke="#64748B" tick={{ fill: '#CBD5E1', fontSize: 11, fontFamily: 'JetBrains Mono' }} />
                <YAxis stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                <Bar dataKey="count" name="Predictions" fill="#16A34A" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-100">Traffic-Clearing Strategy Effectiveness</h3>
          <p className="mb-3 text-xs text-slate-400">Simulated travel time comparison across operational regimes</p>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.clearingEffectiveness}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="scenario" stroke="#64748B" tick={{ fill: '#CBD5E1', fontSize: 10 }} />
                <YAxis unit="m" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="fixedMinutes" name="Fixed Signal (min)" fill="#D97706" radius={[4, 4, 0, 0]} />
                <Bar dataKey="adaptiveMinutes" name="RL Adaptive (min)" fill="#06B6D4" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* K-Means & DBSCAN Traffic Clusters + PSI Model Drift Monitor */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">K-Means & DBSCAN Traffic Pattern Clusters</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">Cluster Regime</th>
                  <th className="py-2 pr-3 font-medium">Method</th>
                  <th className="py-2 pr-3 text-right font-medium">Samples</th>
                  <th className="py-2 pr-3 text-right font-medium">Avg Speed</th>
                  <th className="py-2 text-right font-medium">Congestion</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {analytics.clusters.map((c) => (
                  <tr key={c.clusterId}>
                    <td className="py-2 pr-3 font-medium text-slate-200">{c.label}</td>
                    <td className="py-2 pr-3 font-mono text-cyan-400">{c.algorithm}</td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-300 tabular-nums">{c.size}</td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-300 tabular-nums">{c.avgSpeedKmh} km/h</td>
                    <td className="py-2 text-right font-mono text-amber-400 tabular-nums">
                      {(c.avgCongestionScore * 100).toFixed(0)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">Model Input Drift Monitor (PSI & KS)</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">Pipeline</th>
                  <th className="py-2 pr-3 text-right font-medium">Overall PSI</th>
                  <th className="py-2 pr-3 text-right font-medium">Samples</th>
                  <th className="py-2 font-medium">Drift Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {analytics.driftReports.map((d) => (
                  <tr key={d.taskId}>
                    <td className="py-2 pr-3 font-medium capitalize text-slate-200">{d.taskId} pipeline</td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-300 tabular-nums">{d.overallPsi.toFixed(4)}</td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-400 tabular-nums">{d.sampleCount}</td>
                    <td className={`py-2 font-medium ${d.status === 'Nominal' ? 'text-emerald-400' : d.status === 'Moderate Drift' ? 'text-amber-400' : 'text-rose-400'}`}>
                      {d.status}
                    </td>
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
