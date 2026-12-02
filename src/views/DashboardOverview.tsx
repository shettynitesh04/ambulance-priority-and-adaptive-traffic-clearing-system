import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowRight } from 'lucide-react';
import { LeafletMap } from '../components/LeafletMap.tsx';
import type { AnalyticsOverview, ModelMetrics, RoadNode, RoadSegment } from '../types/ems.ts';

interface DashboardOverviewProps {
  analytics: AnalyticsOverview;
  models: ModelMetrics[];
  nodes: RoadNode[];
  segments: RoadSegment[];
  onNavigate: (page: string) => void;
}

const PRIORITY_COLORS: Record<string, string> = {
  Critical: '#DC2626',
  High: '#D97706',
  Medium: '#06B6D4',
  Low: '#16A34A',
};

export function DashboardOverview({
  analytics,
  models,
  nodes,
  segments,
  onNavigate,
}: DashboardOverviewProps) {
  const champions = models.filter((m) => m.isChampion);
  const enrichedSegments = analytics.segmentRiskRanking.length > 0 ? analytics.segmentRiskRanking : segments;

  return (
    <div className="space-y-6">
      {/* KPI Telemetry Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs font-medium text-slate-400">Champion ML Pipelines</div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-slate-100 tabular-nums">
              {analytics.championModelsCount}
            </span>
            <span className="font-mono text-xs text-slate-400">active tasks</span>
          </div>
          <div className="mt-2 text-xs text-slate-400">
            Best F1 / RMSE auto-promoted across {models.length} trained models
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs font-medium text-slate-400">Holdout ETA Error (MAE)</div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-cyan-400 tabular-nums">
              {analytics.avgEtaErrorMinutes}
            </span>
            <span className="font-mono text-xs text-slate-400">min</span>
          </div>
          <div className="mt-2 text-xs text-slate-400">
            Measured on strict 20% non-leaked dispatch holdout set
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs font-medium text-slate-400">RL Corridor Time Saved</div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-emerald-400 tabular-nums">
              {analytics.avgAdaptiveTimeSavedPct}%
            </span>
            <span className="font-mono text-xs text-slate-400">vs fixed cycle</span>
          </div>
          <div className="mt-2 text-xs text-slate-400">
            Simulated real-time Q-learning signal preemption average
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs font-medium text-slate-400">Data Drift & Predictions</div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-slate-100 tabular-nums">
              {analytics.totalPredictions}
            </span>
            <span className="font-mono text-xs text-slate-400">logged runs</span>
          </div>
          <div className="mt-2 text-xs text-slate-400">
            {analytics.activeDriftAlerts > 0 ? (
              <span className="text-amber-400">▲ {analytics.activeDriftAlerts} drift alert requires review</span>
            ) : (
              <span className="text-emerald-400">● All 4 feature pipelines nominal (PSI &lt; 0.15)</span>
            )}
          </div>
        </div>
      </div>

      {/* Map + Champion Summary Split */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        <div className="xl:col-span-2 rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Urban Emergency Corridor Congestion & Risk Map
              </h2>
              <p className="text-xs text-slate-400">
                Simulated real-time corridor state · Click any segment or hospital node for ML telemetry
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => onNavigate('routes')}
                className="inline-flex items-center gap-1.5 rounded border border-slate-700 bg-[#0B0E17] px-3 py-1.5 text-xs font-medium text-cyan-400 hover:border-cyan-500/60 hover:text-cyan-300 whitespace-nowrap shrink-0"
              >
                Optimize Route <ArrowRight className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('simulation')}
                className="inline-flex items-center gap-1.5 rounded bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 whitespace-nowrap shrink-0"
              >
                Launch RL Simulator
              </button>
            </div>
          </div>
          <LeafletMap nodes={nodes} segments={enrichedSegments} mode="network" heightClass="h-[380px]" />
        </div>

        <div className="flex flex-col justify-between rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div>
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">Active Champion Models</h2>
              <button
                type="button"
                onClick={() => onNavigate('performance')}
                className="text-xs font-medium text-cyan-400 hover:text-cyan-300 whitespace-nowrap shrink-0"
              >
                Full Benchmark
              </button>
            </div>
            <div className="divide-y divide-slate-800">
              {champions.map((m) => (
                <div key={`${m.taskId}-${m.algorithm}`} className="py-3 first:pt-0 last:pb-0">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-200">{m.displayName}</span>
                    <span className="font-mono text-xs text-cyan-400 tabular-nums">
                      {m.taskType === 'classification'
                        ? `F1 ${((m.f1Score ?? 0) * 100).toFixed(1)}%`
                        : `RMSE ${m.rmse}m`}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center gap-2 text-[11px] text-slate-400">
                    <span className="capitalize">{m.taskId} task</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono tabular-nums">
                      CV {m.taskType === 'classification' ? `${(m.cvMean * 100).toFixed(1)}%` : `${m.cvMean}m`}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono tabular-nums">{m.testSamples} test rows</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-4 border-t border-slate-800 pt-4">
            <h3 className="mb-2 text-xs font-semibold text-slate-300">Quick Launch Consoles</h3>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => onNavigate('priority')}
                className="rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-left text-xs text-slate-200 hover:border-cyan-500/60"
              >
                Priority Triage
              </button>
              <button
                type="button"
                onClick={() => onNavigate('congestion')}
                className="rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-left text-xs text-slate-200 hover:border-cyan-500/60"
              >
                Congestion 5–60m
              </button>
              <button
                type="button"
                onClick={() => onNavigate('eta')}
                className="rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-left text-xs text-slate-200 hover:border-cyan-500/60"
              >
                ETA Estimator
              </button>
              <button
                type="button"
                onClick={() => onNavigate('accident')}
                className="rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-left text-xs text-slate-200 hover:border-cyan-500/60"
              >
                Accident Risk
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Charts Row: Priority Distribution & Actual vs Predicted ETA */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-slate-100">Ambulance Priority Distribution</h3>
            <p className="text-xs text-slate-400">Historical emergency dispatch triage counts across 720 incidents</p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.priorityDistribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="level" stroke="#64748B" tick={{ fill: '#CBD5E1', fontSize: 12 }} />
                <YAxis stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12, color: '#F1F5F9' }}
                />
                <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                  {analytics.priorityDistribution.map((entry) => (
                    <Cell key={entry.level} fill={PRIORITY_COLORS[entry.level] || '#06B6D4'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-slate-100">Predicted vs. Actual Ambulance ETA</h3>
            <p className="text-xs text-slate-400">Holdout test validation comparing champion regressor against observed arrival</p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={analytics.predictedVsActualEta}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="id" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 10, fontFamily: 'JetBrains Mono' }} />
                <YAxis unit="m" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12, color: '#F1F5F9' }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="actual" name="Actual ETA (min)" stroke="#94A3B8" strokeWidth={2} dot={{ r: 2 }} />
                <Line type="monotone" dataKey="predicted" name="ML Predicted (min)" stroke="#06B6D4" strokeWidth={2} dot={{ r: 2 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Road Segment Risk Ranking Table */}
      <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
        <div className="mb-3 flex items-center justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">Road Segment Risk & Congestion Ranking</h3>
            <p className="text-xs text-slate-400">Scored live by trained Congestion and Accident Risk champion classifiers</p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('analytics')}
            className="text-xs font-medium text-cyan-400 hover:text-cyan-300 whitespace-nowrap shrink-0"
          >
            View Analytics
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2.5 pr-4 font-medium">Segment</th>
                <th className="py-2.5 pr-4 font-medium">Congestion Tier</th>
                <th className="py-2.5 pr-4 text-right font-medium">Congestion Idx</th>
                <th className="py-2.5 pr-4 text-right font-medium">Pred Speed</th>
                <th className="py-2.5 pr-4 text-right font-medium">Accident Risk</th>
                <th className="py-2.5 text-right font-medium">Signals</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {enrichedSegments.slice(0, 8).map((seg) => {
                const risk = seg.accidentRiskScore ?? 15;
                const tierColor =
                  seg.predictedCongestion === 'Severe'
                    ? 'text-rose-400'
                    : seg.predictedCongestion === 'High'
                      ? 'text-amber-400'
                      : seg.predictedCongestion === 'Moderate'
                        ? 'text-cyan-400'
                        : 'text-emerald-400';
                return (
                  <tr key={seg.id} className="hover:bg-slate-800/35">
                    <td className="py-2.5 pr-4 font-medium text-slate-200">{seg.name}</td>
                    <td className={`py-2.5 pr-4 font-medium ${tierColor}`}>{seg.predictedCongestion || 'Moderate'}</td>
                    <td className="py-2.5 pr-4 text-right font-mono text-slate-300 tabular-nums">
                      {((seg.congestionIndex ?? seg.baseTrafficDensity) * 100).toFixed(0)}%
                    </td>
                    <td className="py-2.5 pr-4 text-right font-mono text-slate-300 tabular-nums">
                      {seg.predictedSpeedKmh ?? 34} km/h
                    </td>
                    <td className="py-2.5 pr-4 text-right font-mono text-slate-200 tabular-nums">
                      <span className={risk >= 50 ? 'text-rose-400' : risk >= 30 ? 'text-amber-400' : 'text-emerald-400'}>
                        {risk.toFixed(1)}%
                      </span>
                    </td>
                    <td className="py-2.5 text-right font-mono text-slate-400 tabular-nums">{seg.signalCount}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
