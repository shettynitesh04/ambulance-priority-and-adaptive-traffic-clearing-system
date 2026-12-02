import { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Pause, Play, RotateCcw } from 'lucide-react';
import { LeafletMap } from '../components/LeafletMap.tsx';
import { apiFetch } from '../lib/api.ts';
import type {
  PriorityLevel,
  RoadNode,
  RoadSegment,
  RouteComparisonResult,
  SimState,
} from '../types/ems.ts';

interface RouteAndSimulationProps {
  mode: 'routes' | 'simulation';
  nodes: RoadNode[];
  segments: RoadSegment[];
  simState: SimState;
  wsConnected: boolean;
  isAuthenticated: boolean;
  onRequireAuth: () => void;
  onSimStateUpdate: (state: SimState) => void;
}

export function RouteAndSimulation({
  mode,
  nodes,
  segments,
  simState,
  wsConnected,
  isAuthenticated,
  onRequireAuth,
  onSimStateUpdate,
}: RouteAndSimulationProps) {
  const hospitals = nodes.filter((n) => n.isHospital);
  const [originId, setOriginId] = useState('N11');
  const [destinationId, setDestinationId] = useState(hospitals[3]?.id || 'N13');
  const [priority, setPriority] = useState<PriorityLevel>('Critical');
  const [weatherSeverity, setWeatherSeverity] = useState(1);
  const [hourOfDay, setHourOfDay] = useState(17);
  const [incidentSegmentId, setIncidentSegmentId] = useState('');
  const [routeResult, setRouteResult] = useState<RouteComparisonResult | null>(null);
  const [loadingRoute, setLoadingRoute] = useState(false);

  const [simTrafficLoad, setSimTrafficLoad] = useState(0.72);
  const [simError, setSimError] = useState<string | null>(null);

  async function computeRoutes() {
    setLoadingRoute(true);
    try {
      const res = await apiFetch<RouteComparisonResult>('/api/routes/optimize', {
        method: 'POST',
        body: JSON.stringify({
          originId,
          destinationId,
          priority,
          weatherSeverity,
          hourOfDay,
          incidentSegmentId: incidentSegmentId || undefined,
        }),
      });
      setRouteResult(res);
    } finally {
      setLoadingRoute(false);
    }
  }

  useEffect(() => {
    if (mode === 'routes' && !routeResult) {
      void computeRoutes();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  async function controlSim(action: 'start' | 'pause' | 'reset' | 'configure') {
    if (!isAuthenticated) {
      onRequireAuth();
      return;
    }
    setSimError(null);
    try {
      const next = await apiFetch<SimState>('/api/sim/control', {
        method: 'POST',
        body: JSON.stringify({
          action,
          originId,
          destinationId,
          priority,
          weatherSeverity,
          trafficLoad: simTrafficLoad,
        }),
      });
      onSimStateUpdate(next);
    } catch (err) {
      setSimError(err instanceof Error ? err.message : 'Simulation control error');
    }
  }

  if (mode === 'routes') {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-4 rounded-lg border border-slate-800 bg-[#111827] p-5">
            <h2 className="text-base font-semibold text-slate-100">Emergency Route & What-If Optimizer</h2>
            <p className="mt-1 text-xs text-slate-400">
              Combines ML-predicted segment travel times, congestion, and accident risk inside Dijkstra optimization.
            </p>

            <div className="mt-4 space-y-3.5 text-xs">
              <div>
                <label className="mb-1 block text-slate-400">Dispatch Origin Junction</label>
                <select
                  value={originId}
                  onChange={(e) => setOriginId(e.target.value)}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
                >
                  {nodes.map((n) => (
                    <option key={n.id} value={n.id}>{n.name}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-slate-400">Receiving Hospital</label>
                <select
                  value={destinationId}
                  onChange={(e) => setDestinationId(e.target.value)}
                  className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
                >
                  {hospitals.map((h) => (
                    <option key={h.id} value={h.id}>{h.name}</option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-slate-400">Priority Tier</label>
                  <select
                    value={priority}
                    onChange={(e) => setPriority(e.target.value as PriorityLevel)}
                    className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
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
                    value={weatherSeverity}
                    onChange={(e) => setWeatherSeverity(Number(e.target.value))}
                    className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
                  >
                    <option value={0}>Clear</option>
                    <option value={1}>Light Rain</option>
                    <option value={2}>Heavy Rain / Fog</option>
                    <option value={3}>Severe Storm</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-slate-400">Hour of Day</label>
                  <input
                    type="number"
                    min={0}
                    max={23}
                    value={hourOfDay}
                    onChange={(e) => setHourOfDay(Number(e.target.value))}
                    className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 font-mono text-slate-100 tabular-nums"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">What-If Blockage</label>
                  <select
                    value={incidentSegmentId}
                    onChange={(e) => setIncidentSegmentId(e.target.value)}
                    className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
                  >
                    <option value="">None</option>
                    {segments.map((s) => (
                      <option key={s.id} value={s.id}>{s.name}</option>
                    ))}
                  </select>
                </div>
              </div>

              <button
                type="button"
                onClick={computeRoutes}
                disabled={loadingRoute}
                className="mt-2 w-full rounded bg-cyan-500 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60"
              >
                {loadingRoute ? 'Optimizing Paths...' : 'Compare Shortest vs. Fastest ML Route'}
              </button>
            </div>
          </div>

          <div className="lg:col-span-8 space-y-4">
            <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">Corridor Route Overlay</h3>
                  <p className="text-xs text-slate-400">
                    {routeResult?.recommendationNote || 'Compute routes to inspect shortest geometric vs fastest ML path'}
                  </p>
                </div>
              </div>
              <LeafletMap
                nodes={nodes}
                segments={segments}
                routeComparison={routeResult}
                mode="routes"
                heightClass="h-[390px]"
              />
            </div>

            {routeResult && (
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                  <div className="text-xs text-slate-400">Shortest Geometric Route</div>
                  <div className="mt-1.5 font-mono text-xl font-semibold text-amber-400 tabular-nums">
                    {routeResult.shortestRoute.estimatedMinutes} min
                  </div>
                  <div className="mt-1 font-mono text-xs text-slate-400 tabular-nums">
                    {routeResult.shortestRoute.totalDistanceKm} km · Risk {routeResult.shortestRoute.cumulativeRiskScore}%
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                  <div className="text-xs text-slate-400">Fastest ML-Predicted Route</div>
                  <div className="mt-1.5 font-mono text-xl font-semibold text-cyan-400 tabular-nums">
                    {routeResult.fastestMlRoute.estimatedMinutes} min
                  </div>
                  <div className="mt-1 font-mono text-xs text-slate-400 tabular-nums">
                    {routeResult.fastestMlRoute.totalDistanceKm} km · Risk {routeResult.fastestMlRoute.cumulativeRiskScore}%
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                  <div className="text-xs text-slate-400">ML Route Gain</div>
                  <div className="mt-1.5 font-mono text-xl font-semibold text-emerald-400 tabular-nums">
                    {routeResult.timeSavedMinutes >= 0 ? `-${routeResult.timeSavedMinutes}` : `+${Math.abs(routeResult.timeSavedMinutes)}`} min
                  </div>
                  <div className="mt-1 font-mono text-xs text-slate-400 tabular-nums">
                    Risk delta: {routeResult.riskReductionPct}% · {routeResult.fastestMlRoute.signalCount} signals
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {routeResult && (
          <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
            <h3 className="mb-3 text-sm font-semibold text-slate-100">
              Fastest ML Corridor Segment Breakdown
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-4 font-medium">Segment</th>
                    <th className="py-2 pr-4 text-right font-medium">Distance</th>
                    <th className="py-2 pr-4 font-medium">Congestion</th>
                    <th className="py-2 pr-4 text-right font-medium">ML Speed</th>
                    <th className="py-2 pr-4 text-right font-medium">Risk Score</th>
                    <th className="py-2 text-right font-medium">Est Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {routeResult.fastestMlRoute.segments.map((seg) => (
                    <tr key={seg.id}>
                      <td className="py-2 pr-4 font-medium text-slate-200">{seg.name}</td>
                      <td className="py-2 pr-4 text-right font-mono text-slate-300 tabular-nums">{seg.distanceKm} km</td>
                      <td className="py-2 pr-4 text-cyan-400">{seg.predictedCongestion}</td>
                      <td className="py-2 pr-4 text-right font-mono text-slate-300 tabular-nums">{seg.predictedSpeedKmh} km/h</td>
                      <td className="py-2 pr-4 text-right font-mono text-amber-400 tabular-nums">{seg.accidentRiskScore}%</td>
                      <td className="py-2 text-right font-mono text-slate-100 tabular-nums">{seg.predictedTravelMinutes} min</td>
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

  // Page 7: Adaptive RL Traffic Clearing Simulator
  return (
    <div className="space-y-6">
      {/* Control Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-slate-800 bg-[#111827] p-4">
        <div>
          <div className="flex items-center gap-2 text-xs text-cyan-400">
            <span>{simState.modeLabel}</span>
            <span aria-hidden="true">·</span>
            <span>{wsConnected ? 'WebSocket Sync Active' : 'WebSocket Reconnecting'}</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono text-slate-400">Session {simState.sessionId}</span>
          </div>
          <h2 className="mt-1 text-base font-semibold text-slate-100">
            RL Adaptive Signal Clearing: {simState.originName} → {simState.destinationName}
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">{simState.activeRlRecommendation}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => controlSim(simState.running ? 'pause' : 'start')}
            className="inline-flex items-center gap-1.5 rounded bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 whitespace-nowrap shrink-0"
          >
            {simState.running ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {simState.running ? 'Pause Simulation' : 'Start RL Simulation'}
          </button>
          <button
            type="button"
            onClick={() => controlSim('reset')}
            className="inline-flex items-center gap-1.5 rounded border border-slate-700 bg-[#0B0E17] px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 whitespace-nowrap shrink-0"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Reset
          </button>
        </div>
      </div>

      {simError && (
        <div className="rounded border border-rose-900 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-300">
          {simError}
        </div>
      )}

      {/* Scenario Configuration Bar */}
      <div className="grid grid-cols-1 gap-3 rounded-lg border border-slate-800 bg-[#111827] p-4 sm:grid-cols-5 items-end text-xs">
        <div>
          <label className="mb-1 block text-slate-400">Origin</label>
          <select
            value={originId}
            onChange={(e) => setOriginId(e.target.value)}
            className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
          >
            {nodes.map((n) => (
              <option key={n.id} value={n.id}>{n.name}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="mb-1 block text-slate-400">Destination Hospital</label>
          <select
            value={destinationId}
            onChange={(e) => setDestinationId(e.target.value)}
            className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
          >
            {hospitals.map((h) => (
              <option key={h.id} value={h.id}>{h.name}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="mb-1 block text-slate-400">Priority Level</label>
          <select
            value={priority}
            onChange={(e) => setPriority(e.target.value as PriorityLevel)}
            className="w-full rounded border border-slate-700 bg-[#0B0E17] px-2.5 py-2 text-slate-100"
          >
            <option value="Critical">Critical</option>
            <option value="High">High</option>
            <option value="Medium">Medium</option>
          </select>
        </div>
        <div>
          <label className="mb-1 block text-slate-400">Traffic Density ({Math.round(simTrafficLoad * 100)}%)</label>
          <input
            type="range"
            min={0.2}
            max={0.95}
            step={0.05}
            value={simTrafficLoad}
            onChange={(e) => setSimTrafficLoad(Number(e.target.value))}
            className="w-full accent-cyan-500"
          />
        </div>
        <button
          type="button"
          onClick={() => controlSim('configure')}
          className="rounded border border-cyan-500/50 bg-[#0B0E17] px-3 py-2 font-medium text-cyan-400 hover:bg-cyan-500/10 whitespace-nowrap shrink-0"
        >
          Apply Corridor Config
        </button>
      </div>

      {/* KPI Metrics */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs text-slate-400">RL Adaptive Progress</div>
          <div className="mt-1.5 font-mono text-xl font-semibold text-cyan-400 tabular-nums">
            {simState.ambulanceAdaptiveProgressKm.toFixed(2)} / {simState.totalDistanceKm} km
          </div>
          <div className="mt-1 font-mono text-xs text-slate-400 tabular-nums">Wait delay: {simState.adaptiveWaitSec}s</div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs text-slate-400">Fixed-Cycle Baseline</div>
          <div className="mt-1.5 font-mono text-xl font-semibold text-amber-400 tabular-nums">
            {simState.ambulanceFixedProgressKm.toFixed(2)} / {simState.totalDistanceKm} km
          </div>
          <div className="mt-1 font-mono text-xs text-slate-400 tabular-nums">Wait delay: {simState.fixedWaitSec}s</div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs text-slate-400">Cumulative Time Saved</div>
          <div className="mt-1.5 font-mono text-xl font-semibold text-emerald-400 tabular-nums">
            {simState.timeSavedSec} sec
          </div>
          <div className="mt-1 text-xs text-slate-400">RL green-wave vs unpreempted</div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs text-slate-400">Q-Agent Cumulative Reward</div>
          <div className="mt-1.5 font-mono text-xl font-semibold text-slate-100 tabular-nums">
            +{simState.rlRewardCumulative}
          </div>
          <div className="mt-1 font-mono text-xs text-slate-400 tabular-nums">Tick #{simState.tick}</div>
        </div>
      </div>

      {/* Live Map + Wait Time Telemetry Chart */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">Simulated Emergency Corridor Telemetry</h3>
          <LeafletMap
            nodes={nodes}
            segments={segments}
            simState={simState}
            mode="simulation"
            heightClass="h-[340px]"
          />
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-100">
            Cumulative Intersection Wait Delay (Fixed vs. RL Adaptive)
          </h3>
          <p className="mb-3 text-xs text-slate-400">
            Simulated seconds lost at red phases during corridor traversal
          </p>
          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={simState.historySeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="tick" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} />
                <YAxis unit="s" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} />
                <Tooltip contentStyle={{ backgroundColor: '#0B0E17', borderColor: '#1E293B', fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="fixedWaitSec" name="Fixed Cycle Wait (s)" stroke="#D97706" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="adaptiveWaitSec" name="RL Adaptive Wait (s)" stroke="#06B6D4" strokeWidth={2.5} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Intersection Signal Phase Matrix */}
      <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
        <h3 className="mb-3 text-sm font-semibold text-slate-100">Corridor Signal Preemption & Queue Matrix</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-4 font-medium">Intersection</th>
                <th className="py-2 pr-4 text-right font-medium">Route Pos</th>
                <th className="py-2 pr-4 font-medium">Fixed Signal</th>
                <th className="py-2 pr-4 font-medium">RL Adaptive Signal</th>
                <th className="py-2 pr-4 font-medium">RL Policy Action</th>
                <th className="py-2 text-right font-medium">Queue (Adapt / Fixed)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {simState.intersections.map((ix) => (
                <tr key={ix.nodeId} className="hover:bg-slate-800/35">
                  <td className="py-2 pr-4 font-medium text-slate-200">{ix.name}</td>
                  <td className="py-2 pr-4 text-right font-mono text-slate-400 tabular-nums">{ix.distanceAlongRouteKm} km</td>
                  <td className={`py-2 pr-4 font-mono ${ix.fixedSignalPhase === 'GREEN_CORRIDOR' ? 'text-emerald-400' : 'text-rose-400'}`}>
                    {ix.fixedSignalPhase}
                  </td>
                  <td className={`py-2 pr-4 font-mono ${ix.adaptiveSignalPhase === 'GREEN_CORRIDOR' ? 'text-cyan-400' : 'text-rose-400'}`}>
                    {ix.adaptiveSignalPhase}
                  </td>
                  <td className="py-2 pr-4 text-slate-300">{ix.rlActionLabel}</td>
                  <td className="py-2 text-right font-mono text-slate-300 tabular-nums">
                    {ix.queueVehiclesAdaptive} / {ix.queueVehiclesFixed} veh
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
