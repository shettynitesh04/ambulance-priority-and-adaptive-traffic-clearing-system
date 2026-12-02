import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Clock,
  Cpu,
  Database,
  FileDown,
  GitBranch,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  Navigation,
  ShieldCheck,
  Sliders,
  TrafficCone,
  Users,
  X,
} from 'lucide-react';
import { AuthModal } from './components/AuthModal.tsx';
import { apiFetch, setAuthToken } from './lib/api.ts';
import type {
  AnalyticsOverview,
  AuthStatus,
  DatasetSummary,
  HyperoptTrial,
  ModelMetrics,
  PredictionLogEntry,
  RoadNode,
  RoadSegment,
  SimState,
  UserProfile,
} from './types/ems.ts';
import { DashboardOverview } from './views/DashboardOverview.tsx';
import { MlAnalyticsAndExplainability } from './views/MlAnalyticsAndExplainability.tsx';
import { MlOpsAndAdmin } from './views/MlOpsAndAdmin.tsx';
import { PredictionConsoles } from './views/PredictionConsoles.tsx';
import { RouteAndSimulation } from './views/RouteAndSimulation.tsx';

type PageId =
  | 'dashboard'
  | 'priority'
  | 'congestion'
  | 'eta'
  | 'accident'
  | 'routes'
  | 'simulation'
  | 'performance'
  | 'explainability'
  | 'analytics'
  | 'datasets'
  | 'training'
  | 'history'
  | 'users'
  | 'reports';

interface NavSection {
  title: string;
  items: { id: PageId; label: string; icon: typeof LayoutDashboard }[];
}

const NAV_SECTIONS: NavSection[] = [
  {
    title: 'Operations',
    items: [{ id: 'dashboard', label: 'Admin Dashboard', icon: LayoutDashboard }],
  },
  {
    title: 'Prediction Engines',
    items: [
      { id: 'priority', label: 'Ambulance Priority', icon: ShieldCheck },
      { id: 'congestion', label: 'Traffic Congestion', icon: TrafficCone },
      { id: 'eta', label: 'Ambulance ETA', icon: Clock },
      { id: 'accident', label: 'Accident Risk', icon: AlertTriangle },
    ],
  },
  {
    title: 'Routing & RL Control',
    items: [
      { id: 'routes', label: 'Emergency Routes', icon: Navigation },
      { id: 'simulation', label: 'Traffic Clearing Sim', icon: Activity },
    ],
  },
  {
    title: 'Analytics & XAI',
    items: [
      { id: 'performance', label: 'ML Performance', icon: BarChart3 },
      { id: 'explainability', label: 'SHAP & Importance', icon: GitBranch },
      { id: 'analytics', label: 'Historical Analytics', icon: Sliders },
    ],
  },
  {
    title: 'MLOps & Governance',
    items: [
      { id: 'datasets', label: 'Dataset Management', icon: Database },
      { id: 'training', label: 'Model Training', icon: Cpu },
      { id: 'history', label: 'Prediction History', icon: History },
      { id: 'users', label: 'User Management', icon: Users },
      { id: 'reports', label: 'Reports & Export', icon: FileDown },
    ],
  },
];

const PAGE_TITLES: Record<PageId, string> = {
  dashboard: 'Operations / Admin Dashboard',
  priority: 'Prediction Engines / Ambulance Priority',
  congestion: 'Prediction Engines / Traffic Congestion (5–60m)',
  eta: 'Prediction Engines / Ambulance ETA',
  accident: 'Prediction Engines / Accident Risk',
  routes: 'Routing & RL Control / Emergency Route Analysis',
  simulation: 'Routing & RL Control / Adaptive Traffic Clearing Sim',
  performance: 'Analytics & XAI / ML Model Performance',
  explainability: 'Analytics & XAI / Feature Importance & SHAP',
  analytics: 'Analytics & XAI / Historical Prediction Analytics',
  datasets: 'MLOps & Governance / Dataset Management',
  training: 'MLOps & Governance / Model Training & Hyperopt',
  history: 'MLOps & Governance / Prediction History',
  users: 'MLOps & Governance / User Management & RBAC',
  reports: 'MLOps & Governance / Reports & Export',
};

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('dashboard');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [analytics, setAnalytics] = useState<AnalyticsOverview | null>(null);
  const [models, setModels] = useState<ModelMetrics[]>([]);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [nodes, setNodes] = useState<RoadNode[]>([]);
  const [segments, setSegments] = useState<RoadSegment[]>([]);
  const [simState, setSimState] = useState<SimState | null>(null);
  const [trials, setTrials] = useState<HyperoptTrial[]>([]);
  const [predictions, setPredictions] = useState<PredictionLogEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [authStatus, setAuthStatus] = useState<AuthStatus>({
    needsSetup: true,
    hasPasscodeEnv: false,
    authenticated: false,
    user: null,
  });
  const [authModalOpen, setAuthModalOpen] = useState(false);

  const [wsConnected, setWsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [overview, preds, auth] = await Promise.all([
        apiFetch<{
          analytics: AnalyticsOverview;
          models: ModelMetrics[];
          datasets: DatasetSummary[];
          nodes: RoadNode[];
          segments: RoadSegment[];
          simState: SimState;
          trials: HyperoptTrial[];
        }>('/api/overview'),
        apiFetch<PredictionLogEntry[]>('/api/predictions'),
        apiFetch<AuthStatus>('/api/auth/status'),
      ]);
      setAnalytics(overview.analytics);
      setModels(overview.models);
      setDatasets(overview.datasets);
      setNodes(overview.nodes);
      setSegments(overview.segments);
      setSimState(overview.simState);
      setTrials(overview.trials);
      setPredictions(preds);
      setAuthStatus(auth);
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Failed to load server telemetry');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  // Connect WebSocket for real-time server-authoritative traffic clearing simulator
  useEffect(() => {
    let active = true;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    function connect() {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
      wsRef.current = ws;

      ws.onopen = () => {
        if (active) setWsConnected(true);
      };
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data) as { type: string; data?: SimState };
          if (msg.type === 'sim:state' && msg.data && active) {
            setSimState(msg.data);
          }
        } catch {
          // Ignore invalid JSON frames
        }
      };
      ws.onclose = () => {
        if (active) {
          setWsConnected(false);
          reconnectTimer = setTimeout(connect, 3000);
        }
      };
    }

    connect();
    return () => {
      active = false;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, []);

  async function handleSignOut() {
    await apiFetch('/api/auth/logout', { method: 'POST' });
    setAuthToken(null);
    await refreshAll();
  }

  function handleAuthenticated(user: UserProfile) {
    setAuthStatus((prev) => ({
      ...prev,
      needsSetup: false,
      authenticated: true,
      user,
    }));
    void refreshAll();
  }

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between bg-[#0B0E17] border-r border-slate-800">
      <div className="overflow-y-auto p-4">
        <div className="mb-6 px-2">
          <div className="text-base font-bold tracking-tight text-slate-100 whitespace-nowrap">
            AegisRoute EMS
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            Ambulance Priority & Traffic AI
          </div>
        </div>

        <nav className="space-y-5">
          {NAV_SECTIONS.map((section) => (
            <div key={section.title}>
              <div className="mb-1.5 px-2 text-[11px] font-medium text-slate-500">
                {section.title}
              </div>
              <div className="space-y-0.5">
                {section.items.map((item) => {
                  const Icon = item.icon;
                  const isActive = activePage === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        setActivePage(item.id);
                        setMobileMenuOpen(false);
                      }}
                      className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-xs font-medium transition-colors whitespace-nowrap ${
                        isActive
                          ? 'bg-cyan-500/15 text-cyan-400'
                          : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-100'
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate">{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>
      </div>

      <div className="border-t border-slate-800 p-4 text-xs">
        {authStatus.authenticated && authStatus.user ? (
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="truncate font-medium text-slate-200">{authStatus.user.name}</div>
              <div className="truncate font-mono text-[11px] text-cyan-400">{authStatus.user.role}</div>
            </div>
            <button
              type="button"
              onClick={handleSignOut}
              className="rounded p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              title="Sign out"
              aria-label="Sign out"
            >
              <LogOut className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => setAuthModalOpen(true)}
            className="w-full rounded border border-cyan-500/50 bg-[#111827] px-3 py-2 text-center font-medium text-cyan-400 hover:bg-cyan-500/10"
          >
            {authStatus.needsSetup ? 'Claim Admin Account' : 'Operator Sign In'}
          </button>
        )}
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#07090E] text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block lg:w-64 lg:shrink-0">{sidebarContent}</aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-64 shrink-0">{sidebarContent}</div>
          <div
            className="flex-1 bg-black/70"
            onClick={() => setMobileMenuOpen(false)}
          >
            <button
              type="button"
              onClick={() => setMobileMenuOpen(false)}
              className="m-3 rounded bg-slate-900 p-2 text-slate-200"
              aria-label="Close navigation"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar Contract */}
        <header className="flex h-14 items-center justify-between gap-8 border-b border-slate-800 bg-[#0B0E17] px-4 lg:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded p-1.5 text-slate-300 hover:bg-slate-800 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <span className="truncate text-xs font-medium text-slate-300">
              {PAGE_TITLES[activePage]}
            </span>
          </div>

          <div className="flex items-center gap-4 shrink-0">
            <div className="hidden sm:flex items-center gap-2 text-xs text-slate-400 whitespace-nowrap">
              <span
                className={`inline-block h-2 w-2 rounded-full ${
                  wsConnected ? 'bg-emerald-500' : 'bg-amber-500'
                }`}
              />
              <span>{wsConnected ? 'Live Sim Stream' : 'Reconnecting'}</span>
              <span aria-hidden="true">·</span>
              <span>Simulated Data</span>
            </div>

            <button
              type="button"
              onClick={() => setActivePage('simulation')}
              className="rounded bg-cyan-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 whitespace-nowrap shrink-0"
            >
              Traffic Simulator
            </button>
          </div>
        </header>

        {/* Active Viewport */}
        <main className="flex-1 overflow-y-auto p-4 lg:p-6">
          {loading ? (
            <div className="space-y-4">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
                {[1, 2, 3, 4].map((n) => (
                  <div key={n} className="h-28 animate-pulse rounded-lg border border-slate-800 bg-[#111827]" />
                ))}
              </div>
              <div className="h-96 animate-pulse rounded-lg border border-slate-800 bg-[#111827]" />
            </div>
          ) : loadError || !analytics || !simState ? (
            <div className="rounded-lg border border-rose-900 bg-rose-950/30 p-6 text-sm text-rose-300">
              {loadError || 'Unable to load ML telemetry.'}
            </div>
          ) : (
            <>
              {activePage === 'dashboard' && (
                <DashboardOverview
                  analytics={analytics}
                  models={models}
                  nodes={nodes}
                  segments={segments}
                  onNavigate={(p) => setActivePage(p as PageId)}
                />
              )}

              {(activePage === 'priority' ||
                activePage === 'congestion' ||
                activePage === 'eta' ||
                activePage === 'accident') && (
                <PredictionConsoles
                  mode={activePage}
                  segments={segments}
                  onPredictionLogged={() => void refreshAll()}
                />
              )}

              {(activePage === 'routes' || activePage === 'simulation') && (
                <RouteAndSimulation
                  mode={activePage}
                  nodes={nodes}
                  segments={segments}
                  simState={simState}
                  wsConnected={wsConnected}
                  isAuthenticated={authStatus.authenticated}
                  onRequireAuth={() => setAuthModalOpen(true)}
                  onSimStateUpdate={setSimState}
                />
              )}

              {(activePage === 'performance' ||
                activePage === 'explainability' ||
                activePage === 'analytics') && (
                <MlAnalyticsAndExplainability
                  mode={activePage}
                  models={models}
                  analytics={analytics}
                  datasets={datasets}
                />
              )}

              {(activePage === 'datasets' ||
                activePage === 'training' ||
                activePage === 'history' ||
                activePage === 'users' ||
                activePage === 'reports') && (
                <MlOpsAndAdmin
                  mode={activePage}
                  datasets={datasets}
                  models={models}
                  trials={trials}
                  predictions={predictions}
                  analytics={analytics}
                  authStatus={authStatus}
                  onRequireAuth={() => setAuthModalOpen(true)}
                  onRefreshAll={refreshAll}
                />
              )}
            </>
          )}
        </main>
      </div>

      <AuthModal
        open={authModalOpen}
        authStatus={authStatus}
        onClose={() => setAuthModalOpen(false)}
        onAuthenticated={handleAuthenticated}
      />
    </div>
  );
}
