import http from 'node:http';
import path from 'node:path';
import dotenv from 'dotenv';
import express from 'express';
import type { NextFunction, Request, Response } from 'express';
import { createServer as createViteServer } from 'vite';
import { WebSocket, WebSocketServer } from 'ws';
import { parseCsvToDatasetSummary, ROAD_NODES, ROAD_SEGMENTS } from './server/ml/datasets.ts';
import { computeEmergencyRoutes, TrafficClearingSimulator } from './server/ml/networkAndRl.ts';
import { MLPipelineManager } from './server/ml/pipeline.ts';
import {
  authenticateUser,
  claimFirstAdmin,
  createUserAccount,
  deleteUserAccount,
  getPredictionLogs,
  getUsers,
  hasPasscodeEnv,
  needsFirstRunSetup,
  sanitizeUser,
  signSessionToken,
  updatePredictionActual,
  updateUserRole,
  verifySessionToken,
} from './server/storage.ts';
import type { SessionPayload } from './server/storage.ts';
import type { MLTaskId, ModelAlgorithm, PriorityLevel, SimState, UserRole } from './src/types/ems.ts';

dotenv.config();

interface AuthedRequest extends Request {
  session?: SessionPayload | null;
}

function attachSession(req: AuthedRequest, _res: Response, next: NextFunction): void {
  const header = req.headers.authorization;
  if (header && header.startsWith('Bearer ')) {
    const token = header.slice('Bearer '.length).trim();
    req.session = verifySessionToken(token);
  } else {
    req.session = null;
  }
  next();
}

function requireAuth(req: AuthedRequest, res: Response, next: NextFunction): void {
  if (!req.session) {
    res.status(401).json({ error: 'Authentication required. Please sign in or complete first-run admin setup.' });
    return;
  }
  next();
}

function requireRole(allowed: UserRole[]) {
  return (req: AuthedRequest, res: Response, next: NextFunction): void => {
    if (!req.session) {
      res.status(401).json({ error: 'Authentication required.' });
      return;
    }
    if (!allowed.includes(req.session.role)) {
      res.status(403).json({ error: `Role '${req.session.role}' lacks permission for this action.` });
      return;
    }
    next();
  };
}

function clampNum(val: unknown, min: number, max: number, fallback: number): number {
  const n = Number(val);
  if (Number.isNaN(n) || !Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

async function startServer(): Promise<void> {
  const app = express();
  const server = http.createServer(app);
  const wss = new WebSocketServer({ server, path: '/ws' });

  app.use(express.json({ limit: '4mb' }));
  app.use(attachSession);

  // Boot genuine ML Pipeline & RL Traffic Clearing Simulator
  const pipeline = new MLPipelineManager();
  const broadcastSim = (simState: SimState): void => {
    const payload = JSON.stringify({ type: 'sim:state', data: simState });
    for (const client of wss.clients) {
      if (client.readyState === WebSocket.OPEN) {
        client.send(payload);
      }
    }
  };
  const simulator = new TrafficClearingSimulator(pipeline, broadcastSim);

  wss.on('connection', (ws) => {
    ws.send(JSON.stringify({ type: 'sim:state', data: simulator.getState() }));
    ws.on('message', (raw) => {
      try {
        const msg = JSON.parse(raw.toString()) as { type?: string; action?: string };
        if (msg.type === 'sim:ping') {
          ws.send(JSON.stringify({ type: 'sim:pong', ts: Date.now() }));
        }
      } catch {
        // Ignore malformed websocket frames
      }
    });
  });

  // --- Auth & User Management Routes ---
  app.get('/api/auth/status', (req: AuthedRequest, res) => {
    const users = getUsers();
    const currentUser = req.session
      ? users.find((u) => u.id === req.session!.userId) || {
          id: req.session.userId,
          name: req.session.name,
          email: req.session.email,
          role: req.session.role,
          createdAt: new Date().toISOString(),
        }
      : null;

    res.json({
      needsSetup: needsFirstRunSetup(),
      hasPasscodeEnv: hasPasscodeEnv(),
      authenticated: Boolean(req.session),
      user: currentUser
        ? {
            id: currentUser.id,
            name: currentUser.name,
            email: currentUser.email,
            role: currentUser.role,
            createdAt: currentUser.createdAt,
          }
        : null,
    });
  });

  app.post('/api/auth/setup', (req, res) => {
    try {
      const { name, email, password } = req.body as { name?: string; email?: string; password?: string };
      const user = claimFirstAdmin(String(name || ''), String(email || ''), String(password || ''));
      const token = signSessionToken(user);
      res.status(201).json({ token, user });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Setup failed' });
    }
  });

  app.post('/api/auth/login', (req, res) => {
    const { email, password } = req.body as { email?: string; password?: string };
    const user = authenticateUser(String(email || ''), String(password || ''));
    if (!user) {
      res.status(401).json({ error: 'Invalid credentials.' });
      return;
    }
    const token = signSessionToken(user);
    res.json({ token, user });
  });

  app.post('/api/auth/logout', (_req, res) => {
    res.json({ ok: true });
  });

  app.get('/api/users', requireRole(['admin']), (_req, res) => {
    res.json(getUsers().map(sanitizeUser));
  });

  app.post('/api/users', requireRole(['admin']), (req, res) => {
    try {
      const { name, email, password, role } = req.body as {
        name?: string;
        email?: string;
        password?: string;
        role?: UserRole;
      };
      const validRoles: UserRole[] = ['admin', 'dispatcher', 'ml_engineer', 'operator'];
      const chosenRole = validRoles.includes(role as UserRole) ? (role as UserRole) : 'dispatcher';
      const user = createUserAccount(String(name || ''), String(email || ''), String(password || ''), chosenRole);
      res.status(201).json(user);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to create user' });
    }
  });

  app.patch('/api/users/:id/role', requireRole(['admin']), (req, res) => {
    try {
      const { role } = req.body as { role?: UserRole };
      const validRoles: UserRole[] = ['admin', 'dispatcher', 'ml_engineer', 'operator'];
      if (!role || !validRoles.includes(role)) {
        res.status(400).json({ error: 'Invalid role specified' });
        return;
      }
      const updated = updateUserRole(String(req.params.id), role);
      res.json(updated);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Role update failed' });
    }
  });

  app.delete('/api/users/:id', requireRole(['admin']), (req, res) => {
    try {
      deleteUserAccount(String(req.params.id));
      res.json({ ok: true });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Delete failed' });
    }
  });

  // --- Core Telemetry & ML Overview ---
  app.get('/api/overview', (_req, res) => {
    res.json({
      analytics: pipeline.getAnalyticsOverview(),
      models: pipeline.getAllMetrics(),
      datasets: pipeline.getDatasets(),
      nodes: ROAD_NODES,
      segments: ROAD_SEGMENTS,
      simState: simulator.getState(),
      trials: pipeline.getHyperoptTrials(),
    });
  });

  app.get('/api/models', (_req, res) => {
    res.json(pipeline.getAllMetrics());
  });

  app.post('/api/ml/train', requireRole(['admin', 'ml_engineer']), (req, res) => {
    const customParams = (req.body?.customParams || undefined) as
      | Partial<Record<ModelAlgorithm, Record<string, number>>>
      | undefined;
    const metrics = pipeline.trainAllTasks(customParams);
    res.json({ metrics, analytics: pipeline.getAnalyticsOverview() });
  });

  app.get('/api/ml/trials', (_req, res) => {
    res.json(pipeline.getHyperoptTrials());
  });

  app.post('/api/ml/tune', requireRole(['admin', 'ml_engineer']), (req, res) => {
    const { taskId, algorithm, nTrials } = req.body as {
      taskId?: MLTaskId;
      algorithm?: ModelAlgorithm;
      nTrials?: number;
    };
    const validTasks: MLTaskId[] = ['priority', 'congestion', 'eta', 'accident'];
    const tId = validTasks.includes(taskId as MLTaskId) ? (taskId as MLTaskId) : 'priority';
    const alg = algorithm || 'xgboost';
    const count = clampNum(nTrials, 3, 15, 8);
    const result = pipeline.runHyperparameterTuning(tId, alg, count);
    res.json({ ...result, allTrials: pipeline.getHyperoptTrials() });
  });

  // --- Dataset Management ---
  app.get('/api/datasets', (_req, res) => {
    res.json(pipeline.getDatasets());
  });

  app.post('/api/datasets/upload', requireRole(['admin', 'ml_engineer']), (req, res) => {
    try {
      const { name, taskId, csvContent } = req.body as {
        name?: string;
        taskId?: MLTaskId | 'network';
        csvContent?: string;
      };
      if (!csvContent || typeof csvContent !== 'string') {
        res.status(400).json({ error: 'CSV content is required' });
        return;
      }
      const { summary } = parseCsvToDatasetSummary(String(name || 'Custom Dataset'), taskId || 'priority', csvContent);
      const all = pipeline.addUploadedDataset(summary);
      res.status(201).json({ summary, datasets: all });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid CSV dataset' });
    }
  });

  // --- Genuine ML Prediction Endpoints ---
  app.post('/api/predict/priority', (req: AuthedRequest, res) => {
    const b = req.body || {};
    const result = pipeline.predictPriority(
      {
        severityScore: clampNum(b.severityScore, 1, 10, 7.5),
        heartRate: clampNum(b.heartRate, 30, 210, 118),
        spo2: clampNum(b.spo2, 65, 100, 91),
        systolicBp: clampNum(b.systolicBp, 55, 240, 96),
        patientAge: clampNum(b.patientAge, 1, 105, 62),
        distanceKm: clampNum(b.distanceKm, 0.5, 40, 6.4),
        trafficDensity: clampNum(b.trafficDensity, 0.05, 1, 0.68),
        weatherSeverity: clampNum(b.weatherSeverity, 0, 3, 1),
        roadCondition: clampNum(b.roadCondition, 0, 2, 0),
        signalCount: clampNum(b.signalCount, 0, 30, 8),
        hourOfDay: clampNum(b.hourOfDay, 0, 23, 17),
        algorithm: b.algorithm,
      },
      req.session?.email || 'viewer-session',
    );
    res.json(result);
  });

  app.post('/api/predict/congestion', (req: AuthedRequest, res) => {
    const b = req.body || {};
    const result = pipeline.predictCongestion(
      {
        segmentId: String(b.segmentId || 'S5'),
        hourOfDay: clampNum(b.hourOfDay, 0, 23, 17),
        dayOfWeek: clampNum(b.dayOfWeek, 0, 6, 2),
        vehicleDensity: clampNum(b.vehicleDensity, 0.05, 1, 0.72),
        avgSpeedKmh: clampNum(b.avgSpeedKmh, 5, 90, 26),
        weatherSeverity: clampNum(b.weatherSeverity, 0, 3, 1),
        incidentNearby: clampNum(b.incidentNearby, 0, 1, 0),
        algorithm: b.algorithm,
      },
      req.session?.email || 'viewer-session',
    );
    res.json(result);
  });

  app.post('/api/predict/eta', (req: AuthedRequest, res) => {
    const b = req.body || {};
    const validPrio: PriorityLevel[] = ['Critical', 'High', 'Medium', 'Low'];
    const prio = validPrio.includes(b.priorityLevel) ? (b.priorityLevel as PriorityLevel) : 'Critical';
    const result = pipeline.predictEta(
      {
        distanceKm: clampNum(b.distanceKm, 0.5, 50, 7.2),
        congestionIndex: clampNum(b.congestionIndex, 0.05, 1, 0.65),
        avgSpeedKmh: clampNum(b.avgSpeedKmh, 8, 90, 28),
        weatherSeverity: clampNum(b.weatherSeverity, 0, 3, 1),
        signalCount: clampNum(b.signalCount, 0, 35, 9),
        roadCondition: clampNum(b.roadCondition, 0, 2, 0),
        priorityLevel: prio,
        algorithm: b.algorithm,
      },
      req.session?.email || 'viewer-session',
    );
    res.json(result);
  });

  app.post('/api/predict/accident', (req: AuthedRequest, res) => {
    const b = req.body || {};
    const result = pipeline.predictAccidentRisk(
      {
        segmentId: String(b.segmentId || 'S8'),
        trafficVolume: clampNum(b.trafficVolume, 50, 2000, 880),
        weatherSeverity: clampNum(b.weatherSeverity, 0, 3, 1),
        roadCondition: clampNum(b.roadCondition, 0, 2, 1),
        hourOfDay: clampNum(b.hourOfDay, 0, 23, 18),
        historicalAccidents: clampNum(b.historicalAccidents, 0, 40, 14),
        avgSpeedKmh: clampNum(b.avgSpeedKmh, 8, 90, 42),
        visibilityKm: clampNum(b.visibilityKm, 0.5, 15, 5.2),
        algorithm: b.algorithm,
      },
      req.session?.email || 'viewer-session',
    );
    res.json(result);
  });

  // --- Route Optimization ---
  app.post('/api/routes/optimize', (req, res) => {
    const b = req.body || {};
    const validPrio: PriorityLevel[] = ['Critical', 'High', 'Medium', 'Low'];
    const prio = validPrio.includes(b.priority) ? (b.priority as PriorityLevel) : 'Critical';
    const result = computeEmergencyRoutes(
      pipeline,
      String(b.originId || 'N11'),
      String(b.destinationId || 'N13'),
      prio,
      clampNum(b.weatherSeverity, 0, 3, 1),
      clampNum(b.hourOfDay, 0, 23, 17),
      b.incidentSegmentId ? String(b.incidentSegmentId) : undefined,
    );
    res.json(result);
  });

  // --- Prediction History & Ground Truth Actuals ---
  app.get('/api/predictions', (_req, res) => {
    res.json(getPredictionLogs());
  });

  app.patch('/api/predictions/:id/actual', requireAuth, (req, res) => {
    const { actualOutcome, numericActual } = req.body as { actualOutcome?: string; numericActual?: number };
    const updated = updatePredictionActual(
      String(req.params.id),
      String(actualOutcome || ''),
      numericActual !== undefined ? Number(numericActual) : undefined,
    );
    if (!updated) {
      res.status(404).json({ error: 'Prediction record not found' });
      return;
    }
    res.json(updated);
  });

  // --- RL Adaptive Traffic Clearing Simulator ---
  app.get('/api/sim/state', (_req, res) => {
    res.json(simulator.getState());
  });

  app.post('/api/sim/control', requireAuth, (req, res) => {
    const { action, originId, destinationId, priority, weatherSeverity, trafficLoad } = req.body as {
      action?: 'start' | 'pause' | 'reset' | 'configure';
      originId?: string;
      destinationId?: string;
      priority?: PriorityLevel;
      weatherSeverity?: number;
      trafficLoad?: number;
    };

    if (action === 'configure') {
      const s = simulator.configure(
        String(originId || 'N11'),
        String(destinationId || 'N13'),
        priority || 'Critical',
        clampNum(weatherSeverity, 0, 3, 1),
        clampNum(trafficLoad, 0.1, 0.95, 0.72),
      );
      res.json(s);
      return;
    }
    if (action === 'start') {
      res.json(simulator.start());
      return;
    }
    if (action === 'pause') {
      res.json(simulator.pause());
      return;
    }
    res.json(simulator.reset(String(originId || 'N11'), String(destinationId || 'N13')));
  });

  // --- Vite / Static Serving ---
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const PORT = 3000;
  server.listen(PORT, '0.0.0.0', () => {
    console.log(`AegisRoute EMS server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
