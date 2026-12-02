import type {
  PriorityLevel,
  RoadNode,
  RoadSegment,
  RouteComparisonResult,
  RoutePathDetails,
  SignalPhase,
  SimIntersection,
  SimState,
} from '../../src/types/ems.ts';
import { ROAD_NODES, ROAD_SEGMENTS } from './datasets.ts';
import type { MLPipelineManager } from './pipeline.ts';

function enrichSegments(
  pipeline: MLPipelineManager,
  hourOfDay: number,
  weatherSeverity: number,
  incidentSegmentId?: string,
): RoadSegment[] {
  return ROAD_SEGMENTS.map((seg) => {
    const incident = seg.id === incidentSegmentId ? 1 : 0;
    const isPeak = (hourOfDay >= 7 && hourOfDay <= 10) || (hourOfDay >= 16 && hourOfDay <= 19);
    const density = Math.min(0.97, seg.baseTrafficDensity + (isPeak ? 0.16 : -0.06) + weatherSeverity * 0.06 + incident * 0.25);
    const estSpeed = Math.max(10, seg.speedLimitKmh * (1 - density * 0.62));

    const congPred = pipeline.predictCongestionInternal(seg.id, hourOfDay, density, estSpeed, weatherSeverity, incident);
    const accProb = pipeline.predictAccidentProbInternal(seg.id, density * 980, weatherSeverity, seg.roadCondition, hourOfDay, seg.historicalAccidents, estSpeed, Math.max(1.2, 10 - weatherSeverity * 2.5));
    const etaPred = pipeline.predictEtaInternal(seg.distanceKm, congPred.congestionIndex, congPred.speedKmh, weatherSeverity, seg.signalCount, seg.roadCondition, 'High');

    return {
      ...seg,
      predictedCongestion: congPred.level,
      congestionIndex: congPred.congestionIndex,
      predictedSpeedKmh: congPred.speedKmh,
      accidentRiskScore: Number((accProb * 100).toFixed(1)),
      predictedTravelMinutes: Number(Math.max(0.6, etaPred + incident * 4.5).toFixed(2)),
    };
  });
}

function dijkstraPath(
  originId: string,
  destinationId: string,
  segments: RoadSegment[],
  weightFn: (seg: RoadSegment) => number,
): { nodeIds: string[]; segmentIds: string[] } {
  const adj = new Map<string, { next: string; seg: RoadSegment }[]>();
  for (const node of ROAD_NODES) adj.set(node.id, []);
  for (const seg of segments) {
    adj.get(seg.from)?.push({ next: seg.to, seg });
    adj.get(seg.to)?.push({ next: seg.from, seg });
  }

  const dist = new Map<string, number>();
  const prevNode = new Map<string, string>();
  const prevSeg = new Map<string, RoadSegment>();
  const visited = new Set<string>();

  for (const node of ROAD_NODES) dist.set(node.id, Infinity);
  dist.set(originId, 0);

  while (visited.size < ROAD_NODES.length) {
    let curr: string | null = null;
    let bestD = Infinity;
    for (const [id, d] of dist.entries()) {
      if (!visited.has(id) && d < bestD) {
        bestD = d;
        curr = id;
      }
    }
    if (!curr || curr === destinationId || bestD === Infinity) break;
    visited.add(curr);

    for (const edge of adj.get(curr) || []) {
      if (visited.has(edge.next)) continue;
      const alt = bestD + weightFn(edge.seg);
      if (alt < (dist.get(edge.next) ?? Infinity)) {
        dist.set(edge.next, alt);
        prevNode.set(edge.next, curr);
        prevSeg.set(edge.next, edge.seg);
      }
    }
  }

  const nodeIds: string[] = [];
  const segmentIds: string[] = [];
  let cursor: string | undefined = destinationId;
  while (cursor) {
    nodeIds.unshift(cursor);
    const pSeg = prevSeg.get(cursor);
    if (pSeg) segmentIds.unshift(pSeg.id);
    cursor = prevNode.get(cursor);
  }
  return { nodeIds, segmentIds };
}

function buildRouteDetails(
  strategy: 'shortest' | 'fastest_ml',
  nodeIds: string[],
  segmentIds: string[],
  segments: RoadSegment[],
): RoutePathDetails {
  const segMap = new Map(segments.map((s) => [s.id, s]));
  const nodeMap = new Map(ROAD_NODES.map((n) => [n.id, n]));
  const pathSegs = segmentIds.map((id) => segMap.get(id)!).filter(Boolean);
  const coordinates: [number, number][] = nodeIds
    .map((id) => nodeMap.get(id))
    .filter((n): n is RoadNode => Boolean(n))
    .map((n) => [n.lat, n.lng]);

  const totalDistanceKm = Number(pathSegs.reduce((a, b) => a + b.distanceKm, 0).toFixed(2));
  const estimatedMinutes = Number(pathSegs.reduce((a, b) => a + (b.predictedTravelMinutes ?? 1.5), 0).toFixed(2));
  const avgCongestionIndex = Number(
    (pathSegs.reduce((a, b) => a + (b.congestionIndex ?? 0.5), 0) / Math.max(1, pathSegs.length)).toFixed(3),
  );
  const cumulativeRiskScore = Number(
    (pathSegs.reduce((a, b) => a + (b.accidentRiskScore ?? 15), 0) / Math.max(1, pathSegs.length)).toFixed(1),
  );
  const signalCount = pathSegs.reduce((a, b) => a + b.signalCount, 0);

  return {
    strategy,
    nodeIds,
    segmentIds,
    coordinates,
    totalDistanceKm,
    estimatedMinutes,
    avgCongestionIndex,
    cumulativeRiskScore,
    signalCount,
    segments: pathSegs,
  };
}

export function computeEmergencyRoutes(
  pipeline: MLPipelineManager,
  originId: string,
  destinationId: string,
  priority: PriorityLevel,
  weatherSeverity: number,
  hourOfDay: number,
  incidentSegmentId?: string,
): RouteComparisonResult {
  const enriched = enrichSegments(pipeline, hourOfDay, weatherSeverity, incidentSegmentId);
  const priorityRiskWeight = priority === 'Critical' ? 0.045 : priority === 'High' ? 0.032 : 0.018;

  const shortestPath = dijkstraPath(originId, destinationId, enriched, (seg) => seg.distanceKm);
  const fastestPath = dijkstraPath(
    originId,
    destinationId,
    enriched,
    (seg) => (seg.predictedTravelMinutes ?? 2) + (seg.accidentRiskScore ?? 10) * priorityRiskWeight,
  );

  const shortestRoute = buildRouteDetails('shortest', shortestPath.nodeIds, shortestPath.segmentIds, enriched);
  const fastestMlRoute = buildRouteDetails('fastest_ml', fastestPath.nodeIds, fastestPath.segmentIds, enriched);

  const timeSavedMinutes = Number((shortestRoute.estimatedMinutes - fastestMlRoute.estimatedMinutes).toFixed(2));
  const riskReductionPct =
    shortestRoute.cumulativeRiskScore > 0
      ? Number(
          (((shortestRoute.cumulativeRiskScore - fastestMlRoute.cumulativeRiskScore) / shortestRoute.cumulativeRiskScore) * 100).toFixed(1),
        )
      : 0;

  const recommendationNote =
    timeSavedMinutes > 0.2
      ? `ML-optimized corridor saves ${timeSavedMinutes} min over geometric shortest path by bypassing high-congestion/risk segments.`
      : `Geometric shortest corridor aligns with fastest ML-predicted corridor under current traffic load.`;

  return {
    originId,
    destinationId,
    priority,
    weatherSeverity,
    incidentSegmentId,
    shortestRoute,
    fastestMlRoute,
    timeSavedMinutes,
    riskReductionPct,
    recommendationNote,
  };
}

// Q-Learning RL Agent for Adaptive Emergency Signal Preemption
export class TrafficClearingSimulator {
  // Q-table: stateKey -> [Q(Hold Fixed), Q(Preempt Green), Q(Extend+Gate), Q(Full Flush)]
  private qTable = new Map<string, [number, number, number, number]>();
  private state: SimState;
  private intervalHandle: ReturnType<typeof setInterval> | null = null;
  private onTickBroadcast: (state: SimState) => void;
  private pipeline: MLPipelineManager;

  constructor(pipeline: MLPipelineManager, onTickBroadcast: (state: SimState) => void) {
    this.pipeline = pipeline;
    this.onTickBroadcast = onTickBroadcast;
    this.trainQAgent();
    this.state = this.createInitialState('N11', 'N13', 'Critical', 1, 0.72);
  }

  private stateKey(distBucket: number, queueBucket: number, prioBucket: number): string {
    return `${distBucket}_${queueBucket}_${prioBucket}`;
  }

  private trainQAgent(): void {
    // 400 simulated intersection episodes training Q-values via Bellman updates
    const alpha = 0.2;
    const gamma = 0.85;
    for (let ep = 0; ep < 400; ep++) {
      const distBucket = ep % 4; // 0=approaching <0.6km, 1=mid, 2=far, 3=passed
      const queueBucket = Math.floor(ep / 4) % 3; // 0=light, 1=mod, 2=heavy
      const prioBucket = Math.floor(ep / 12) % 3; // 0=low/med, 1=high, 2=critical

      const key = this.stateKey(distBucket, queueBucket, prioBucket);
      const qVals = this.qTable.get(key) || [0, 0, 0, 0];

      for (let act = 0; act < 4; act++) {
        // Simulated environment reward: balance ambulance delay vs cross-street spillback
        let ambDelayPenalty = 0;
        let crossSpillPenalty = 0;

        if (distBucket === 0) {
          ambDelayPenalty = act === 0 ? -18 * (prioBucket + 1) : act === 1 ? -2 : act === 2 ? -1 : 0;
          crossSpillPenalty = act === 0 ? 0 : act === 1 ? -3 : act === 2 ? -4 * (queueBucket + 1) : -7 * (queueBucket + 1);
        } else if (distBucket === 1) {
          ambDelayPenalty = act === 0 ? -9 * (prioBucket + 1) : act === 2 ? -1 : -2;
          crossSpillPenalty = act === 2 ? -2 : act === 3 ? -8 : 0;
        } else {
          ambDelayPenalty = 0;
          crossSpillPenalty = act === 0 ? 2 : -5 * act;
        }

        const reward = ambDelayPenalty + crossSpillPenalty;
        const nextMax = Math.max(...qVals);
        qVals[act] = qVals[act] + alpha * (reward + gamma * nextMax - qVals[act]);
      }
      this.qTable.set(key, qVals as [number, number, number, number]);
    }
  }

  private chooseRlAction(distKm: number, queueVeh: number, priority: PriorityLevel): { action: number; label: string; reward: number } {
    const distBucket = distKm < 0.65 && distKm > -0.15 ? 0 : distKm >= 0.65 && distKm < 1.5 ? 1 : distKm >= 1.5 ? 2 : 3;
    const queueBucket = queueVeh > 18 ? 2 : queueVeh > 9 ? 1 : 0;
    const prioBucket = priority === 'Critical' ? 2 : priority === 'High' ? 1 : 0;

    const qVals = this.qTable.get(this.stateKey(distBucket, queueBucket, prioBucket)) || [0, 1, 0, 0];
    let bestAct = 0;
    for (let i = 1; i < 4; i++) {
      if (qVals[i] > qVals[bestAct]) bestAct = i;
    }

    const labels = [
      'Hold Normal Cycle',
      'Early Green Preemption',
      'Phase Extension + Upstream Gate',
      'Full Green-Wave Corridor Flush',
    ];
    return { action: bestAct, label: labels[bestAct], reward: Number(qVals[bestAct].toFixed(2)) };
  }

  private createInitialState(
    originId: string,
    destinationId: string,
    priority: PriorityLevel,
    weatherSeverity: number,
    trafficLoad: number,
  ): SimState {
    const routeRes = computeEmergencyRoutes(this.pipeline, originId, destinationId, priority, weatherSeverity, 17);
    const chosen = routeRes.fastestMlRoute;
    const nodeMap = new Map(ROAD_NODES.map((n) => [n.id, n]));

    let cumDist = 0;
    const intersections: SimIntersection[] = [];
    for (let i = 0; i < chosen.nodeIds.length; i++) {
      const node = nodeMap.get(chosen.nodeIds[i]);
      if (!node) continue;
      if (i > 0 && chosen.segments[i - 1]) {
        cumDist += chosen.segments[i - 1].distanceKm;
      }
      intersections.push({
        nodeId: node.id,
        name: node.name,
        lat: node.lat,
        lng: node.lng,
        distanceAlongRouteKm: Number(cumDist.toFixed(2)),
        fixedSignalPhase: i % 2 === 0 ? 'GREEN_CORRIDOR' : 'RED_CROSS',
        adaptiveSignalPhase: i === 0 ? 'GREEN_CORRIDOR' : 'RED_CROSS',
        rlActionLabel: 'Hold Normal Cycle',
        queueVehiclesFixed: Math.round(8 + trafficLoad * 16),
        queueVehiclesAdaptive: Math.round(8 + trafficLoad * 16),
        preempted: false,
      });
    }

    const startNode = nodeMap.get(chosen.nodeIds[0]) || ROAD_NODES[0];
    const endNode = nodeMap.get(chosen.nodeIds[chosen.nodeIds.length - 1]) || ROAD_NODES[ROAD_NODES.length - 1];

    return {
      sessionId: `SIM-${Date.now().toString().slice(-6)}`,
      running: false,
      tick: 0,
      modeLabel: 'Simulated Real-Time Control',
      priority,
      weatherSeverity,
      trafficLoad,
      originName: startNode.name,
      destinationName: endNode.name,
      totalDistanceKm: Math.max(1.2, chosen.totalDistanceKm),
      ambulanceAdaptiveProgressKm: 0,
      ambulanceFixedProgressKm: 0,
      adaptiveLat: startNode.lat,
      adaptiveLng: startNode.lng,
      fixedLat: startNode.lat,
      fixedLng: startNode.lng,
      adaptiveElapsedSec: 0,
      fixedElapsedSec: 0,
      adaptiveWaitSec: 0,
      fixedWaitSec: 0,
      timeSavedSec: 0,
      rlRewardCumulative: 0,
      activeRlRecommendation: 'Standby — Ready to engage RL green-wave preemption',
      routeCoordinates: chosen.coordinates,
      intersections,
      historySeries: [],
    };
  }

  private interpolateCoord(progressKm: number): [number, number] {
    const ints = this.state.intersections;
    if (ints.length === 0) return [37.7631, -122.4586];
    if (progressKm <= 0) return [ints[0].lat, ints[0].lng];
    const last = ints[ints.length - 1];
    if (progressKm >= last.distanceAlongRouteKm) return [last.lat, last.lng];

    for (let i = 1; i < ints.length; i++) {
      const prev = ints[i - 1];
      const curr = ints[i];
      if (progressKm <= curr.distanceAlongRouteKm) {
        const span = Math.max(0.01, curr.distanceAlongRouteKm - prev.distanceAlongRouteKm);
        const t = (progressKm - prev.distanceAlongRouteKm) / span;
        return [
          Number((prev.lat + (curr.lat - prev.lat) * t).toFixed(6)),
          Number((prev.lng + (curr.lng - prev.lng) * t).toFixed(6)),
        ];
      }
    }
    return [last.lat, last.lng];
  }

  getState(): SimState {
    return this.state;
  }

  configure(originId: string, destinationId: string, priority: PriorityLevel, weatherSeverity: number, trafficLoad: number): SimState {
    this.pause();
    this.state = this.createInitialState(originId, destinationId, priority, weatherSeverity, trafficLoad);
    this.onTickBroadcast(this.state);
    return this.state;
  }

  start(): SimState {
    if (this.state.running) return this.state;
    if (this.state.ambulanceAdaptiveProgressKm >= this.state.totalDistanceKm && this.state.ambulanceFixedProgressKm >= this.state.totalDistanceKm) {
      this.state = this.createInitialState('N11', 'N13', this.state.priority, this.state.weatherSeverity, this.state.trafficLoad);
    }
    this.state.running = true;
    this.intervalHandle = setInterval(() => {
      this.step();
    }, 1000);
    this.onTickBroadcast(this.state);
    return this.state;
  }

  pause(): SimState {
    this.state.running = false;
    if (this.intervalHandle) {
      clearInterval(this.intervalHandle);
      this.intervalHandle = null;
    }
    this.onTickBroadcast(this.state);
    return this.state;
  }

  reset(originId = 'N11', destinationId = 'N13'): SimState {
    this.pause();
    this.state = this.createInitialState(originId, destinationId, this.state.priority, this.state.weatherSeverity, this.state.trafficLoad);
    this.onTickBroadcast(this.state);
    return this.state;
  }

  step(): void {
    if (!this.state.running) return;
    this.state.tick += 1;
    const dtSec = 2; // Each 1s wall tick simulates 2s corridor progression

    const baseCruiseKmh = Math.max(24, 56 - this.state.trafficLoad * 24 - this.state.weatherSeverity * 4);
    let adaptiveBlocked = false;
    let fixedBlocked = false;
    let stepReward = 0;
    let leadActionMsg = 'Maintaining corridor progression';

    for (let i = 0; i < this.state.intersections.length; i++) {
      const ix = this.state.intersections[i];
      // Fixed-time cycle alternates every 16 simulated ticks
      const fixedCyclePos = (this.state.tick + i * 5) % 16;
      const fixedPhase: SignalPhase = fixedCyclePos < 7 ? 'GREEN_CORRIDOR' : fixedCyclePos === 7 ? 'YELLOW_TRANSITION' : 'RED_CROSS';
      ix.fixedSignalPhase = fixedPhase;

      const distAdaptive = ix.distanceAlongRouteKm - this.state.ambulanceAdaptiveProgressKm;
      const rl = this.chooseRlAction(distAdaptive, ix.queueVehiclesAdaptive, this.state.priority);
      ix.rlActionLabel = rl.label;

      if (rl.action >= 1 && distAdaptive > -0.1 && distAdaptive < 1.2) {
        ix.adaptiveSignalPhase = 'GREEN_CORRIDOR';
        ix.preempted = true;
        ix.queueVehiclesAdaptive = Math.max(2, ix.queueVehiclesAdaptive - 2);
        leadActionMsg = `${rl.label} active at ${ix.name} (${Math.max(0, distAdaptive).toFixed(2)} km ahead)`;
        stepReward += Math.max(1, 5 + rl.reward * 0.1);
      } else {
        ix.adaptiveSignalPhase = fixedPhase;
        ix.preempted = false;
        ix.queueVehiclesAdaptive = Math.min(28, Math.max(4, Math.round(ix.queueVehiclesAdaptive + (fixedPhase === 'RED_CROSS' ? 0.5 : -0.5))));
      }

      ix.queueVehiclesFixed = Math.min(30, Math.max(5, Math.round(ix.queueVehiclesFixed + (fixedPhase === 'RED_CROSS' ? 0.8 : -0.6))));

      if (Math.abs(distAdaptive) < 0.08 && ix.adaptiveSignalPhase === 'RED_CROSS') adaptiveBlocked = true;
      const distFixed = ix.distanceAlongRouteKm - this.state.ambulanceFixedProgressKm;
      if (Math.abs(distFixed) < 0.08 && ix.fixedSignalPhase === 'RED_CROSS') fixedBlocked = true;
    }

    let adaptiveSpeed = baseCruiseKmh * 1.08;
    let fixedSpeed = baseCruiseKmh * 0.88;

    if (this.state.ambulanceAdaptiveProgressKm < this.state.totalDistanceKm) {
      this.state.adaptiveElapsedSec += dtSec;
      if (adaptiveBlocked) {
        this.state.adaptiveWaitSec += dtSec;
        adaptiveSpeed = 0;
      } else {
        this.state.ambulanceAdaptiveProgressKm = Math.min(
          this.state.totalDistanceKm,
          Number((this.state.ambulanceAdaptiveProgressKm + (adaptiveSpeed * dtSec) / 3600).toFixed(3)),
        );
      }
    }

    if (this.state.ambulanceFixedProgressKm < this.state.totalDistanceKm) {
      this.state.fixedElapsedSec += dtSec;
      if (fixedBlocked) {
        this.state.fixedWaitSec += dtSec;
        fixedSpeed = 0;
      } else {
        this.state.ambulanceFixedProgressKm = Math.min(
          this.state.totalDistanceKm,
          Number((this.state.ambulanceFixedProgressKm + (fixedSpeed * dtSec) / 3600).toFixed(3)),
        );
      }
    }

    const [aLat, aLng] = this.interpolateCoord(this.state.ambulanceAdaptiveProgressKm);
    const [fLat, fLng] = this.interpolateCoord(this.state.ambulanceFixedProgressKm);
    this.state.adaptiveLat = aLat;
    this.state.adaptiveLng = aLng;
    this.state.fixedLat = fLat;
    this.state.fixedLng = fLng;

    this.state.timeSavedSec = Math.max(0, this.state.fixedWaitSec - this.state.adaptiveWaitSec + Math.round((this.state.ambulanceAdaptiveProgressKm - this.state.ambulanceFixedProgressKm) * 38));
    this.state.rlRewardCumulative = Number((this.state.rlRewardCumulative + stepReward).toFixed(1));
    this.state.activeRlRecommendation = leadActionMsg;

    this.state.historySeries = [
      ...this.state.historySeries.slice(-29),
      {
        tick: this.state.tick,
        fixedWaitSec: this.state.fixedWaitSec,
        adaptiveWaitSec: this.state.adaptiveWaitSec,
        adaptiveSpeedKmh: Number(adaptiveSpeed.toFixed(1)),
        fixedSpeedKmh: Number(fixedSpeed.toFixed(1)),
      },
    ];

    if (
      this.state.ambulanceAdaptiveProgressKm >= this.state.totalDistanceKm &&
      this.state.ambulanceFixedProgressKm >= this.state.totalDistanceKm
    ) {
      this.state.running = false;
      if (this.intervalHandle) {
        clearInterval(this.intervalHandle);
        this.intervalHandle = null;
      }
      this.state.activeRlRecommendation = `Corridor completed — RL Adaptive saved ${this.state.timeSavedSec}s over Fixed-Time signals.`;
    }

    this.onTickBroadcast(this.state);
  }
}
