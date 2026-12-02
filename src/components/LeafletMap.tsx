import { useEffect, useRef } from 'react';
import L from 'leaflet';
import type { RoadNode, RoadSegment, RouteComparisonResult, SimState } from '../types/ems.ts';

interface LeafletMapProps {
  nodes: RoadNode[];
  segments: RoadSegment[];
  routeComparison?: RouteComparisonResult | null;
  simState?: SimState | null;
  mode: 'network' | 'routes' | 'simulation';
  heightClass?: string;
}

function congestionColor(idx = 0.4): string {
  if (idx >= 0.78) return '#DC2626';
  if (idx >= 0.56) return '#D97706';
  if (idx >= 0.34) return '#06B6D4';
  return '#16A34A';
}

export function LeafletMap({
  nodes,
  segments,
  routeComparison,
  simState,
  mode,
  heightClass = 'h-[430px]',
}: LeafletMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerGroupRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = L.map(containerRef.current, {
      center: [37.772, -122.428],
      zoom: 13,
      zoomControl: true,
      attributionControl: true,
    });

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      className: 'leaflet-dark-tiles',
      maxZoom: 19,
    }).addTo(map);

    const group = L.layerGroup().addTo(map);
    mapRef.current = map;
    layerGroupRef.current = group;

    return () => {
      map.remove();
      mapRef.current = null;
      layerGroupRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    const group = layerGroupRef.current;
    if (!map || !group) return;

    group.clearLayers();
    const nodeMap = new Map(nodes.map((n) => [n.id, n]));

    // Draw base urban road segments weighted by congestion / risk
    for (const seg of segments) {
      const from = nodeMap.get(seg.from);
      const to = nodeMap.get(seg.to);
      if (!from || !to) continue;

      const color = congestionColor(seg.congestionIndex ?? seg.baseTrafficDensity);
      const line = L.polyline(
        [
          [from.lat, from.lng],
          [to.lat, to.lng],
        ],
        {
          color: mode === 'network' ? color : '#334155',
          weight: mode === 'network' ? 5 : 2.5,
          opacity: mode === 'network' ? 0.85 : 0.45,
        },
      );
      line.bindPopup(
        `<div style="font-size:12px;line-height:1.45">
          <strong>${seg.name}</strong><br/>
          Distance: ${seg.distanceKm} km · Signals: ${seg.signalCount}<br/>
          Congestion: ${seg.predictedCongestion || 'Nominal'} (${Math.round((seg.congestionIndex ?? seg.baseTrafficDensity) * 100)}%)<br/>
          Accident Risk Score: ${seg.accidentRiskScore ?? 15}%
        </div>`,
      );
      line.addTo(group);
    }

    // Mode: Route Comparison (Shortest vs Fastest ML)
    if (mode === 'routes' && routeComparison) {
      if (routeComparison.shortestRoute.coordinates.length >= 2) {
        L.polyline(routeComparison.shortestRoute.coordinates, {
          color: '#F59E0B',
          weight: 5,
          dashArray: '8 6',
          opacity: 0.88,
        })
          .bindPopup(
            `<strong>Shortest Geometric Route</strong><br/>${routeComparison.shortestRoute.totalDistanceKm} km · ${routeComparison.shortestRoute.estimatedMinutes} min`,
          )
          .addTo(group);
      }
      if (routeComparison.fastestMlRoute.coordinates.length >= 2) {
        L.polyline(routeComparison.fastestMlRoute.coordinates, {
          color: '#06B6D4',
          weight: 6,
          opacity: 0.95,
        })
          .bindPopup(
            `<strong>Fastest ML-Predicted Route</strong><br/>${routeComparison.fastestMlRoute.totalDistanceKm} km · ${routeComparison.fastestMlRoute.estimatedMinutes} min`,
          )
          .addTo(group);
      }
    }

    // Mode: Live RL Simulation Corridor
    if (mode === 'simulation' && simState) {
      if (simState.routeCoordinates.length >= 2) {
        L.polyline(simState.routeCoordinates, {
          color: '#06B6D4',
          weight: 5,
          opacity: 0.78,
        }).addTo(group);
      }

      for (const ix of simState.intersections) {
        const isGreen = ix.adaptiveSignalPhase === 'GREEN_CORRIDOR';
        const marker = L.circleMarker([ix.lat, ix.lng], {
          radius: ix.preempted ? 9 : 6,
          color: ix.preempted ? '#06B6D4' : '#0F172A',
          weight: 2,
          fillColor: isGreen ? '#16A34A' : '#DC2626',
          fillOpacity: 0.95,
        });
        marker.bindPopup(
          `<div style="font-size:12px">
            <strong>${ix.name}</strong><br/>
            Adaptive Signal: ${ix.adaptiveSignalPhase}<br/>
            Fixed Signal: ${ix.fixedSignalPhase}<br/>
            RL Action: ${ix.rlActionLabel}<br/>
            Queue (Adaptive / Fixed): ${ix.queueVehiclesAdaptive} / ${ix.queueVehiclesFixed}
          </div>`,
        );
        marker.addTo(group);
      }

      // Fixed-time ambulance ghost marker (Amber)
      L.circleMarker([simState.fixedLat, simState.fixedLng], {
        radius: 8,
        color: '#FEF3C7',
        weight: 2,
        fillColor: '#D97706',
        fillOpacity: 0.95,
      })
        .bindPopup(
          `<strong>Baseline Ambulance (Fixed Signals)</strong><br/>Progress: ${simState.ambulanceFixedProgressKm.toFixed(2)} / ${simState.totalDistanceKm} km<br/>Wait Delay: ${simState.fixedWaitSec}s`,
        )
        .addTo(group);

      // Adaptive RL ambulance marker (Cyan)
      L.circleMarker([simState.adaptiveLat, simState.adaptiveLng], {
        radius: 10,
        color: '#ECFEFF',
        weight: 2.5,
        fillColor: '#06B6D4',
        fillOpacity: 1,
      })
        .bindPopup(
          `<strong>Adaptive RL Ambulance</strong><br/>Progress: ${simState.ambulanceAdaptiveProgressKm.toFixed(2)} / ${simState.totalDistanceKm} km<br/>Wait Delay: ${simState.adaptiveWaitSec}s`,
        )
        .addTo(group);
    } else {
      // Draw standard intersection & hospital nodes
      for (const node of nodes) {
        const marker = L.circleMarker([node.lat, node.lng], {
          radius: node.isHospital ? 8 : 4.5,
          color: node.isHospital ? '#ECFEFF' : '#94A3B8',
          weight: node.isHospital ? 2 : 1,
          fillColor: node.isHospital ? '#06B6D4' : '#1E293B',
          fillOpacity: 0.95,
        });
        marker.bindPopup(
          `<div style="font-size:12px">
            <strong>${node.name}</strong><br/>
            ${node.isHospital ? 'Receiving Trauma / Medical Center' : 'Signalized Urban Junction'}<br/>
            Coords: ${node.lat.toFixed(4)}, ${node.lng.toFixed(4)}
          </div>`,
        );
        marker.addTo(group);
      }
    }
  }, [nodes, segments, routeComparison, simState, mode]);

  return (
    <div className="relative w-full overflow-hidden rounded-lg border border-slate-800 bg-[#07090E]">
      <div ref={containerRef} className={`w-full ${heightClass}`} />
      <div className="pointer-events-none absolute bottom-3 left-3 z-[400] flex flex-wrap items-center gap-4 rounded border border-slate-800 bg-[#0B0E17]/90 px-3 py-1.5 text-[11px] text-slate-300 backdrop-blur-sm">
        {mode === 'network' && (
          <>
            <span className="flex items-center gap-1.5"><span className="inline-block h-2 w-3 bg-emerald-500" /> Low</span>
            <span className="flex items-center gap-1.5"><span className="inline-block h-2 w-3 bg-cyan-500" /> Moderate</span>
            <span className="flex items-center gap-1.5"><span className="inline-block h-2 w-3 bg-amber-500" /> High</span>
            <span className="flex items-center gap-1.5"><span className="inline-block h-2 w-3 bg-red-600" /> Severe</span>
          </>
        )}
        {mode === 'routes' && (
          <>
            <span className="flex items-center gap-1.5"><span className="inline-block h-2 w-4 bg-cyan-500" /> Fastest ML Route</span>
            <span className="flex items-center gap-1.5"><span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-amber-500" /> Shortest Distance</span>
          </>
        )}
        {mode === 'simulation' && (
          <>
            <span className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-full bg-cyan-500" /> RL Adaptive Unit</span>
            <span className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-full bg-amber-500" /> Fixed-Cycle Baseline</span>
            <span className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-full bg-emerald-500" /> Green Preempted</span>
          </>
        )}
      </div>
    </div>
  );
}
