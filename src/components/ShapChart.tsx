import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { ShapContribution } from '../types/ems.ts';

interface ShapChartProps {
  contributions: ShapContribution[];
  title?: string;
  subtitle?: string;
}

export function ShapChart({
  contributions,
  title = 'Local SHAP Feature Attribution',
  subtitle = 'Additive contribution pushing prediction above or below baseline expectation',
}: ShapChartProps) {
  const data = contributions.slice(0, 8).map((c) => ({
    name: c.label,
    shap: c.shapValue,
    featureValue: c.featureValue,
    direction: c.direction,
  }));

  return (
    <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
          <p className="text-xs text-slate-400">{subtitle}</p>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 bg-rose-500" /> Increases Risk / Load
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 bg-cyan-500" /> Decreases Risk / Load
          </span>
        </div>
      </div>

      <div className="h-60 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
            <XAxis
              type="number"
              tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }}
              stroke="#1E293B"
            />
            <YAxis
              type="category"
              dataKey="name"
              width={165}
              tick={{ fill: '#CBD5E1', fontSize: 11 }}
              stroke="#1E293B"
            />
            <ReferenceLine x={0} stroke="#475569" strokeDasharray="3 3" />
            <Tooltip
              contentStyle={{
                backgroundColor: '#0B0E17',
                borderColor: '#1E293B',
                borderRadius: 6,
                fontSize: 12,
                color: '#F1F5F9',
              }}
              formatter={(value: unknown, _name: unknown, props: { payload?: { featureValue?: string | number } }) => [
                `${Number(value) >= 0 ? '+' : ''}${Number(value).toFixed(4)} (val: ${props?.payload?.featureValue ?? '-'})`,
                'SHAP Impact',
              ]}
            />
            <Bar dataKey="shap" radius={[0, 3, 3, 0]}>
              {data.map((entry, idx) => (
                <Cell key={`shap-${idx}`} fill={entry.shap >= 0 ? '#F43F5E' : '#06B6D4'} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
