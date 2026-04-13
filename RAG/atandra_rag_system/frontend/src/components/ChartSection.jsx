import React from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer,
  PieChart, Pie, Cell, LineChart, Line, Legend, AreaChart, Area
} from "recharts";

const COLORS = ['#10a37f', '#3b82f6', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899', '#06b6d4'];
const GRADIENTS = [
  { id: 'colorUv', stop1: '#10a37f', stop2: '#059669' },
  { id: 'colorPv', stop1: '#3b82f6', stop2: '#2563eb' }
];

export default function ChartSection({ type, data, title }) {
  if (!data || data.length === 0) return null;

  const cols = Object.keys(data[0]);
  if (cols.length < 2) return null;

  const xAxisCol = cols[0];
  const yAxisCols = cols.slice(1); // Support multiple series

  const CustomTooltip = ({ active, payload, label }) => {
    if (active && payload && payload.length) {
      return (
        <div className="bg-white p-3 border border-gray-100 rounded-lg shadow-xl ring-1 ring-black/5">
          <p className="text-xs font-bold text-gray-900 mb-2">{label}</p>
          {payload.map((entry, index) => (
            <div key={index} className="flex items-center gap-3 py-0.5">
              <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: entry.color }} />
              <span className="text-[11px] font-medium text-gray-500 uppercase tracking-tight">{entry.name}:</span>
              <span className="text-[11px] font-bold text-gray-900">
                {typeof entry.value === 'number' ? entry.value.toLocaleString() : entry.value}
              </span>
            </div>
          ))}
        </div>
      );
    }
    return null;
  };

  const renderChart = () => {
    // Auto-switch to horizontal if many items on X axis
    const isHorizontal = type === "bar_chart_horizontal" || (type === "bar_chart" && data.length > 5);

    switch (type) {
      case "pie_chart":
        return (
          <ResponsiveContainer width="100%" height={320}>
            <PieChart>
              <Pie
                data={data}
                cx="50%"
                cy="50%"
                innerRadius={60}
                outerRadius={100}
                paddingAngle={4}
                dataKey={yAxisCols[0]}
                nameKey={xAxisCol}
                stroke="none"
              >
                {data.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} className="hover:opacity-80 transition-opacity" />
                ))}
              </Pie>
              <RechartsTooltip content={<CustomTooltip />} />
              <Legend verticalAlign="bottom" height={36} iconType="circle" wrapperStyle={{fontSize: '11px', fontWeight: 600, textTransform: 'uppercase'}}/>
            </PieChart>
          </ResponsiveContainer>
        );
      case "line_chart":
        return (
          <ResponsiveContainer width="100%" height={320}>
            <LineChart data={data} margin={{ top: 20, right: 30, left: 10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f3f4f6" />
              <XAxis dataKey={xAxisCol} tick={{ fill: '#9ca3af', fontSize: 10, fontWeight: 600 }} axisLine={false} tickLine={false} dy={10} />
              <YAxis tick={{ fill: '#9ca3af', fontSize: 10, fontWeight: 600 }} axisLine={false} tickLine={false} />
              <RechartsTooltip content={<CustomTooltip />} cursor={{ stroke: '#e5e7eb', strokeWidth: 1 }} />
              <Legend verticalAlign="top" align="right" iconType="circle" wrapperStyle={{fontSize: '10px', fontWeight: 700, textTransform: 'uppercase', marginBottom: '20px'}}/>
              {yAxisCols.map((col, i) => (
                <Line 
                  key={col}
                  type="monotone" 
                  dataKey={col} 
                  stroke={COLORS[i % COLORS.length]} 
                  strokeWidth={3} 
                  dot={{ r: 4, fill: COLORS[i % COLORS.length], strokeWidth: 2, stroke: '#fff' }} 
                  activeDot={{ r: 6, strokeWidth: 0 }} 
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        );
      case "bar_chart":
      case "bar_chart_horizontal":
      default:
        return (
          <ResponsiveContainer width="100%" height={isHorizontal ? Math.max(320, data.length * 40) : 320}>
            <BarChart 
              data={data} 
              layout={isHorizontal ? "vertical" : "horizontal"}
              margin={{ top: 20, right: 35, left: isHorizontal ? 40 : 10, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" vertical={isHorizontal} horizontal={!isHorizontal} stroke="#f3f4f6" />
              {isHorizontal ? (
                <>
                  <XAxis type="number" tick={{ fill: '#9ca3af', fontSize: 10, fontWeight: 600 }} axisLine={false} tickLine={false} />
                  <YAxis dataKey={xAxisCol} type="category" tick={{ fill: '#4b5563', fontSize: 10, fontWeight: 700 }} axisLine={false} tickLine={false} width={80} />
                </>
              ) : (
                <>
                  <XAxis dataKey={xAxisCol} tick={{ fill: '#4b5563', fontSize: 10, fontWeight: 700 }} axisLine={false} tickLine={false} dy={10} />
                  <YAxis tick={{ fill: '#9ca3af', fontSize: 10, fontWeight: 600 }} axisLine={false} tickLine={false} />
                </>
              )}
              <RechartsTooltip content={<CustomTooltip />} cursor={{fill: '#f9fafb'}} />
              <Legend verticalAlign="top" align="right" iconType="circle" wrapperStyle={{fontSize: '10px', fontWeight: 700, textTransform: 'uppercase', marginBottom: '20px'}}/>
              {yAxisCols.map((col, i) => (
                <Bar 
                  key={col}
                  dataKey={col} 
                  fill={COLORS[i % COLORS.length]} 
                  radius={isHorizontal ? [0, 4, 4, 0] : [4, 4, 0, 0]} 
                  barSize={isHorizontal ? 20 : 30}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        );
    }
  };

  return (
    <div className="mt-6 border border-gray-200 rounded-2xl p-6 bg-white shadow-sm ring-1 ring-black/5">
      {title && (
        <h3 className="text-xs font-black text-gray-400 uppercase tracking-[0.2em] mb-8 text-center">
          {title}
        </h3>
      )}
      {renderChart()}
    </div>
  );
}
