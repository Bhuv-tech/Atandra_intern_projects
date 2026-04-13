import React from "react";
import ResultTable from "./ResultTable";
import ChartSection from "./ChartSection";
import ReactMarkdown from "react-markdown";
import { Sparkles, Table as TableIcon, BarChart3, Info, TrendingUp, TrendingDown, Minus, Zap } from "lucide-react";
import SQLBlock from "./SQLBlock";

export default function AssistantResponseCard({ message }) {
  const { content, sql, tableData, chartData, metricData, usage } = message;

  return (
    <div className="w-full flex justify-start mb-8 group animate-in fade-in slide-in-from-left-4 duration-500">
      <div className="flex gap-4 max-w-[100%] md:max-w-[90%] lg:max-w-[85%]">
        {/* Assistant Avatar */}
        <div className="flex-shrink-0 mt-1">
          <div className="w-9 h-9 rounded-xl bg-cyan-600 flex items-center justify-center shadow-lg">
            <Sparkles className="w-5 h-5 text-white" />
          </div>
        </div>

        <div className="flex-1 min-w-0">
          {/* Answer / Summary Segment */}
          {content && (
            <div className="prose prose-slate max-w-none text-slate-700 mb-6 leading-relaxed font-medium bg-white/40 p-4 rounded-2xl border border-slate-100 shadow-sm">
              <ReactMarkdown 
                components={{
                  strong: ({node, ...props}) => <span className="font-bold text-cyan-700 bg-cyan-50 px-1 rounded" {...props} />
                }}
              >
                {content}
              </ReactMarkdown>
            </div>
          )}

          {/* Database & Insights Section */}
          <div className="flex flex-col gap-4">
            {/* SQL Block */}
            {sql && <SQLBlock sql={sql} />}

            {/* Metric Card */}
            {metricData && (
              <div className="p-6 bg-white border border-slate-100 rounded-3xl shadow-sm max-w-sm flex flex-col items-center justify-center hover:shadow-md transition-all duration-300 relative overflow-hidden group/metric">
                <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-transparent via-cyan-500 to-transparent opacity-0 group-hover/metric:opacity-100 transition-opacity" />
                
                <div className="flex items-center gap-2 text-[10px] font-black text-slate-400 uppercase tracking-widest mb-3">
                  <Info className="w-3 h-3" />
                  Key Performance Indicator
                </div>
                
                <div className="text-xs font-bold text-slate-500 uppercase tracking-wider mb-2 text-center">
                  {metricData.label}
                </div>
                
                <div className="flex items-baseline gap-3">
                  <div className="text-5xl font-black text-slate-900 tracking-tighter">
                    {(() => {
                      const val = metricData.value;
                      if (typeof val === 'number') {
                        return Number.isInteger(val) ? val : val.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
                      }
                      if (typeof val === 'string') {
                        const num = parseFloat(val);
                        return isNaN(num) ? val : num.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
                      }
                      if (typeof val === 'object' && val !== null) {
                        return JSON.stringify(val);
                      }
                      return val;
                    })()}
                  </div>
                  
                  {metricData.trend && (
                    <div className={`flex items-center gap-1 px-2 py-1 rounded-full text-[10px] font-black border ${
                      metricData.trend.direction === 'up' 
                        ? 'bg-emerald-50 text-emerald-600 border-emerald-100' 
                        : metricData.trend.direction === 'down'
                        ? 'bg-rose-50 text-rose-600 border-rose-100'
                        : 'bg-slate-50 text-slate-600 border-slate-100'
                    }`}>
                      {metricData.trend.direction === 'up' && <TrendingUp className="w-3 h-3" />}
                      {metricData.trend.direction === 'down' && <TrendingDown className="w-3 h-3" />}
                      {metricData.trend.direction === 'flat' && <Minus className="w-3 h-3" />}
                      {metricData.trend.value}
                    </div>
                  )}
                </div>
                
                {metricData.trend?.label && (
                  <div className="mt-2 text-[10px] font-medium text-slate-400 italic">
                    {metricData.trend.label}
                  </div>
                )}
              </div>
            )}

            {tableData && (
              <div className="space-y-2">
                <div className="flex items-center gap-2 text-xs font-bold text-slate-500 uppercase tracking-widest px-1">
                  <TableIcon className="w-3.5 h-3.5" />
                  Data Results
                </div>
                <ResultTable data={tableData} />
              </div>
            )}

            {chartData?.type && chartData?.data && (
              <div className="space-y-2">
                <div className="flex items-center gap-2 text-xs font-bold text-slate-500 uppercase tracking-widest px-1">
                  <BarChart3 className="w-3.5 h-3.5" />
                  Visual Insight
                </div>
                <ChartSection type={chartData.type} data={chartData.data} title={chartData.title} />
              </div>
            )}

            {/* Analyst Insights Section */}
            {message.insights && message.insights.length > 0 && (
              <div className="mt-4 p-5 bg-gradient-to-br from-indigo-50/50 to-cyan-50/50 border border-indigo-100/50 rounded-3xl shadow-sm animate-in fade-in slide-in-from-bottom-2">
                <div className="flex items-center gap-2 text-[10px] font-black text-indigo-700 uppercase tracking-[0.2em] mb-4">
                  <Sparkles className="w-4 h-4" />
                  Analyst Perspectives
                </div>
                <ul className="space-y-3">
                  {message.insights.map((insight, idx) => (
                    <li key={idx} className="flex gap-3 text-xs text-slate-700 font-medium leading-relaxed">
                      <div className="w-1.5 h-1.5 rounded-full bg-indigo-400 mt-1.5 flex-shrink-0" />
                      {insight}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* AI Forecast / Predictive Engine Section */}
            {message.prediction && (
              <div className="mt-4 relative group/forecast overflow-hidden">
                <div className="absolute inset-0 bg-gradient-to-br from-indigo-500/10 via-purple-500/10 to-pink-500/10 rounded-3xl blur-xl group-hover/forecast:blur-2xl transition-all duration-700" />
                <div className="relative p-6 bg-white/60 backdrop-blur-xl border border-white/40 rounded-3xl shadow-xl animate-in fade-in slide-in-from-bottom-4">
                  <div className="flex items-center justify-between mb-4">
                    <div className="flex items-center gap-2 text-[10px] font-black text-indigo-600 uppercase tracking-[0.25em]">
                      <Zap className="w-4 h-4 fill-indigo-600" />
                      Predictive Forecast
                    </div>
                    <div className="px-2 py-0.5 rounded-md bg-indigo-600 text-[10px] font-bold text-white uppercase tracking-wider">
                      AI Engine v2.0
                    </div>
                  </div>
                  
                  <div className="text-sm text-slate-800 leading-relaxed font-semibold italic">
                    "{typeof message.prediction === 'object' ? JSON.stringify(message.prediction) : message.prediction}"
                  </div>
                  
                  <div className="mt-4 pt-4 border-t border-indigo-100/30 flex items-center justify-between">
                    <div className="flex gap-1">
                      {[1,2,3].map(i => <div key={i} className="w-1 h-1 rounded-full bg-indigo-200" />)}
                    </div>
                    <div className="text-[10px] text-indigo-400 font-bold uppercase tracking-widest">
                      Extrapolated from Trajectory
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
