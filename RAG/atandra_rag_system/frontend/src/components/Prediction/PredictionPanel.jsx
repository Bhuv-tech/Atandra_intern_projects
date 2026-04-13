import React, { useState, useEffect } from 'react';
import { 
  X, 
  Send, 
  TrendingUp, 
  AlertCircle, 
  Info, 
  BarChart3, 
  Activity, 
  ChevronRight,
  ChevronDown,
  Loader2,
  Trophy,
  History,
  Terminal,
  Cpu
} from 'lucide-react';
import { 
  LineChart, 
  Line, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer, 
  AreaChart, 
  Area,
  BarChart,
  Bar,
  Cell
} from 'recharts';
import { api } from "../../services/api";

const PredictionPanel = ({ isOpen, onClose }) => {
  const [query, setQuery] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [isDebugOpen, setIsDebugOpen] = useState(false);
  const [metadata, setMetadata] = useState(null);

  // Fetch metadata on mount
  useEffect(() => {
    const fetchMetadata = async () => {
      try {
        const data = await api.getPredictionMetadata();
        setMetadata(data);
      } catch (err) {
        console.error("Failed to fetch prediction metadata", err);
      }
    };
    fetchMetadata();
  }, []);

  const handlePredict = async () => {
    if (!query.trim()) return;
    
    setIsLoading(true);
    setError(null);
    try {
      const org_id = localStorage.getItem('org_id') || 1;
      const branch_id = localStorage.getItem('branch_id') || null;

      const data = await api.queryPrediction(
        query, 
        parseInt(org_id), 
        branch_id ? parseInt(branch_id) : null
      );
      
      if (data.status === 'error') {
        setError(data.message);
      } else {
        setResult(data);
      }
    } catch (err) {
      setError("Unable to connect to the prediction engine. Please check if the backend is running.");
    } finally {
      setIsLoading(false);
    }
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-[60] flex justify-end">
      {/* Backdrop */}
      <div 
        className="absolute inset-0 bg-slate-900/40 backdrop-blur-sm transition-opacity duration-500 animate-in fade-in"
        onClick={onClose}
      ></div>

      {/* Panel */}
      <div className="relative w-full max-w-md bg-white h-full shadow-2xl flex flex-col animate-in slide-in-from-right duration-500 overflow-hidden">
        
        {/* Header */}
        <div className="p-4 border-b border-slate-100 flex items-center justify-between bg-white sticky top-0 z-10">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-cyan-50 flex items-center justify-center text-cyan-600 shadow-sm border border-cyan-100/50">
              <TrendingUp size={20} strokeWidth={2.5} />
            </div>
            <div>
              <h2 className="text-lg font-black text-slate-900 tracking-tight flex items-center gap-2">
                RAG <span className="text-cyan-600">Predict</span>
              </h2>
              <p className="text-[9px] text-slate-400 font-bold uppercase tracking-[0.2em]">Deterministic Models</p>
            </div>
          </div>
          <button 
            onClick={onClose}
            className="p-2.5 rounded-xl text-slate-400 hover:text-slate-600 hover:bg-slate-50 transition-all active:scale-90"
          >
            <X size={20} strokeWidth={2.5} />
          </button>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-y-auto custom-scrollbar p-5 space-y-6">
          
          {/* Input Area */}
          <div className="space-y-4">
            <label className="text-[11px] font-black text-slate-400 uppercase tracking-widest pl-1">Ask for a prediction</label>
            <div className="relative group">
              <textarea
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Predict next 30 days sales..."
                className="w-full min-h-[80px] p-4 pr-14 bg-slate-50 rounded-[1.5rem] border-2 border-transparent focus:border-cyan-500 focus:bg-white outline-none transition-all duration-300 text-sm text-slate-700 font-medium placeholder:text-slate-300 resize-none shadow-inner"
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handlePredict();
                  }
                }}
              />
              <button 
                onClick={handlePredict}
                disabled={isLoading || !query.trim()}
                className={`absolute bottom-4 right-4 p-3 rounded-xl transition-all duration-300 ${
                  query.trim() ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-200 translate-y-0 active:scale-90' : 'bg-slate-200 text-slate-400 translate-y-1'
                }`}
              >
                {isLoading ? <Loader2 className="animate-spin" size={18} /> : <Send size={18} strokeWidth={2.5} />}
              </button>
            </div>
          </div>

          {/* Results Area */}
          <div className="space-y-8">
            {error && (
              <div className="p-6 rounded-[2rem] bg-rose-50 border border-rose-100 flex items-start gap-4 animate-in zoom-in duration-300">
                <AlertCircle className="text-rose-500 shrink-0 mt-1" size={20} />
                <p className="text-sm font-bold text-rose-700 leading-relaxed">{error}</p>
              </div>
            )}

            {isLoading && !result && (
              <div className="flex flex-col items-center justify-center py-20 text-center animate-pulse">
                <div className="w-16 h-16 rounded-[1.5rem] bg-cyan-50 flex items-center justify-center text-cyan-600 mb-6">
                  <Activity size={32} className="animate-bounce" />
                </div>
                <h3 className="text-lg font-black text-slate-900 mb-2">Analyzing Historical Cycles</h3>
                <p className="text-sm font-medium text-slate-400">Performing statistical inference on regional clusters...</p>
              </div>
            )}

            {!isLoading && !result && !error && (
              <div className="py-12 px-8 rounded-[2.5rem] border-2 border-dashed border-slate-100 flex flex-col items-center text-center bg-slate-50/30">
                <div className="w-20 h-20 rounded-full bg-white shadow-sm flex items-center justify-center text-cyan-200 mb-8 border border-slate-50">
                  <BarChart3 size={40} />
                </div>
                <h3 className="text-lg font-black text-slate-800 mb-4">Ready for Analysis</h3>
                <p className="text-sm font-bold text-slate-400 leading-relaxed max-w-sm mb-8">
                  Ask for trend forecasts, conversion probabilities, or performance estimates across your branches.
                </p>
                

              </div>
            )}

            {result && !isLoading && (
              <div className="space-y-10 animate-in fade-in slide-in-from-bottom-5 duration-700 pb-12">
                
                {/* Visible Interpreted Query (Interpreted AS Card) */}
                <div className="p-4 rounded-[1.5rem] bg-cyan-50 border border-cyan-100 flex items-start gap-3">
                  <div className="w-8 h-8 rounded-lg bg-white shadow-sm flex items-center justify-center text-cyan-600 shrink-0 border border-cyan-50">
                    <Info size={16} strokeWidth={2.5} />
                  </div>
                  <div>
                    <span className="text-[10px] font-black text-cyan-400 uppercase tracking-widest block mb-1">System Interpretation</span>
                    <p className="text-sm font-bold text-slate-700 leading-relaxed italic">
                      "I understood this as: <span className="text-cyan-600 font-black">{result.interpreted_query}</span>"
                    </p>
                  </div>
                </div>

                {/* Confidence & Interpreter Summary */}
                <div className="flex flex-wrap gap-3">
                  <div className={`px-4 py-2 rounded-full text-[10px] font-black uppercase tracking-widest border flex items-center gap-2 ${
                    result.confidence_level === 'high' 
                      ? 'bg-emerald-50 text-emerald-700 border-emerald-100' 
                      : result.confidence_level === 'medium'
                        ? 'bg-amber-50 text-amber-700 border-amber-100'
                        : 'bg-orange-50 text-orange-700 border-orange-100'
                  }`}>
                    <Trophy size={14} />
                    {result.confidence_level === 'fallback' ? 'Tiered Fallback Estimate' : `${result.confidence_level} Confidence Prediction`}
                  </div>
                  <div className="px-4 py-2 rounded-full bg-slate-50 text-slate-500 border border-slate-100 text-[10px] font-black uppercase tracking-widest flex items-center gap-2">
                    <History size={14} />
                    {result.metadata?.data_count || 0} Records Analyzed
                  </div>
                </div>

                {/* Main Prediction Metric */}
                {result.task_type !== 'forecast' && result.predictions[0] && (
                  <div className="p-6 rounded-[2rem] bg-cyan-900 text-white shadow-xl shadow-cyan-100">
                    <label className="text-[9px] font-black text-cyan-300 uppercase tracking-[0.3em] block mb-2">
                      Primary Estimate
                    </label>
                    <div className="flex items-baseline gap-2">
                      <span className="text-4xl font-black italic tracking-tighter">
                        {typeof result.predictions[0].value === 'number' 
                          ? result.predictions[0].value.toLocaleString(undefined, { maximumFractionDigits: 1 })
                          : result.predictions[0].value}
                      </span>
                      {result.task_type === 'classification' && <span className="text-2xl font-black text-cyan-400 italic">%</span>}
                    </div>
                    <p className="mt-4 text-xs font-bold text-cyan-100 leading-relaxed max-w-sm italic">
                      "{result.explanation}"
                    </p>
                  </div>
                )}

                {/* Chart Area */}
                {result.predictions.length > 0 && result.task_type === 'forecast' && (
                  <div className="space-y-6">
                    <div className="flex items-center justify-between px-1">
                      <h3 className="text-[11px] font-black text-slate-900 flex items-center gap-2 uppercase tracking-wider">
                        <BarChart3 className="text-cyan-600" size={14} />
                        Projected Growth Trend
                      </h3>
                      <div className={`px-2.5 py-1 rounded-md text-[9px] font-black uppercase tracking-widest flex items-center gap-1 border ${
                        result.confidence_level === 'high' ? 'bg-emerald-50 text-emerald-600 border-emerald-100' :
                        result.confidence_level === 'medium' ? 'bg-amber-50 text-amber-600 border-amber-100' :
                        'bg-orange-50 text-orange-600 border-orange-100'
                      }`}>
                        <Trophy size={10} />
                        SCORE: {result.confidence_level}
                      </div>
                    </div>
                    <div className="h-[220px] w-full bg-white p-2 rounded-xl border border-slate-100 shadow-sm overflow-hidden">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={result.predictions}>
                          <defs>
                            <linearGradient id="colorVal" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor="#0891b2" stopOpacity={0.1}/>
                              <stop offset="95%" stopColor="#0891b2" stopOpacity={0}/>
                            </linearGradient>
                          </defs>
                          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                          <XAxis 
                            dataKey="date" 
                            fontSize={10} 
                            fontWeight={700}
                            tickFormatter={(v) => new Date(v).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}
                            axisLine={false}
                            tickLine={false}
                          />
                          <YAxis 
                            fontSize={10} 
                            fontWeight={700}
                            axisLine={false}
                            tickLine={false}
                            tickFormatter={(v) => v > 1000 ? (v/1000).toFixed(1) + 'k' : v}
                          />
                          <Tooltip 
                            contentStyle={{ borderRadius: '16px', border: 'none', boxShadow: '0 10px 15px -3px rgb(0 0 0 / 0.1)', fontWeight: 'bold' }}
                          />
                          <Area 
                            type="monotone" 
                            dataKey="value" 
                            stroke="#0891b2" 
                            strokeWidth={3}
                            fillOpacity={1} 
                            fill="url(#colorVal)" 
                            animationDuration={2000}
                          />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}

                {/* Explanation Card */}
                <div className="p-6 rounded-[2rem] bg-cyan-50/50 border border-cyan-100 relative overflow-hidden group">
                  <div className="absolute top-0 right-0 p-3 opacity-5 group-hover:opacity-10 transition-opacity">
                    <Activity size={32} className="text-cyan-900" />
                  </div>
                  
                  <div className="flex items-center gap-2 mb-4">
                    <div className="w-8 h-8 rounded-xl bg-cyan-600 text-white flex items-center justify-center shadow-md shadow-cyan-100">
                      <Trophy size={16} />
                    </div>
                    <span className="text-[10px] font-black text-cyan-900 uppercase tracking-[0.2em]">Analytical Reasoning</span>
                  </div>
                  
                  <p className="text-sm font-bold text-slate-700 leading-relaxed italic relative z-10">
                    "{result.explanation}"
                  </p>
                  
                  {result.confidence_level === 'fallback' && (
                    <div className="mt-8 pt-6 border-t border-cyan-200 flex items-start gap-4 animate-in slide-in-from-top-2 duration-500">
                      <div className="w-8 h-8 rounded-full bg-amber-100 flex items-center justify-center text-amber-600 shrink-0">
                        <AlertCircle size={16} />
                      </div>
                      <div>
                        <span className="text-[10px] font-black text-amber-700 block mb-1 uppercase tracking-widest">Regional Fallback Active</span>
                        <p className="text-xs font-bold text-slate-400 italic">
                          Branch-specific historical volume was insufficient (&lt; 20 records). Predictions were derived from the parent region cluster to maintain statistical relevance.
                        </p>
                      </div>
                    </div>
                  )}
                </div>

                {/* Developer Diagnostic Section */}
                <div className="border border-slate-100 rounded-[2rem] overflow-hidden bg-slate-50/50">
                  <button 
                    onClick={() => setIsDebugOpen(!isDebugOpen)}
                    className="w-full p-6 flex items-center justify-between hover:bg-slate-100 transition-all group"
                  >
                    <div className="flex items-center gap-3">
                      <div className="w-8 h-8 rounded-lg bg-cyan-600 text-white flex items-center justify-center">
                        <Terminal size={16} />
                      </div>
                      <span className="text-xs font-black uppercase tracking-widest text-slate-600">Developer Diagnostics</span>
                    </div>
                    {isDebugOpen ? <ChevronDown size={20} className="text-slate-400" /> : <ChevronRight size={20} className="text-slate-400" />}
                  </button>
                  
                  {isDebugOpen && (
                    <div className="p-6 pt-0 space-y-6 animate-in slide-in-from-top-2 duration-300">
                      <div className="grid grid-cols-2 gap-4">
                        <div className="p-4 rounded-2xl bg-white border border-slate-100 space-y-1">
                          <span className="text-[9px] font-bold text-slate-400 uppercase">Confidence Level</span>
                          <div className="text-sm font-black text-slate-900 flex items-center gap-2">
                             <div className={`w-2 h-2 rounded-full ${result.confidence_level === 'high' ? 'bg-emerald-500' : 'bg-amber-500'}`}></div>
                             {result.confidence_level.toUpperCase()}
                          </div>
                        </div>
                        <div className="p-4 rounded-2xl bg-white border border-slate-100 space-y-1">
                          <span className="text-[9px] font-bold text-slate-400 uppercase">Sufficiency Score</span>
                          <div className="text-sm font-black text-slate-900">{result.metadata?.sufficiency_score || result.metadata?.data_count || 0} Records</div>
                        </div>
                      </div>

                      <div className="p-4 rounded-2xl bg-white border border-slate-100 space-y-3">
                        <span className="text-[9px] font-bold text-slate-400 uppercase flex items-center gap-2">
                          <Cpu size={12} />
                          Active Model Pipeline
                        </span>
                        <div className="p-3 rounded-xl bg-cyan-900 text-cyan-400 font-mono text-[11px] break-all leading-relaxed">
                          {result.metadata?.model_name || "Baseline Statistical Inference"}
                        </div>
                      </div>

                      <div className="space-y-3">
                        <span className="text-[9px] font-bold text-slate-400 uppercase">Interpreted Intent Parameters</span>
                        <div className="grid grid-cols-2 gap-2">
                          {Object.entries(result.metadata?.parsed_params || {}).map(([key, val]) => (
                            val && typeof val !== 'object' && (
                              <div key={key} className="flex items-center justify-between p-3 rounded-xl bg-white border border-slate-100">
                                <span className="text-[9px] font-bold text-slate-400 uppercase">{key.replace('_', ' ')}</span>
                                <span className="text-[9px] font-black text-slate-900 uppercase italic tracking-wider">{String(val)}</span>
                              </div>
                            )
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                </div>

              </div>
            )}
          </div>

        </div>

        {/* Footer */}
        <div className="p-6 bg-slate-50 border-t border-slate-100 flex items-center justify-center gap-2">
          <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></div>
          <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest italic">Core Engine Linked &bull; Real-time Inference</span>
        </div>

      </div>
    </div>
  );
};

export default PredictionPanel;
