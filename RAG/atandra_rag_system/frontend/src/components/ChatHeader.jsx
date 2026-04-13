import { Activity } from "lucide-react";

export default function ChatHeader({ modelName = "gemini-2.5-flash", tokenUsage = 0 }) {
  const TOKEN_LIMIT = 1000000;
  const usagePercentage = Math.min((tokenUsage / TOKEN_LIMIT) * 100, 100);

  // Helper to format large numbers (e.g. 1.2k)
  const formatTokens = (num) => {
    if (num >= 1000) return (num / 1000).toFixed(1) + "k";
    return num;
  };

  return (
    <div className="sticky top-0 z-10 w-full h-14 bg-white/80 backdrop-blur-md border-b border-gpt-border flex items-center justify-between px-4 lg:px-8">
      <div className="flex items-center gap-3 text-sm font-medium text-gpt-text">
        <div className="w-8 h-8 rounded-lg bg-cyan-600 flex items-center justify-center text-white shadow-sm">
          <Activity className="w-4 h-4" />
        </div>
        <div className="flex flex-col -gap-1">
          <span className="font-bold tracking-tight text-slate-800">Chatbot</span>
          <span className="text-[10px] text-cyan-600 uppercase tracking-wider font-extrabold opacity-70">AI Assistant</span>
        </div>
      </div>
      
      <div className="flex items-center gap-6">
        <div className="hidden md:flex flex-col items-end gap-1">
          <div className="flex items-center gap-2 px-1">
            <span className="text-[10px] font-black uppercase tracking-widest text-slate-400">Token Fuel</span>
            <span className="text-[10px] font-black text-cyan-600/80 bg-cyan-50 px-1.5 py-0.5 rounded border border-cyan-100/50">
              {formatTokens(tokenUsage)} / {formatTokens(TOKEN_LIMIT)}
            </span>
          </div>
          <div className="w-48 h-2 bg-slate-100 rounded-full overflow-hidden border border-slate-200/50 shadow-inner">
            <div 
              className="h-full bg-gradient-to-r from-cyan-500 to-cyan-700 transition-all duration-700 ease-out rounded-full"
              style={{ width: `${usagePercentage}%` }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
