import React from 'react';
import { Sparkles } from "lucide-react";

const PredictionBubble = ({ onClick, isOpen }) => {
  return (
    <div 
      className={`fixed bottom-8 right-8 z-50 transition-all duration-500 transform ${isOpen ? 'scale-0' : 'scale-100'}`}
    >
      <button
        onClick={onClick}
        className="group relative flex items-center justify-center w-16 h-16 rounded-full bg-cyan-600 shadow-2xl shadow-cyan-300 hover:shadow-cyan-400 transition-all duration-300 hover:-translate-y-1 active:scale-95"
        title="AI Prediction Engine"
      >
        <div className="absolute inset-0 rounded-full bg-white/5 opacity-0 group-hover:opacity-100 transition-opacity"></div>
        
        {/* Pulsing Ring */}
        <div className="absolute inset-0 rounded-full border-2 border-cyan-400 animate-ping opacity-20 group-hover:opacity-40"></div>
        
        {/* Icon */}
        <Sparkles className="w-7 h-7 text-white relative transition-transform duration-500 group-hover:rotate-12" />

        {/* Tooltip-like Badge */}
        <div className="absolute -top-12 right-0 bg-slate-900 text-white text-[10px] font-black px-3 py-1.5 rounded-full opacity-0 group-hover:opacity-100 transition-all duration-300 translate-y-2 group-hover:translate-y-0 shadow-lg uppercase tracking-widest whitespace-nowrap border border-slate-700">
          Predictions
        </div>
      </button>
    </div>
  );
};

export default PredictionBubble;
