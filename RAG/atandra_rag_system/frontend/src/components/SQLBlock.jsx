import React, { useState } from "react";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { vscDarkPlus } from "react-syntax-highlighter/dist/esm/styles/prism";
import { Copy, Check, ChevronDown, ChevronUp, Database } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";

export default function SQLBlock({ sql }) {
  const [copied, setCopied] = useState(false);
  const [isExpanded, setIsExpanded] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(sql);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  if (!sql) return null;

  return (
    <div className="mt-4 mb-2 rounded-lg border border-slate-200 bg-white overflow-hidden shadow-sm">
      <div 
        className="flex items-center justify-between px-4 py-2 bg-slate-50 border-b border-slate-200 cursor-pointer hover:bg-cyan-50/50 transition group"
        onClick={() => setIsExpanded(!isExpanded)}
      >
        <div className="flex items-center gap-2 text-xs font-black text-slate-400 uppercase tracking-widest group-hover:text-cyan-600 transition-colors">
          <Database className="w-3.5 h-3.5" />
          Generated SQL
        </div>
        <div className="flex items-center gap-3">
          <button 
            onClick={(e) => { e.stopPropagation(); handleCopy(); }} 
            className="flex items-center gap-1.5 text-xs font-bold text-slate-400 hover:text-cyan-600 transition-colors"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? <span className="text-emerald-500">Copied!</span> : "Copy code"}
          </button>
          {isExpanded ? <ChevronUp className="w-4 h-4 text-slate-400 group-hover:text-cyan-600 transition-colors" /> : <ChevronDown className="w-4 h-4 text-slate-400 group-hover:text-cyan-600 transition-colors" />}
        </div>
      </div>
      
      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
          >
            <SyntaxHighlighter
              language="sql"
              style={vscDarkPlus}
              customStyle={{ margin: 0, padding: "1rem", borderRadius: "0 0 0.5rem 0.5rem", fontSize: "0.85rem" }}
            >
              {sql}
            </SyntaxHighlighter>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
