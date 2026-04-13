import React, { useState } from "react";
import { Plus, MessageSquare, PanelLeftClose, PanelLeft, Trash2, Pencil, Check, X } from "lucide-react";

export default function Sidebar({ isOpen, toggleSidebar, sessions, activeSessionId, isOnline, onSelectSession, onDeleteSession, onRenameSession, onNewChat }) {
  const [editingId, setEditingId] = useState(null);
  const [editTitle, setEditTitle] = useState("");

  if (!isOpen) {
    return (
      <button
        onClick={toggleSidebar}
        className="fixed top-3 left-3 z-50 p-2 rounded-md hover:bg-gray-100 text-gray-600 transition"
      >
        <PanelLeft className="w-5 h-5" />
      </button>
    );
  }

  return (
    <div className="flex flex-col w-72 h-screen bg-slate-50 border-r border-slate-200/60 transition-all relative overflow-hidden">
      <div className="p-4 border-b border-slate-100 bg-white/50 backdrop-blur-sm">
        <button 
          onClick={onNewChat}
          className="w-full flex gap-2.5 items-center justify-center text-[13px] font-black hover:bg-cyan-700 transition-all px-4 py-3 rounded-xl bg-cyan-600 text-white shadow-sm border border-cyan-600 uppercase tracking-widest"
        >
          <Plus className="w-3.5 h-3.5" strokeWidth={3} />
          New Chat
        </button>
      </div>
      
      <div className="flex-1 overflow-y-auto w-full custom-scrollbar py-4">
        <div className="px-5 mb-3">
          <span className="text-[10px] font-black uppercase tracking-[0.2em] text-slate-400 opacity-70">Recent Activity</span>
        </div>
        <ul className="space-y-1.5 px-3">
          {sessions.map((session) => (
            <li key={session.id} className="group relative">
              <button
                onClick={() => onSelectSession(session.id)}
                className={`w-full text-left flex items-center gap-3 px-3 py-2.5 pr-10 text-[13px] font-medium rounded-xl transition-all ${
                  activeSessionId === session.id 
                    ? "bg-white text-cyan-700 shadow-sm border border-slate-200/50 ring-4 ring-cyan-50/50" 
                    : "hover:bg-white text-slate-500 hover:text-slate-900 border border-transparent hover:border-slate-100 hover:shadow-sm"
                }`}
              >
                <div className={`shrink-0 w-8 h-8 rounded-lg flex items-center justify-center ${activeSessionId === session.id ? "bg-cyan-50" : "bg-slate-50"}`}>
                  <MessageSquare className={`w-4 h-4 ${activeSessionId === session.id ? "text-cyan-600" : "text-slate-300"}`} />
                </div>
                {editingId === session.id ? (
                  <input
                    autoFocus
                    className="flex-1 bg-slate-100 border-none outline-none text-[13px] py-1 px-2 rounded-md font-medium text-slate-900"
                    value={editTitle}
                    onChange={(e) => setEditTitle(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        onRenameSession(session.id, editTitle);
                        setEditingId(null);
                      } else if (e.key === "Escape") {
                        setEditingId(null);
                      }
                    }}
                    onClick={(e) => e.stopPropagation()}
                  />
                ) : (
                  <span className="truncate">{session.title}</span>
                )}
              </button>
              
              <div className="absolute right-2 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-100 transition-all flex items-center gap-1">
                {editingId === session.id ? (
                  <>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onRenameSession(session.id, editTitle);
                        setEditingId(null);
                      }}
                      className="p-1 hover:bg-emerald-50 rounded-md text-emerald-500 transition-colors"
                    >
                      <Check className="w-3.5 h-3.5" />
                    </button>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingId(null);
                      }}
                      className="p-1 hover:bg-slate-100 rounded-md text-slate-400 transition-colors"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </>
                ) : (
                  <>
                    <button 
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingId(session.id);
                        setEditTitle(session.title);
                      }}
                      className="p-1.5 hover:bg-slate-100 rounded-lg text-slate-300 hover:text-cyan-600 transition-colors"
                    >
                      <Pencil className="w-3.5 h-3.5" />
                    </button>
                    <button 
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteSession(session.id);
                      }}
                      className="p-1.5 hover:bg-rose-50 rounded-lg text-slate-300 hover:text-rose-600 transition-colors"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </>
                )}
              </div>
            </li>
          ))}
        </ul>
      </div>

      <div className="p-4 border-t border-slate-100 bg-white/50 space-y-3">
        <div className="flex items-center gap-3 px-3 py-2">
          <div className="relative flex h-2 w-2">
            <span className={`animate-ping absolute inline-flex h-full w-full rounded-full ${isOnline ? 'bg-emerald-400 opacity-75' : 'bg-rose-400 opacity-75'}`}></span>
            <span className={`relative inline-flex rounded-full h-2 w-2 ${isOnline ? 'bg-emerald-500' : 'bg-rose-500'}`}></span>
          </div>
          <span className="text-[10px] font-black uppercase tracking-[0.2em] text-slate-400">
            System {isOnline ? 'Online' : 'Offline'}
          </span>
        </div>
        
        <button
          onClick={toggleSidebar}
          className="flex items-center gap-2.5 text-xs font-bold text-slate-400 hover:text-cyan-600 transition-colors px-3 py-2 rounded-lg hover:bg-cyan-50 w-full"
        >
          <PanelLeftClose className="w-4 h-4" />
          Collapse Sidebar
        </button>
      </div>
    </div>
  );
}
