import React, { useState } from "react";
import { Edit2, Trash2, Check, X, User } from "lucide-react";

export default function MessageBubble({ message, onEdit, onDelete }) {
  const isUser = message.role === "user";
  const [isEditing, setIsEditing] = useState(false);
  const [editContent, setEditContent] = useState(message.content);

  const handleSave = () => {
    if (editContent.trim() && editContent !== message.content) {
      onEdit(editContent);
    }
    setIsEditing(false);
  };

  const handleCancel = () => {
    setEditContent(message.content);
    setIsEditing(false);
  };

  if (!isUser) return null; // MessageBubble is specifically handled for User messages in App.jsx loop

  return (
    <div className="w-full flex justify-end mb-6 group animate-in fade-in slide-in-from-right-4 duration-500">
      <div className="flex flex-col items-end max-w-[85%] md:max-w-[75%] gap-2">
        
        <div className="flex gap-3 items-start">
          <div 
            className={`px-5 py-3.5 rounded-2xl shadow-sm border ${
              isEditing 
                ? "bg-white border-cyan-200 ring-2 ring-cyan-100 w-full min-w-[300px]" 
                : "bg-cyan-600 text-white border-cyan-500"
            }`}
          >
            {isEditing ? (
              <div className="flex flex-col gap-3">
                <textarea
                  value={editContent}
                  onChange={(e) => setEditContent(e.target.value)}
                  className="w-full bg-transparent border-none focus:ring-0 text-slate-800 text-[15px] resize-none min-h-[80px] p-0"
                  autoFocus
                />
                <div className="flex justify-end gap-2 pt-2 border-t border-slate-100">
                  <button 
                    onClick={handleCancel}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-bold text-slate-500 hover:bg-slate-100 transition-colors"
                  >
                    <X className="w-3.5 h-3.5" /> Cancel
                  </button>
                  <button 
                    onClick={handleSave}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-bold bg-cyan-600 text-white hover:bg-cyan-700 shadow-md shadow-cyan-100 transition-colors"
                  >
                    <Check className="w-3.5 h-3.5" /> Save & Re-run
                  </button>
                </div>
              </div>
            ) : (
              <div className="whitespace-pre-wrap leading-relaxed text-[15px] font-medium">
                {message.content}
              </div>
            )}
          </div>

          <div className="flex-shrink-0 mt-1">
            <div className="w-9 h-9 rounded-xl bg-cyan-50 flex items-center justify-center text-cyan-600 border border-cyan-100">
              <User className="w-5 h-5" />
            </div>
          </div>
        </div>

        {/* Actions Overlay (Visible on hover below bubble) */}
        {!isEditing && (
          <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity -translate-y-2 group-hover:translate-y-0 duration-300 pr-12">
            <button 
              onClick={() => setIsEditing(true)}
              className="p-1.5 rounded-lg text-slate-400 hover:text-cyan-600 hover:bg-cyan-50 transition-colors"
              title="Edit message"
            >
              <Edit2 className="w-3.5 h-3.5" />
            </button>
            <button 
              onClick={onDelete}
              className="p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50 transition-colors"
              title="Delete message"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
