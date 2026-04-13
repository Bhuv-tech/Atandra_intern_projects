import React, { useState, useRef, useEffect } from "react";
import { SendHorizontal } from "lucide-react";

export default function ChatInput({ onSendMessage, isLoading }) {
  const [text, setText] = useState("");
  const textareaRef = useRef(null);

  const resizeTextarea = () => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 200)}px`;
    }
  };

  useEffect(() => {
    resizeTextarea();
  }, [text]);

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (text.trim() && !isLoading) {
        onSendMessage(text);
        setText("");
      }
    }
  };

  const handleSend = () => {
    if (text.trim() && !isLoading) {
      onSendMessage(text);
      setText("");
    }
  };

  return (
    <div className="relative w-full max-w-3xl mx-auto px-4 pb-6 pt-2">
      <div className="relative flex items-end w-full border border-gpt-border bg-white rounded-xl shadow-[0_0_15px_rgba(0,0,0,0.05)] focus-within:ring-1 focus-within:ring-cyan-300 transition-all overflow-hidden lg:pl-4 pl-2">
        <textarea
          ref={textareaRef}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask your data question... (Shift+Enter for new line)"
          className="w-full max-h-[200px] resize-none bg-transparent py-4 text-gpt-text placeholder:text-gray-400 focus:outline-none"
          rows={1}
          disabled={isLoading}
        />
        <button
          onClick={handleSend}
          disabled={!text.trim() || isLoading}
          className={`shrink-0 p-2 m-2 rounded-lg transition-colors ${
            !text.trim() || isLoading
              ? "bg-gray-100 text-gray-400 cursor-not-allowed"
              : "bg-cyan-600 text-white hover:bg-cyan-700 shadow-sm"
          }`}
        >
          <SendHorizontal className="w-5 h-5" />
        </button>
      </div>
      <div className="text-center mt-2 text-xs text-gpt-muted font-medium opacity-60">
        AI can make mistakes. Verify important SQL queries and charts.
      </div>
    </div>
  );
}
