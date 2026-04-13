import React, { useState, useRef, useEffect } from "react";
import Sidebar from "./components/Sidebar";
import ChatHeader from "./components/ChatHeader";
import ChatInput from "./components/ChatInput";
import MessageBubble from "./components/MessageBubble";
import AssistantResponseCard from "./components/AssistantResponseCard";
import PredictionBubble from "./components/Prediction/PredictionBubble";
import PredictionPanel from "./components/Prediction/PredictionPanel";
import { api } from "./services/api";

const INITIAL_SESSIONS = [];
const INITIAL_MESSAGES = [];

export default function App() {
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  
  // Initialize state from localStorage if available
  const [sessions, setSessions] = useState(() => {
    const saved = localStorage.getItem("rag_sessions");
    return saved ? JSON.parse(saved) : INITIAL_SESSIONS;
  });
  
  const [activeSessionId, setActiveSessionId] = useState(() => {
    const saved = localStorage.getItem("rag_active_session_id");
    return saved ? JSON.parse(saved) : null;
  });
  
  const [messages, setMessages] = useState(() => {
    const saved = localStorage.getItem("rag_messages");
    return saved ? JSON.parse(saved) : INITIAL_MESSAGES;
  });
  
  const [isLoading, setIsLoading] = useState(false);
  const [tokenUsage, setTokenUsage] = useState(() => {
    const saved = localStorage.getItem("rag_token_usage");
    return saved ? JSON.parse(saved) : 0;
  });
  
  const [modelName, setModelName] = useState("gemini-2.5-flash");
  const [isPredictionOpen, setIsPredictionOpen] = useState(false);
  const [isOnline, setIsOnline] = useState(true);
  const messagesEndRef = useRef(null);

  // Sync state to localStorage
  useEffect(() => {
    localStorage.setItem("rag_sessions", JSON.stringify(sessions));
  }, [sessions]);

  useEffect(() => {
    localStorage.setItem("rag_messages", JSON.stringify(messages));
  }, [messages]);

  useEffect(() => {
    localStorage.setItem("rag_token_usage", JSON.stringify(tokenUsage));
  }, [tokenUsage]);

  // Periodic Health Check
  useEffect(() => {
    const checkStatus = async () => {
      const status = await api.checkHealth();
      setIsOnline(status);
    };
    checkStatus();
    const interval = setInterval(checkStatus, 30000); // Check every 30 seconds
    return () => clearInterval(interval);
  }, []);

  const handleNewChat = () => {
    setActiveSessionId(null);
  };

  const toggleSidebar = () => setIsSidebarOpen(!isSidebarOpen);

  const handleDeleteSession = (id) => {
    setSessions((prev) => prev.filter((s) => s.id !== id));
    setMessages((prev) => prev.filter((m) => m.sessionId !== id && (m.sessionId || id !== 1))); // Don't wipe all messages
    if (activeSessionId === id) {
      setActiveSessionId(null);
    }
  };

  const handleRenameSession = (id, newTitle) => {
    setSessions((prev) => prev.map((s) => s.id === id ? { ...s, title: newTitle } : s));
  };

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading, activeSessionId]);

  const handleDeleteMessage = (messageId) => {
    // Find the message to get its sessionId (if needed)
    const msgToDelete = messages.find(m => m.id === messageId);
    if (!msgToDelete) return;

    // We want to delete the message AND the assistant's response that follows it (if it exists)
    const msgIndex = messages.findIndex(m => m.id === messageId);
    const nextMsg = messages[msgIndex + 1];
    
    let idsToRemove = [messageId];
    if (nextMsg && nextMsg.role === "assistant") {
      idsToRemove.push(nextMsg.id);
    }

    setMessages(prev => prev.filter(m => !idsToRemove.includes(m.id)));
  };

  const handleEditMessage = async (messageId, newContent) => {
    // Find the message
    const msgIndex = messages.findIndex(m => m.id === messageId);
    if (msgIndex === -1) return;

    const originalMsg = messages[msgIndex];
    if (originalMsg.role !== "user") return;

    // 1. Remove all messages after this one in the same session
    // This maintains a clean sequential flow
    const currentSessionId = originalMsg.sessionId;
    
    setMessages(prev => {
      const filtered = prev.filter((m, idx) => {
        // Keep messages that are NOT in this session OR occur before this message index
        return m.sessionId !== currentSessionId || idx < msgIndex;
      });
      return filtered;
    });

    // 2. Clear subsequent messages from state first, then re-send
    // Note: handleSendMessage creates a NEW message, so we just call it with the new text
    // But we need to ensure it uses the SAME sessionId
    handleSendMessage(newContent, currentSessionId);
  };

  const handleSendMessage = async (text, existingSessionId = null) => {
    let currentSessionId = existingSessionId || activeSessionId;
    
    // Create new session if none active and no existing provided
    if (!currentSessionId) {
      const newSession = {
        id: Date.now(),
        title: text.length > 30 ? text.substring(0, 30) + "..." : text
      };
      setSessions(prev => [newSession, ...prev]);
      setActiveSessionId(newSession.id);
      currentSessionId = newSession.id;
    }

    // Add user message with sessionId
    const newUserMsg = { id: Date.now(), role: "user", content: text, sessionId: currentSessionId };
    setMessages((prev) => [...prev, newUserMsg]);
    setIsLoading(true);

    try {
      // Pass the last few messages for conversational context
      const historyItems = filteredMessages.slice(-5).map(m => ({
        role: m.role,
        content: m.content
      }));

      const data = await api.generateSQL(text, historyItems);
      console.log("[RAG API Response]", data);
      console.log("[RAG API Response]", data);

      const isTableType = data.type === "data" || data.type === "df" || data.type === "table";
      const isChartType = data.type === "figure";
      const isMetricType = data.type === "metric";
      let responseData = data.data ?? data.value ?? null;

      // Special handling for metrics: if responseData is an array of objects, extract the first value
      if (isMetricType && Array.isArray(responseData) && responseData.length > 0 && typeof responseData[0] === "object") {
        const firstRow = responseData[0];
        const firstKey = Object.keys(firstRow)[0];
        responseData = firstKey ? firstRow[firstKey] : null;
      }

      const astResponse = {
        id: Date.now() + 1,
        role: "assistant",
        content: (data.type === "text" || data.type === "error") 
          ? responseData 
          : (data.type === "text_summary" ? responseData : `I analyzed your request for "${text}". Here is the data I retrieved.`),
        sql: data.sql_query,
        tableData: isTableType ? responseData : null,
        metricData: isMetricType 
          ? { 
              label: data.label || "Value", 
              value: responseData,
              trend: data.metric_trend
            } 
          : null,
        chartData: isChartType
          ? {
              type: data.chart_type || "bar_chart",
              data: responseData,
              title: data.title || "Query Result",
            }
          : null,
        debug: data.debug,
        usage: data.usage,
        insights: data.insights || (data.debug?.plan?.notes) || null,
        prediction: data.prediction || null,
        sessionId: currentSessionId
      };

      setMessages((prev) => [...prev, astResponse]);
      if (data.usage?.total_tokens) {
        setTokenUsage((prev) => prev + data.usage.total_tokens);
      }
      if (data.model_name) {
        setModelName(data.model_name);
      }
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: "assistant",
          content: `Error connecting to backend: ${error.message}. Please make sure the FastAPI server is running.`,
          sessionId: currentSessionId
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const filteredMessages = messages.filter(m => m.sessionId == activeSessionId || (!m.sessionId && activeSessionId == 1));

  return (
    <div className="flex h-screen w-full bg-slate-50 font-sans overflow-hidden">
      {/* Sidebar */}
      <Sidebar 
        isOpen={isSidebarOpen} 
        toggleSidebar={toggleSidebar} 
        sessions={sessions}
        activeSessionId={activeSessionId}
        isOnline={isOnline}
        onSelectSession={setActiveSessionId}
        onDeleteSession={handleDeleteSession}
        onRenameSession={handleRenameSession}
        onNewChat={handleNewChat}
      />

      {/* Main Content Area */}
      <div className="flex flex-col flex-1 h-full min-w-0 bg-slate-50">
        <ChatHeader tokenUsage={tokenUsage} modelName={modelName} />
        
        {/* Full-Screen Conversation Area */}
        <div className="flex-1 flex flex-col min-h-0 bg-white relative">
          
          {/* Scrollable Message Area */}
          <div className="flex-1 overflow-y-auto custom-scrollbar">
            <div className="max-w-5xl mx-auto w-full px-6 md:px-12 py-10">
              {filteredMessages.length === 0 ? (
                <div className="flex flex-col items-center justify-center min-h-[60vh] text-center animate-in fade-in zoom-in duration-700">
                  <h1 className="text-5xl font-black mb-6 text-slate-900 tracking-tight">Chatbot <span className="text-cyan-600">RAG</span></h1>
                  <p className="text-slate-500 max-w-lg text-xl leading-relaxed font-medium">
                    Unlock deep insights from your CRM data using natural language. Fast, accurate, and completely secure.
                  </p>
                  

                </div>
              ) : (
                <div className="space-y-10">
                  {filteredMessages.map((msg) => (
                    msg.role === "user" 
                      ? <MessageBubble 
                          key={msg.id} 
                          message={msg} 
                          onDelete={() => handleDeleteMessage(msg.id)}
                          onEdit={(content) => handleEditMessage(msg.id, content)}
                        />
                      : <AssistantResponseCard key={msg.id} message={msg} />
                  ))}
                  {isLoading && (
                    <div className="flex items-center gap-4 text-slate-400 px-6 my-12 animate-pulse">
                      <div className="flex gap-2">
                        <div className="w-2.5 h-2.5 rounded-full bg-cyan-400 animate-bounce"></div>
                        <div className="w-2.5 h-2.5 rounded-full bg-cyan-400 animate-bounce" style={{ animationDelay: '0.1s' }}></div>
                        <div className="w-2.5 h-2.5 rounded-full bg-cyan-400 animate-bounce" style={{ animationDelay: '0.2s' }}></div>
                      </div>
                      <span className="text-sm font-black uppercase tracking-widest text-cyan-600/60 font-sans">Synthesizing Response...</span>
                    </div>
                  )}
                  <div ref={messagesEndRef} className="h-32" />
                </div>
              )}
            </div>
          </div>

          {/* Floating Input Area */}
          <div className="absolute bottom-0 left-0 right-0 p-6 md:p-10 bg-gradient-to-t from-white via-white/95 to-transparent">
            <div className="max-w-4xl mx-auto">
              <ChatInput onSendMessage={handleSendMessage} isLoading={isLoading} />
              <div className="mt-3 text-center">
                <span className="text-[10px] font-bold text-slate-400 uppercase tracking-[0.2em] opacity-60">Chatbot RAG System &bull; Enterprise Ready</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Prediction Feature Integration */}
      <PredictionBubble 
        onClick={() => setIsPredictionOpen(true)} 
        isOpen={isPredictionOpen} 
      />
      <PredictionPanel 
        isOpen={isPredictionOpen} 
        onClose={() => setIsPredictionOpen(false)} 
      />
    </div>
  );
}
