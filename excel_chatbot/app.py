"""
Excel Analytics Chatbot - Streamlit Frontend
Chat-based interface for analyzing Excel files with natural language queries
"""

import streamlit as st
import pandas as pd
import numpy as np
import tempfile
from io import BytesIO
import plotly.express as px
import plotly.graph_objects as go
from excel_engine import ExcelEngine
from chatbot_engine import ChatbotEngine
from retrieval_engine import RetrievalEngine
import os

# Page configuration
st.set_page_config(
    page_title="Excel Analytics Chatbot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
<style>
/* Main app styling */
.stApp {
    background-color: #ffffff;
    color: #000000;
}

/* Chat container styling */
.chat-container {
    background-color: white;
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 20px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
}

/* User message styling */
.user-message {
    background-color: #00c6ff;
    color: white;
    padding: 12px 16px;
    border-radius: 8px;
    margin: 8px 0;
    text-align: right;
    margin-left: 20%;
}

/* Bot message styling */
.bot-message {
    background-color: #f5f5f5;
    color: #000;
    padding: 12px 16px;
    border-radius: 8px;
    margin: 8px 0;
    text-align: left;
    margin-right: 20%;
}

/* Metric cards */
.metric-card {
    background-color: #e0e0e0;
    color: #000;
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
}

.metric-card h3 {
    margin: 0;
    font-size: 14px;
    opacity: 0.8;
}

.metric-card .value {
    font-size: 28px;
    font-weight: bold;
    margin: 10px 0 0 0;
}

/* Uploader and info box styling */
.stFileUploader, .stAlert, .stInfo, .stHelp {
    background-color: rgba(255,255,255,0.9) !important;
    color: #333 !important;
    border-radius: 8px !important;
    padding: 4px !important;
}

/* Button styling */
.stButton > button {
    background-color: #e0e0e0;
    color: #000;
    border: 1px solid #ccc;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: bold;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0, 198, 255, 0.4);
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "engine" not in st.session_state:
    st.session_state.engine = None
if "chatbot" not in st.session_state:
    st.session_state.chatbot = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None

# Header
st.markdown("<h1 style='text-align: center; color: black;'>📊 Excel Analytics Chatbot</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: black;'>Ask questions about your data in natural language</p>", unsafe_allow_html=True)

# Create two columns: Upload/Controls (Left) and Chat/Results (Right)
left_col, right_col = st.columns([1, 3])

# ============ LEFT COLUMN: UPLOAD & CONTROLS ============
with left_col:
    st.markdown("### 📁 Upload Data")
    
    uploaded_file = st.file_uploader(
        "Choose an Excel file",
        type=["xlsx", "xls", "csv"],
        help="Upload your Excel file to start analyzing"
    )
    
    if uploaded_file is not None:
        if st.session_state.uploaded_file != uploaded_file.name:
            with st.spinner("📂 Loading file..."):
                try:
                    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx")
                    tmp_file.write(uploaded_file.getbuffer())
                    tmp_file.flush()
                    
                    # Initialize engines
                    st.session_state.engine = ExcelEngine(tmp_file.name)
                    
                    # Initialize RetrievalEngine for RAG
                    docs = st.session_state.engine.create_documents()
                    st.session_state.retrieval = RetrievalEngine(docs, df=st.session_state.engine.df)
                    
                    # Pass retrieval engine to chatbot
                    st.session_state.chatbot = ChatbotEngine(
                        st.session_state.engine, 
                        retrieval_engine=st.session_state.retrieval
                    )
                    
                    st.session_state.uploaded_file = uploaded_file.name
                    st.session_state.chat_history = []
                    
                    st.success("✅ File loaded successfully!")
                except Exception as e:
                    st.error(f"❌ Error loading file: {str(e)}")
        
        # Display data info
        if st.session_state.engine:
            st.markdown("---")
            st.markdown("### 📋 Data Info")
            
            engine = st.session_state.engine
            df = engine.df
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Rows</h3>
                    <div class='value'>{len(df):,}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Columns</h3>
                    <div class='value'>{len(df.columns)}</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Column info
            st.markdown("**Columns:**")
            for col in df.columns[:8]:
                dtype = str(df[col].dtype)
                st.caption(f"• {col} ({dtype})")
            
            if len(df.columns) > 8:
                st.caption(f"... and {len(df.columns) - 8} more")
    
    # Quick Actions
    st.markdown("---")
    st.markdown("### ⚡ Quick Actions")
    
    if st.session_state.chatbot:
        suggestions = st.session_state.chatbot.get_quick_suggestions()
        
        for suggestion in suggestions:
            if st.button(suggestion, key=f"quick_{suggestion}", width="stretch"):
                # Add to chat
                st.session_state.chat_history.append({
                    "type": "user",
                    "content": suggestion
                })
    
    # Help section
    st.markdown("---")
    st.markdown("### 💡 Tips")
    st.info("""
    • Ask questions naturally: "Show me top 10..."
    • Try keywords: overview, rank, trend, filter
    • Mention columns by name or partial name
    • Use operators: >, <, >=, <=
    """)

# ============ RIGHT COLUMN: CHAT & RESULTS ============
with right_col:
    st.markdown("### 💬 Chat History")
    
    if not st.session_state.engine:
        st.info("👈 Upload a file to start chatting!")
    else:
        # Chat display container
        chat_container = st.container()
        
        with chat_container:
            for i, message in enumerate(st.session_state.chat_history):
                if message["type"] == "user":
                    st.markdown(f"""
                    <div class='user-message'>
                        {message['content']}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='bot-message'>
                        {message['content']}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display stored dataframe
                    if message.get("dataframe") is not None:
                        df_res = message["dataframe"]
                        st.markdown("**📊 Data Results:**")
                        st.dataframe(df_res, width="stretch")
                        
                        # Download options
                        col1, col2, _ = st.columns([1, 1, 2])
                        with col1:
                            csv = df_res.to_csv(index=False)
                            st.download_button(
                                label="📥 CSV",
                                data=csv,
                                file_name="results.csv",
                                mime="text/csv",
                                key=f"dl_csv_{i}"
                            )
                        with col2:
                            excel_bytes = st.session_state.engine.export_to_excel(df_res)
                            st.download_button(
                                label="📥 Excel",
                                data=excel_bytes,
                                file_name="results.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                key=f"dl_xl_{i}"
                            )
                    
                    # Display stored chart
                    if message.get("chart") is not None:
                        chart_data = message["chart"]
                        chart_type = message.get("chart_type", "bar")
                        st.markdown("**📈 Visualization:**")
                        
                        df_viz = message.get("dataframe", st.session_state.engine.df)
                        fig = None
                        
                        if chart_type == "bar" and len(chart_data) == 2:
                            fig = px.bar(df_viz, x=chart_data[0], y=chart_data[1],
                                        title=f"{chart_data[1]} by {chart_data[0]}")
                        elif chart_type == "line" and len(chart_data) == 2:
                            fig = px.line(df_viz.sort_values(chart_data[0]), x=chart_data[0], y=chart_data[1],
                                         title=f"{chart_data[1]} over {chart_data[0]}", markers=True)
                        elif chart_type == "pie" and len(chart_data) == 2:
                            fig = px.pie(df_viz, values=chart_data[0], names=chart_data[1],
                                        title=f"Distribution of {chart_data[0]}")
                        
                        if fig:
                            fig.update_layout(height=400, showlegend=True)
                            st.plotly_chart(fig, width="stretch")
                            
                            # Export chart
                            png_bytes = fig.to_image(format="png")
                            st.download_button(
                                label="📥 Chart (PNG)",
                                data=png_bytes,
                                file_name="chart.png",
                                mime="image/png",
                                key=f"dl_png_{i}"
                            )
        
        st.markdown("---")
        
        # Query input
        col1, col2 = st.columns([5, 1])
        
        with col1:
            query = st.text_input(
                "Ask a question about your data...",
                placeholder="e.g., Show overview, Rank branches by sales, Show trend",
                key="query_input"
            )
        
        with col2:
            ask_button = st.button("📤 Send", width="stretch")
        
        # Process query
        if ask_button and query:
            # Add user message
            st.session_state.chat_history.append({
                "type": "user",
                "content": query
            })
            
            # Process with chatbot
            with st.spinner("🤔 Analyzing your question..."):
                try:
                    result = st.session_state.chatbot.process_query(query)
                    
                    # Add bot response
                    st.session_state.chat_history.append({
                        "type": "bot",
                        "content": result.get("response_text", "No response"),
                        "dataframe": result.get("dataframe"),
                        "chart": result.get("chart"),
                        "chart_type": result.get("chart_type")
                    })
                    
                    st.rerun()
                
                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.session_state.chat_history.append({
                        "type": "bot",
                        "content": error_msg
                    })
                    st.error(error_msg)
        
        # Reset button
        if st.button("🔄 Clear Chat", width="stretch"):
            st.session_state.chat_history = []
            st.rerun()

