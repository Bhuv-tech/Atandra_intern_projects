from haystack import Document, Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
import requests
import json
from typing import List, Dict, Any
import pandas as pd
import numpy as np

class RetrievalEngine:
    """RAG Pipeline using Haystack with BM25 Retrieval and Ollama LLM."""
    
    def __init__(self, documents: List[Document], model_name: str = "mistral", df: pd.DataFrame = None):
        """Initialize the retrieval engine with documents and LLM model."""
        self.model_name = model_name
        self.df = df
        self.document_store = InMemoryDocumentStore()
        self.document_store.write_documents(documents)
        
        self.retriever = InMemoryBM25Retriever(document_store=self.document_store)
    
    def query(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Execute a question against the Excel data using RAG.
        
        Args:
            question: The user's question
            top_k: Number of top documents to retrieve
            
        Returns:
            Dictionary with answer and relevant documents
        """
        # Retrieve relevant documents
        retrieved_docs = self.retriever.run(
            query=question,
            top_k=top_k
        )
        
        documents = retrieved_docs.get("documents", [])
        
        # Build context from retrieved documents
        context = "\n".join([doc.content for doc in documents])
        
        # Generate answer using Ollama
        answer = self._generate_with_ollama(question, context)
        
        return {
            "answer": answer,
            "documents": documents,
            "context": context
        }

    # ------------------------------
    # Natural-language processing helpers
    # ------------------------------
    def _match_columns(self, text: str) -> list:
        """Return list of dataframe columns that appear in text (case-insensitive)."""
        if self.df is None:
            return []
        matches = []
        low = text.lower()
        for col in self.df.columns:
            if col.lower() in low:
                matches.append(col)
        return matches

    def _parse_numeric_filters(self, text: str) -> list:
        """Parse simple numeric comparisons like 'Qty > 100' from text.
        Returns list of tuples (col, op, value).
        """
        import re
        filters = []
        if self.df is None:
            return filters
        # look for patterns like Column > 100 or Qty>100
        pattern = re.compile(r"([A-Za-z0-9_ ]+?)\s*(>=|<=|>|<|=)\s*([-+]?[0-9]*\.?[0-9]+)")
        for m in pattern.finditer(text):
            raw_col = m.group(1).strip()
            op = m.group(2)
            val = float(m.group(3))
            # try to map raw_col to actual column
            candidates = [c for c in self.df.columns if raw_col.lower() in c.lower()]
            col = candidates[0] if candidates else raw_col
            filters.append((col, op, val))
        return filters

    def apply_filters(self, df: pd.DataFrame, filters: list) -> pd.DataFrame:
        """Apply list of filters where each filter is (col, op, value) or (col, list_of_values).
        Returns filtered dataframe.
        """
        if df is None or len(filters) == 0:
            return df
        out = df.copy()
        for f in filters:
            if isinstance(f, tuple) and len(f) == 3:
                col, op, val = f
                if col not in out.columns:
                    continue
                if op == ">":
                    out = out[out[col] > val]
                elif op == "<":
                    out = out[out[col] < val]
                elif op == ">=":
                    out = out[out[col] >= val]
                elif op == "<=":
                    out = out[out[col] <= val]
                elif op == "=" or op == "==":
                    out = out[out[col] == val]
            elif isinstance(f, tuple) and len(f) == 2:
                col, values = f
                if col in out.columns:
                    out = out[out[col].isin(values)]
        return out

    def detect_anomalies(self, df: pd.DataFrame, z_thresh: float = 3.0) -> dict:
        """Simple anomaly detection on numeric columns using z-score.
        Returns dict mapping column -> list of index,value pairs that are anomalies.
        """
        res = {}
        if df is None:
            return res
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            series = df[col].dropna()
            if len(series) < 2:
                continue
            mean = series.mean()
            std = series.std()
            if std == 0 or np.isnan(std):
                continue
            z = (series - mean) / std
            outliers = series[np.abs(z) > z_thresh]
            if not outliers.empty:
                res[col] = list(zip(outliers.index.tolist(), outliers.tolist()))
        return res

    def suggest_clarifications(self, question: str) -> list:
        """If question is ambiguous, suggest clarifying options based on columns/operations."""
        suggestions = []
        if self.df is None:
            return suggestions
        # if multiple possible aggregation columns are present in text, suggest which to use
        agg_keywords = ["total", "sum", "average", "avg", "mean", "max", "min", "top"]
        if any(k in question.lower() for k in ["total", "sum", "average", "avg", "mean"]):
            # if no column mentioned, ask what column
            col_matches = self._match_columns(question)
            if not col_matches:
                suggestions.append("Which numeric column should I aggregate? e.g., 'Item Amt' or 'Qty'")
            elif len(col_matches) > 1:
                suggestions.append(f"Do you mean {' or '.join(col_matches[:3])}?")
        return suggestions

    def process_nl_query(self, question: str) -> Dict[str, Any]:
        """Process a natural language query end-to-end: parse filters, apply, compute aggregations, detect anomalies,
        and return an explainable result dict containing:
        - dataframe (filtered)
        - answer_text
        - explanation
        - anomalies
        """
        if self.df is None:
            return {"error": True, "message": "No dataset loaded"}

        text = question.strip()
        # 1) numeric comparison filters
        num_filters = self._parse_numeric_filters(text)

        # 2) value filters by searching tokens in dataframe values (e.g., IMS-Pun)
        value_filters = []
        words = [w.strip("',") for w in text.split() if len(w) > 0]
        for w in words:
            if len(w) < 2:
                continue
            # search for token in dataframe values
            matches = []
            for col in self.df.columns:
                try:
                    if self.df[col].astype(str).str.lower().str.contains(w.lower()).any():
                        matches.append(col)
                except Exception:
                    continue
            if matches:
                # prefer categorical/text columns
                chosen = None
                for c in matches:
                    if str(self.df[c].dtype) == 'object':
                        chosen = c
                        break
                if chosen is None:
                    chosen = matches[0]
                # capture as equality filter on chosen column
                value_filters.append((chosen, [w]))

        # merge filters
        filters = num_filters + value_filters

        # If no filters found but question indicates aggregation, try to detect column
        col_matches = self._match_columns(text)
        agg = None
        agg_col = None
        if any(k in text.lower() for k in ["total", "sum", "average", "avg", "mean", "max", "min"]):
            # determine aggregation type
            if "average" in text.lower() or "avg" in text.lower() or "mean" in text.lower():
                agg = "mean"
            elif "max" in text.lower() or "maximum" in text.lower() or "highest" in text.lower():
                agg = "max"
            elif "min" in text.lower() or "minimum" in text.lower() or "lowest" in text.lower():
                agg = "min"
            else:
                agg = "sum"
            # pick a numeric column if mentioned or guess the first numeric
            if col_matches:
                # choose first matched numeric column
                for c in col_matches:
                    if c in self.df.select_dtypes(include=[np.number]).columns:
                        agg_col = c
                        break
            if agg_col is None:
                num_cols = self.df.select_dtypes(include=[np.number]).columns
                agg_col = num_cols[0] if len(num_cols) > 0 else None

        # Apply filters to dataframe
        filtered = self.apply_filters(self.df, filters) if filters else self.df.copy()

        # Basic anomaly detection on filtered data
        anomalies = self.detect_anomalies(filtered)

        # Compute aggregation if requested
        answer_text = ""
        explanation = ""
        if agg and agg_col:
            try:
                if agg == "sum":
                    val = filtered[agg_col].sum()
                    answer_text = f"{agg.capitalize()} of {agg_col}: {val}"
                    explanation = f"{agg_col} aggregated using {agg} over {len(filtered)} rows"
                elif agg == "mean":
                    val = filtered[agg_col].mean()
                    answer_text = f"Average {agg_col}: {val:.2f}"
                    explanation = f"Mean of {agg_col} over {len(filtered)} rows"
                elif agg == "max":
                    val = filtered[agg_col].max()
                    answer_text = f"Maximum {agg_col}: {val}"
                    explanation = f"Max of {agg_col} over {len(filtered)} rows"
                elif agg == "min":
                    val = filtered[agg_col].min()
                    answer_text = f"Minimum {agg_col}: {val}"
                    explanation = f"Min of {agg_col} over {len(filtered)} rows"
            except Exception as e:
                answer_text = "Error computing aggregation"
                explanation = str(e)
        else:
            # If no aggregation, but filters applied, show counts and a short summary
            if filters:
                answer_text = f"Filtered rows: {len(filtered)} (from {len(self.df)} total)"
                explanation = "Applied filters extracted from your question."
            else:
                # fallback: run retriever to get textual answer
                res = self.query(text, top_k=3)
                answer_text = res.get("answer", "No answer")
                explanation = "Answer generated from retrieval + LLM"

        return {
            "error": False,
            "filtered_df": filtered,
            "answer": answer_text,
            "explanation": explanation,
            "anomalies": anomalies,
            "suggestions": self.suggest_clarifications(question)
        }
    
    def _generate_with_ollama(self, question: str, context: str) -> str:
        """Generate answer using Ollama LLM with optimized timeout."""
        try:
            # Ollama API endpoint
            url = "http://localhost:11434/api/generate"
            
            # Truncate context if too large to avoid timeout
            if len(context) > 2000:
                context = context[:2000] + "... (truncated)"
            
            prompt = f"""You are an AI assistant analyzing an Excel dataset.
            
Context from the dataset:
{context}

Question: {question}

Answer based on the context above. Be concise and clear:"""
            
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False
            }
            
            # Use a longer timeout for better stability
            response = requests.post(url, json=payload, timeout=300)
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "No response generated").strip()
            else:
                return f"Error: Ollama returned status code {response.status_code}"
                
        except requests.exceptions.Timeout:
            return "Error: Request timed out. The model is taking too long. Try a simpler question or ensure Ollama is running smoothly."
        except requests.exceptions.ConnectionError:
            return "Error: Could not connect to Ollama. Make sure Ollama is running with 'ollama serve'"
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def generate_analysis_formula(self, question: str) -> Dict[str, Any]:
        """Generate and execute formulas/operations based on the question."""
        try:
            if self.df is None:
                return {
                    "thinking": "No data available",
                    "formula": "N/A",
                    "result": "Please upload data first",
                    "error": True
                }
            
            # Create a context about the data structure
            data_context = self._create_data_context()
            
            # Ask LLM to think about the problem and suggest operations
            thinking_prompt = f"""You are an expert data analyst. Analyze this question and think about what operation(s) would answer it.

Dataset Structure:
{data_context}

Question: {question}

Respond in this format:
THINKING: [Your analysis of what the question is asking]
OPERATION: [Describe the operation needed - e.g., filter, aggregate, group by, etc.]
COLUMNS_NEEDED: [List the columns you need to use]
LOGIC: [Step-by-step logic to solve this]"""

            thinking_response = self._generate_with_ollama(thinking_prompt, "")
            
            # Now generate a suggested formula/operation
            formula_prompt = f"""Based on this analysis:
{thinking_response}

Generate a specific operation in plain English that can be executed on the data. Include:
1. What filtering/aggregation is needed
2. What columns are involved
3. The expected output format

Be specific and actionable."""

            formula_response = self._generate_with_ollama(formula_prompt, "")
            
            return {
                "thinking": thinking_response,
                "formula": formula_response,
                "data_context": data_context,
                "error": False
            }
            
        except Exception as e:
            return {
                "thinking": f"Error in analysis: {str(e)}",
                "formula": "N/A",
                "error": True
            }
    
    def _create_data_context(self) -> str:
        """Create a detailed context about the dataset."""
        if self.df is None:
            return "No data"
        
        context = f"Dataset: {len(self.df)} rows × {len(self.df.columns)} columns\n\n"
        context += "Columns:\n"
        
        for col in self.df.columns:
            dtype = str(self.df[col].dtype)
            unique_count = self.df[col].nunique()
            sample_values = self.df[col].dropna().unique()[:3]
            context += f"- {col} ({dtype}): {unique_count} unique values. Samples: {sample_values}\n"
        
        # Add numeric statistics
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            context += "\nNumeric Statistics:\n"
            for col in numeric_cols:
                context += f"- {col}: min={self.df[col].min():.2f}, max={self.df[col].max():.2f}, avg={self.df[col].mean():.2f}\n"
        
        return context
    
    def execute_data_operation(self, operation_description: str) -> Dict[str, Any]:
        """Execute a data operation based on description."""
        try:
            if self.df is None:
                return {"result": "No data available", "error": True}
            
            # Use LLM to generate Pandas code
            code_prompt = f"""Given this dataset structure:
{self._create_data_context()}

Generate Python Pandas code to perform this operation:
{operation_description}

Respond with ONLY valid Python code that operates on 'df' dataframe. No explanations, no markdown.
The code should produce a result that can be converted to string.
Make sure to handle any errors gracefully."""

            pandas_code = self._generate_with_ollama(code_prompt, "").strip()
            
            # Remove markdown code blocks if present
            if "```" in pandas_code:
                pandas_code = pandas_code.split("```")[1].replace("python", "", 1).strip()
            
            # Execute the code
            try:
                local_vars = {"df": self.df, "pd": pd, "np": np}
                exec(pandas_code, local_vars)
                result = local_vars.get("result", "Operation completed")
                
                return {
                    "result": str(result),
                    "code": pandas_code,
                    "error": False
                }
            except Exception as exec_error:
                return {
                    "result": f"Execution error: {str(exec_error)}",
                    "code": pandas_code,
                    "error": True
                }
            
        except Exception as e:
            return {
                "result": f"Error: {str(e)}",
                "error": True
            }
    
    def analyze_trends(self) -> str:
        """Analyze trends in the numeric data."""
        if self.df is None:
            return "No data available for trend analysis."
        
        try:
            trends = []
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            
            for col in numeric_cols:
                data = self.df[col].dropna()
                if len(data) > 1:
                    # Calculate basic statistics
                    mean_val = data.mean()
                    min_val = data.min()
                    max_val = data.max()
                    std_val = data.std()
                    
                    # Simple trend detection
                    if len(data) >= 2:
                        first_half = data.iloc[:len(data)//2].mean()
                        second_half = data.iloc[len(data)//2:].mean()
                        trend_direction = "increasing" if second_half > first_half else "decreasing"
                    else:
                        trend_direction = "stable"
                    
                    trends.append(f"- {col}: min={min_val:.2f}, max={max_val:.2f}, avg={mean_val:.2f}, trend={trend_direction}")
            
            return "Data Trends:\n" + "\n".join(trends) if trends else "No numeric data found for trend analysis"
        except Exception as e:
            return f"Error analyzing trends: {str(e)}"
    
    def set_model(self, model_name: str):
        """Change the LLM model."""
        self.model_name = model_name
    
    def add_documents(self, documents: List[Document]):
        """Add new documents to the document store."""
        self.document_store.write_documents(documents)