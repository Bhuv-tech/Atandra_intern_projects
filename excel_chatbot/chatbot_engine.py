"""
Chatbot Engine for Natural Language Query Processing
Maps user questions to Excel analytics functions and generates human-readable responses
"""

import re
from typing import Dict, Any, List, Tuple, Optional
from excel_engine import ExcelEngine
import pandas as pd
import numpy as np
import config


class ChatbotEngine:
    """Process natural language queries and map them to analytics functions"""
    
    def __init__(self, excel_engine: ExcelEngine, retrieval_engine=None):
        """
        Initialize chatbot engine
        
        Args:
            excel_engine: ExcelEngine instance with loaded data
            retrieval_engine: Optional RetrievalEngine instance for RAG/Advanced NLP
        """
        self.engine = excel_engine
        self.df = excel_engine.df
        self.retrieval = retrieval_engine
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process a natural language query and return results
        
        Args:
            query: User's natural language question
            
        Returns:
            Dictionary with response_text, dataframe, chart, and metadata
        """
        query = query.strip()
        
        result = {
            "query": query,
            "query_type": "generic",
            "response_text": "",
            "dataframe": None,
            "chart": None,
            "chart_type": None,
            "error": False
        }
        
        try:
            # 1. First Priority: Detect specific analytical intents using heuristics
            query_type = self._detect_query_type(query)
            result["query_type"] = query_type
            
            # Process known intents
            if query_type in ("specific_sum", "category_sum"):
                result = self._handle_category_sum(query, result)
            elif query_type == "overview":
                result = self._handle_overview(query, result)
            elif query_type == "ranking":
                result = self._handle_ranking(query, result)
            elif query_type == "trending":
                result = self._handle_trending(query, result)
            elif query_type == "filtering":
                result = self._handle_filtering(query, result)
            elif query_type == "comparison":
                result = self._handle_comparison(query, result)
            elif query_type == "distribution":
                result = self._handle_distribution(query, result)
                
            # 2. If handled successfully, return
            if result["response_text"] and not result["error"]:
                return result
                
            # 3. Second Priority: Use RetrievalEngine as a smart fallback
            if self.retrieval:
                nl_result = self.retrieval.process_nl_query(query)
                # Ensure it's not a connection error string before using
                if not nl_result.get("error") and "Error:" not in str(nl_result.get("answer", "")):
                    result["response_text"] = nl_result["answer"]
                    result["dataframe"] = nl_result.get("filtered_df")
                    result["query_type"] = "advanced_nlp"
                    return result
            
            # 4. Final Fallback: Generic data view
            if not result["response_text"]:
                result = self._handle_generic(query, result)
                
        except Exception as e:
            result["error"] = True
            result["response_text"] = f"❌ Error processing query: {str(e)}"
        
        return result
    
    def _detect_query_type(self, query: str) -> str:
        """Detect the type of query user is asking using config keywords and regex"""
        q = query.lower()
        
        # 1. Check for specific sum (high priority)
        # matches "sum for category Coimbatore" or "how much for Coimbatore"
        sum_keywords = config.get_all_keywords("specific_sum")
        if any(k in q for k in sum_keywords):
            return "specific_sum"
            
        # 2. Check other types using config keywords
        for q_type in ["ranking", "trending", "filtering", "comparison", "distribution", "overview"]:
            keywords = config.get_all_keywords(q_type)
            if any(k in q for k in keywords):
                return q_type
                
        # 3. Fallback to advanced value detection
        # If the question contains values found in categorical columns, it's a specific lookup
        categorical_cols = self.engine.detect_categorical_columns()
        for col in categorical_cols:
            try:
                # Check top unique values to avoid excessive looping
                unique_vals = [str(v).lower() for v in self.df[col].dropna().unique()[:20]]
                if any(word in q for word in unique_vals):
                    return "specific_sum"
            except Exception:
                continue
                
        return "generic"
    def _handle_overview(self, query: str, result: Dict) -> Dict:
        """Handle overview/summary queries"""
        summary = self.engine.get_overview()
        
        response = "📊 **Data Overview**\n\n"
        response += f"• Total Records: **{summary['total_rows']:,}**\n"
        response += f"• Total Columns: **{summary['total_columns']}**\n"
        response += f"• Columns: {', '.join(summary['columns'])}\n\n"
        # if query asks specifically for a category sum, handle quietly
        cat_match = re.search(r"for category\s+([A-Za-z0-9_ \-]+)", query, re.IGNORECASE)
        if cat_match:
            cat_val = cat_match.group(1).strip()
            # locate column that contains this category value
            cat_col = None
            for col in self.df.columns:
                try:
                    if self.df[col].astype(str).str.strip().str.lower().eq(cat_val.lower()).any():
                        cat_col = col
                        break
                except Exception:
                    pass
            if cat_col:
                numeric_cols = self.engine.detect_numeric_columns()
                if not numeric_cols:
                    for col in self.df.columns:
                        cleaned = self.df[col].astype(str).str.replace(r"[^0-9\.\-]", "", regex=True)
                        conv = pd.to_numeric(cleaned, errors='coerce')
                        if conv.notna().sum() > 0:
                            numeric_cols.append(col)
                if numeric_cols:
                    num_col = next((c for c in numeric_cols if "amount" in c.lower() or "total" in c.lower()),
                                   numeric_cols[0])
                    cleaned = self.df[num_col].astype(str).str.replace(r"[^0-9\.\-]", "", regex=True)
                    series = pd.to_numeric(cleaned, errors='coerce')
                    mask = self.df[cat_col].astype(str).str.strip().str.lower() == cat_val.lower()
                    sum_val = series[mask].sum()
                    result["response_text"] = f"{sum_val:,.2f}"
                    result["dataframe"] = self.df[mask]
                    return result
        response += "**Key Metrics:**\n"
        for col, stats in list(summary['numeric_stats'].items())[:3]:
            response += f"\n• **{col}**\n"
            response += f"  - Min: {stats['min']:,.2f}\n"
            response += f"  - Max: {stats['max']:,.2f}\n"
            response += f"  - Average: {stats['mean']:,.2f}\n"
            response += f"  - Total: {stats['sum']:,.2f}\n"
        
        result["response_text"] = response
        result["dataframe"] = self.df.head(10)
        return result
    
    def _handle_ranking(self, query: str, result: Dict) -> Dict:
        """Handle ranking queries"""
        # Extract ranking column and value column
        numeric_cols = self.engine.detect_numeric_columns()
        categorical_cols = self.engine.detect_categorical_columns()
        
        if not numeric_cols:
            result["response_text"] = "❌ No numeric columns found for ranking"
            result["error"] = True
            return result
        
        # Try to detect aggregation type
        agg_func = "sum"
        if "average" in query.lower() or "avg" in query.lower():
            agg_func = "mean"
        elif "max" in query.lower() or "highest" in query.lower():
            agg_func = "max"
        elif "min" in query.lower() or "lowest" in query.lower():
            agg_func = "min"
        
        # Pick columns
        group_col = categorical_cols[0] if categorical_cols else numeric_cols[0]
        agg_col = numeric_cols[0]
        
        # Rank
        ranked_df = self.engine.rank_by_aggregation(group_col, agg_col, agg_func, top_n=10)
        
        response = f"🏆 **Top 10 Ranking by {agg_func.upper()}({agg_col})**\n\n"
        for idx, row in ranked_df.iterrows():
            response += f"{idx + 1}. **{row[group_col]}**: {row[ranked_df.columns[1]]:,.2f}\n"
        
        result["response_text"] = response
        result["dataframe"] = ranked_df
        result["chart_type"] = "bar"
        result["chart"] = (group_col, ranked_df.columns[1])
        
        return result
    
    def _handle_trending(self, query: str, result: Dict) -> Dict:
        """Handle trending/time series queries"""
        date_cols = self.engine.detect_date_columns()
        numeric_cols = self.engine.detect_numeric_columns()
        
        if not date_cols or not numeric_cols:
            result["response_text"] = "❌ Need both date and numeric columns for trend analysis"
            result["error"] = True
            return result
        
        try:
            # Convert to datetime if needed
            for col in date_cols:
                if self.df[col].dtype != 'datetime64[ns]':
                    self.df[col] = pd.to_datetime(self.df[col])
            
            trends = self.engine.trend_analysis(date_cols[0], numeric_cols[0])
            
            response = f"📈 **Trend Analysis: {numeric_cols[0]} over {date_cols[0]}**\n\n"
            response += f"• Starting Value: {trends[numeric_cols[0]].iloc[0]:,.2f}\n"
            response += f"• Ending Value: {trends[numeric_cols[0]].iloc[-1]:,.2f}\n"
            response += f"• Total Change: {trends[numeric_cols[0]].iloc[-1] - trends[numeric_cols[0]].iloc[0]:,.2f}\n"
            response += f"• Average: {trends[numeric_cols[0]].mean():,.2f}\n"
            
            result["response_text"] = response
            result["dataframe"] = trends
            result["chart_type"] = "line"
            result["chart"] = (date_cols[0], numeric_cols[0])
            
        except Exception as e:
            result["response_text"] = f"❌ Error analyzing trends: {str(e)}"
            result["error"] = True
        
        return result
    
    def _handle_filtering(self, query: str, result: Dict) -> Dict:
        """Handle filtering queries"""
        # Extract filters from query
        filters = self._extract_filters(query)
        
        if not filters:
            result["response_text"] = "❌ Could not detect filter criteria"
            result["error"] = True
            return result
        
        filtered_df = self.df.copy()
        
        # Apply filters
        filter_text = ""
        for col, op, val in filters:
            if col in self.df.columns:
                if op == ">":
                    filtered_df = filtered_df[filtered_df[col] > val]
                    filter_text += f"• {col} > {val}\n"
                elif op == "<":
                    filtered_df = filtered_df[filtered_df[col] < val]
                    filter_text += f"• {col} < {val}\n"
                elif op == ">=":
                    filtered_df = filtered_df[filtered_df[col] >= val]
                    filter_text += f"• {col} >= {val}\n"
                elif op == "<=":
                    filtered_df = filtered_df[filtered_df[col] <= val]
                    filter_text += f"• {col} <= {val}\n"
                elif op == "==" or op == "=":
                    filtered_df = filtered_df[filtered_df[col] == val]
                    filter_text += f"• {col} = {val}\n"
        
        response = f"🔍 **Filtered Results**\n\n"
        response += f"Filters Applied:\n{filter_text}"
        response += f"\n**Results**: {len(filtered_df):,} records found (from {len(self.df):,} total)\n"
        
        result["response_text"] = response
        result["dataframe"] = filtered_df.head(20)
        
        return result
    
    def _handle_comparison(self, query: str, result: Dict) -> Dict:
        """Handle comparison queries"""
        categorical_cols = self.engine.detect_categorical_columns()
        numeric_cols = self.engine.detect_numeric_columns()
        
        if not categorical_cols or not numeric_cols:
            result["response_text"] = "❌ Need categorical and numeric columns for comparison"
            result["error"] = True
            return result
        
        # Group and aggregate
        comparison_df = self.df.groupby(categorical_cols[0])[numeric_cols[0]].agg(['sum', 'mean', 'count']).reset_index()
        comparison_df.columns = [categorical_cols[0], 'Total', 'Average', 'Count']
        comparison_df = comparison_df.sort_values('Total', ascending=False)
        
        response = f"⚖️ **Comparison: {numeric_cols[0]} by {categorical_cols[0]}**\n\n"
        for idx, row in comparison_df.iterrows():
            response += f"• **{row[categorical_cols[0]]}**: Total={row['Total']:,.2f}, Avg={row['Average']:,.2f}, Count={row['Count']}\n"
        
        result["response_text"] = response
        result["dataframe"] = comparison_df
        result["chart_type"] = "bar"
        result["chart"] = (categorical_cols[0], 'Total')
        
        return result
    
    def _handle_distribution(self, query: str, result: Dict) -> Dict:
        """Handle distribution/pie chart queries"""
        categorical_cols = self.engine.detect_categorical_columns()
        numeric_cols = self.engine.detect_numeric_columns()
        
        if not categorical_cols or not numeric_cols:
            result["response_text"] = "❌ Need categorical and numeric columns for distribution"
            result["error"] = True
            return result
        
        # Create distribution
        dist_df = self.df.groupby(categorical_cols[0])[numeric_cols[0]].sum().reset_index()
        dist_df = dist_df.sort_values(numeric_cols[0], ascending=False)
        
        total = dist_df[numeric_cols[0]].sum()
        
        response = f"📊 **Distribution: {numeric_cols[0]} by {categorical_cols[0]}**\n\n"
        for idx, row in dist_df.iterrows():
            pct = (row[numeric_cols[0]] / total * 100) if total > 0 else 0
            response += f"• **{row[categorical_cols[0]]}**: {row[numeric_cols[0]]:,.2f} ({pct:.1f}%)\n"
        
        result["response_text"] = response
        result["dataframe"] = dist_df
        result["chart_type"] = "pie"
        result["chart"] = (numeric_cols[0], categorical_cols[0])
        
        return result
    
    def _handle_generic(self, query: str, result: Dict) -> Dict:
        """Handle generic queries using keyword matching"""
        # Search for mentioned column names
        mentioned_cols = self._find_mentioned_columns(query)
        
        if mentioned_cols:
            response = f"📌 **Searching for: {', '.join(mentioned_cols)}**\n\n"
            search_df = self.df[mentioned_cols].head(10)
            response += f"Showing first 10 rows with selected columns.\n"
            result["response_text"] = response
            result["dataframe"] = search_df
        else:
            result["response_text"] = "ℹ️ **General Data View**\n\nShowing first 10 rows of data"
            result["dataframe"] = self.df.head(10)
        
        return result

    def _handle_category_sum(self, query: str, result: Dict) -> Dict:
        # delegate to the more general handler so answers are always concise
        return self._handle_specific_sum(query, result)

    def _handle_specific_sum(self, query: str, result: Dict) -> Dict:
        """Generic handler for sum requests with a filter.
        See class doc above for examples.  Only numeric total is returned.
        """
        # extract filter type and value
        filt = re.search(
            r"(?:for|in)\s+(?:the\s+)?(category|product|model)\s+([A-Za-z0-9_\- ]+)",
            query,
            re.IGNORECASE,
        )
        if not filt:
            result["response_text"] = "❌ Could not parse filter from query."
            result["error"] = True
            return result
        filt_col = filt.group(1)
        filt_val = filt.group(2).strip()

        # find matching dataframe column containing filter value
        matched_col = None
        for col in self.df.columns:
            try:
                if self.df[col].astype(str).str.strip().str.lower().eq(filt_val.lower()).any():
                    matched_col = col
                    break
            except Exception:
                continue
        if matched_col is None:
            result["response_text"] = f"❌ {filt_col} '{filt_val}' not found in any column."
            result["error"] = True
            return result

        # attempt to determine column to sum from query
        sum_match = re.search(
            r"sum(?: of)?\s+([A-Za-z0-9 _]+?)(?:\s+for|\s+in|$)",
            query,
            re.IGNORECASE,
        )
        sum_col = None
        if sum_match:
            candidate = sum_match.group(1).strip()
            candidate = re.sub(r"\bcolumn\b", "", candidate, flags=re.IGNORECASE).strip()
            for col in self.df.columns:
                if col.lower() == candidate.lower():
                    sum_col = col
                    break
            if sum_col is None:
                for col in self.df.columns:
                    if candidate.lower() in col.lower():
                        sum_col = col
                        break

        # if no sum_col yet, fall back to numeric detection
        numeric_cols = self.engine.detect_numeric_columns()
        if not numeric_cols:
            for col in self.df.columns:
                cleaned = self.df[col].astype(str).str.replace(r"[^0-9\.\-]", "", regex=True)
                conv = pd.to_numeric(cleaned, errors="coerce")
                if conv.notna().sum() > 0:
                    numeric_cols.append(col)
        if not numeric_cols:
            result["response_text"] = "❌ No numeric column found to sum."
            result["error"] = True
            return result
        if sum_col is None:
            for c in numeric_cols:
                if "amount" in c.lower() or "total" in c.lower():
                    sum_col = c
                    break
            if sum_col is None:
                sum_col = numeric_cols[0]

        # compute cleaned sum
        cleaned = self.df[sum_col].astype(str).str.replace(r"[^0-9\.\-]", "", regex=True)
        series = pd.to_numeric(cleaned, errors="coerce")
        mask = self.df[matched_col].astype(str).str.strip().str.lower() == filt_val.lower()
        total = series[mask].sum()
        result["response_text"] = f"{total:,.2f}"
        result["dataframe"] = self.df[mask]
        return result
    
    def _extract_filters(self, query: str) -> List[Tuple[str, str, float]]:
        """Extract filter criteria from query string"""
        filters = []
        
        # Pattern: "Column > 100" or "Qty>100"
        pattern = r"([A-Za-z0-9_ ]+?)\s*(>=|<=|>|<|==|=)\s*([-+]?[0-9]*\.?[0-9]+)"
        
        for match in re.finditer(pattern, query):
            col_name = match.group(1).strip()
            operator = match.group(2)
            value = float(match.group(3))
            
            # Find matching column
            matched_col = self._find_closest_column(col_name)
            if matched_col:
                filters.append((matched_col, operator, value))
        
        return filters
    
    def _find_mentioned_columns(self, query: str) -> List[str]:
        """Find column names mentioned in query"""
        mentioned = []
        query_lower = query.lower()
        
        for col in self.df.columns:
            if col.lower() in query_lower or col.replace("_", " ").lower() in query_lower:
                mentioned.append(col)
        
        return mentioned
    
    def _find_closest_column(self, col_name: str) -> Optional[str]:
        """Find closest matching column name (case-insensitive substring match)"""
        col_lower = col_name.lower().strip()
        
        # Exact match
        for col in self.df.columns:
            if col.lower() == col_lower:
                return col
        
        # Substring match
        for col in self.df.columns:
            if col_lower in col.lower() or col.lower() in col_lower:
                return col
        
        return None
    
    def get_quick_suggestions(self) -> List[str]:
        """Get quick action suggestions based on data structure"""
        suggestions = []
        
        categorical_cols = self.engine.detect_categorical_columns()
        numeric_cols = self.engine.detect_numeric_columns()
        date_cols = self.engine.detect_date_columns()
        
        if categorical_cols and numeric_cols:
            suggestions.append(f"📊 Rank by {numeric_cols[0]}")
            suggestions.append(f"📈 Compare {categorical_cols[0]}")
        
        if date_cols and numeric_cols:
            suggestions.append(f"📉 Trend over {date_cols[0]}")
        
        suggestions.append("📋 Show Overview")
        
        return suggestions
