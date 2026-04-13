"""
Excel Engine for Analytics
Handles Excel parsing, data cleaning, filtering, ranking, aggregation, and visualization
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from typing import List, Dict, Tuple, Any, Optional
from haystack import Document
import io
import warnings


class ExcelEngine:
    """Parse, analyze, and visualize Excel data with analytics functions"""
    
    def __init__(self, file_path: str):
        """
        Initialize Excel engine with a file path.
        
        Args:
            file_path: Path to the Excel or CSV file
        """
        try:
            self.file_name = file_path
            
            # Check if CSV or Excel
            if file_path.lower().endswith('.csv'):
                self.df = pd.read_csv(file_path)
                self.sheet_names = ['CSV']
                self.current_sheet = 'CSV'
            else:
                # Try to read all sheets
                self.excel_file = pd.ExcelFile(file_path, engine='openpyxl')
                self.sheet_names = self.excel_file.sheet_names
                
                # Load the first sheet by default
                self.df = pd.read_excel(file_path, sheet_name=0, engine='openpyxl')
                self.current_sheet = self.sheet_names[0]
            
            # Clean data
            self._clean_data()
            self.columns_info = self._get_columns_info()
            
        except Exception as e:
            # Fallback for unrecognized formats or missing headers
            try:
                # Last resort: try reading as CSV even if extension is missing/different
                self.df = pd.read_csv(file_path)
                self.sheet_names = ['Data']
                self.current_sheet = 'Data'
                self._clean_data()
                self.columns_info = self._get_columns_info()
            except:
                raise ValueError(f"Error loading file: {str(e)}")
    
    def _clean_data(self):
        """Clean and prepare data"""
        # Remove completely empty rows
        self.df = self.df.dropna(how='all')
        
        # Strip whitespace from string columns
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                self.df[col] = self.df[col].astype(str).str.strip()
        
        # Convert to appropriate dtypes
        for col in self.df.columns:
            # Try to convert to numeric
            if self.df[col].dtype == 'object':
                try:
                    numeric_vals = pd.to_numeric(self.df[col], errors='coerce')
                    if numeric_vals.notna().sum() > len(self.df) * 0.5:  # >50% numeric
                        self.df[col] = numeric_vals
                except:
                    pass
    
    def _get_columns_info(self) -> str:
        """Get information about columns in the dataset"""
        info_lines = []
        for col in self.df.columns:
            dtype = str(self.df[col].dtype)
            info_lines.append(f"- {col} ({dtype})")
        return "\n".join(info_lines)
    
    def get_sheet_names(self) -> List[str]:
        """Get list of available sheet names"""
        return self.sheet_names
    
    def load_sheet(self, sheet_name: str):
        """Load a specific sheet"""
        if self.file_name.lower().endswith('.csv'):
            return # CSV only has one "sheet"
            
        if sheet_name not in self.sheet_names:
            raise ValueError(f"Sheet '{sheet_name}' not found")
            
        self.df = pd.read_excel(self.file_name, sheet_name=sheet_name, engine='openpyxl')
        self.current_sheet = sheet_name
        self._clean_data()
    
    def create_documents(self) -> List[Document]:
        """Convert Excel rows into Haystack documents for RAG"""
        documents = []
        
        # Add metadata document
        metadata_doc = Document(
            content=f"Dataset: {len(self.df)} rows, {len(self.df.columns)} columns\n"
                    f"Columns: {', '.join(self.df.columns)}\n"
                    f"Sheet: {self.current_sheet}",
            meta={"type": "metadata"}
        )
        documents.append(metadata_doc)
        
        # Add sample rows
        sample_size = min(100, len(self.df))
        for idx in range(0, len(self.df), max(1, len(self.df) // sample_size)):
            row = self.df.iloc[idx]
            row_text = " | ".join([f"{col}: {row[col]}" for col in self.df.columns])
            doc = Document(
                content=row_text,
                meta={"row_index": idx, "type": "data_row"}
            )
            documents.append(doc)
        
        return documents
    
    def get_overview(self) -> Dict[str, Any]:
        """
        Get overview/summary of the data
        
        Returns:
            Dict with summary statistics
        """
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        summary = {
            "total_rows": len(self.df),
            "total_columns": len(self.df.columns),
            "columns": list(self.df.columns),
            "numeric_stats": {},
            "categorical_summary": {}
        }
        
        # Numeric statistics
        for col in numeric_cols:
            summary["numeric_stats"][col] = {
                "min": float(self.df[col].min()),
                "max": float(self.df[col].max()),
                "mean": float(self.df[col].mean()),
                "median": float(self.df[col].median()),
                "sum": float(self.df[col].sum())
            }
        
        # Categorical summary
        for col in categorical_cols[:5]:  # Limit to first 5
            unique_count = self.df[col].nunique()
            summary["categorical_summary"][col] = {
                "unique_values": unique_count,
                "top_values": self.df[col].value_counts().head(3).to_dict()
            }
        
        return summary
    
    def rank_by_column(self, column: str, ascending: bool = False, top_n: int = 10) -> pd.DataFrame:
        """
        Rank data by a specific column
        
        Args:
            column: Column to rank by
            ascending: If False (default), rank descending (highest first)
            top_n: Number of top rows to return
            
        Returns:
            Ranked dataframe
        """
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found")
        
        ranked = self.df.sort_values(by=column, ascending=ascending).head(top_n)
        return ranked.reset_index(drop=True)
    
    def rank_by_aggregation(self, group_by: str, agg_column: str, agg_func: str = 'sum',
                           top_n: int = 10) -> pd.DataFrame:
        """
        Group by a column and rank by aggregation
        
        Args:
            group_by: Column to group by
            agg_column: Column to aggregate
            agg_func: Aggregation function ('sum', 'mean', 'max', 'min', 'count')
            top_n: Number of top groups to return
            
        Returns:
            Grouped and ranked dataframe
        """
        if group_by not in self.df.columns:
            raise ValueError(f"Group column '{group_by}' not found")
        if agg_column not in self.df.columns:
            raise ValueError(f"Aggregation column '{agg_column}' not found")
        
        grouped = self.df.groupby(group_by)[agg_column].agg(agg_func).reset_index()
        grouped.columns = [group_by, f"{agg_func.capitalize()}_{agg_column}"]
        grouped = grouped.sort_values(by=grouped.columns[1], ascending=False).head(top_n)
        
        return grouped.reset_index(drop=True)
    
    def filter_data(self, column: str, operator: str, value: Any) -> pd.DataFrame:
        """
        Filter data by column and operator
        
        Args:
            column: Column to filter
            operator: '>', '<', '>=', '<=', '==', '!='
            value: Value to compare
            
        Returns:
            Filtered dataframe
        """
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found")
        
        if operator == '>':
            return self.df[self.df[column] > value]
        elif operator == '<':
            return self.df[self.df[column] < value]
        elif operator == '>=':
            return self.df[self.df[column] >= value]
        elif operator == '<=':
            return self.df[self.df[column] <= value]
        elif operator == '==':
            return self.df[self.df[column] == value]
        elif operator == '!=':
            return self.df[self.df[column] != value]
        else:
            raise ValueError(f"Unknown operator: {operator}")
    
    def filter_by_value(self, column: str, values: List[Any]) -> pd.DataFrame:
        """
        Filter data by column values (IN operator)
        
        Args:
            column: Column to filter
            values: List of values to match
            
        Returns:
            Filtered dataframe
        """
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found")
        
        return self.df[self.df[column].isin(values)]
    
    def trend_analysis(self, time_column: str, value_column: str, 
                      group_by: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze trends over time
        
        Args:
            time_column: Column containing time/date
            value_column: Column with values to trend
            group_by: Optional column to group by (e.g., by branch)
            
        Returns:
            Dict with trend data
        """
        if time_column not in self.df.columns:
            raise ValueError(f"Time column '{time_column}' not found")
        if value_column not in self.df.columns:
            raise ValueError(f"Value column '{value_column}' not found")
        
        df_sorted = self.df.sort_values(by=time_column)
        
        if group_by:
            if group_by not in self.df.columns:
                raise ValueError(f"Group column '{group_by}' not found")
            trends = df_sorted.groupby([time_column, group_by])[value_column].sum().reset_index()
        else:
            trends = df_sorted.groupby(time_column)[value_column].sum().reset_index()
        
        return trends
    
    def create_bar_chart(self, x_col: str, y_col: str, title: str = "") -> go.Figure:
        """Create a bar chart"""
        fig = px.bar(
            self.df,
            x=x_col,
            y=y_col,
            title=title or f"{y_col} by {x_col}",
            labels={x_col: x_col, y_col: y_col},
            color=y_col,
            color_continuous_scale="Viridis"
        )
        fig.update_layout(showlegend=False, height=400)
        return fig
    
    def create_line_chart(self, x_col: str, y_col: str, title: str = "") -> go.Figure:
        """Create a line chart"""
        fig = px.line(
            self.df.sort_values(by=x_col),
            x=x_col,
            y=y_col,
            title=title or f"{y_col} over {x_col}",
            labels={x_col: x_col, y_col: y_col},
            markers=True
        )
        fig.update_layout(height=400)
        return fig
    
    def create_scatter_chart(self, x_col: str, y_col: str, size_col: Optional[str] = None,
                            color_col: Optional[str] = None, title: str = "") -> go.Figure:
        """Create a scatter chart"""
        fig = px.scatter(
            self.df,
            x=x_col,
            y=y_col,
            size=size_col,
            color=color_col,
            title=title or f"{x_col} vs {y_col}",
            labels={x_col: x_col, y_col: y_col},
            hover_name=x_col
        )
        fig.update_layout(height=400)
        return fig
    
    def create_pie_chart(self, values_col: str, names_col: str, title: str = "") -> go.Figure:
        """Create a pie chart"""
        data = self.df.groupby(names_col)[values_col].sum().reset_index()
        fig = px.pie(
            data,
            values=values_col,
            names=names_col,
            title=title or f"{values_col} by {names_col}"
        )
        fig.update_layout(height=400)
        return fig
    
    def create_bubble_chart(self, df: pd.DataFrame, x_col: str, y_col: str,
                           size_col: str, color_col: str, title: str = "") -> go.Figure:
        """Create a bubble chart for grouped data"""
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            size=size_col,
            color=color_col,
            title=title or f"{y_col} vs {x_col}",
            hover_name=df.index if hasattr(df.index, 'name') else None
        )
        fig.update_layout(height=400)
        return fig
    
    def get_summary_statistics(self, df: Optional[pd.DataFrame] = None) -> str:
        """Get human-readable summary statistics"""
        data = df if df is not None else self.df
        
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        summary = f"📊 Data Summary\n"
        summary += f"─────────────────────\n"
        summary += f"Total Records: {len(data):,}\n"
        summary += f"Total Columns: {len(data.columns)}\n\n"
        
        if len(numeric_cols) > 0:
            summary += f"Key Metrics:\n"
            for col in numeric_cols[:5]:
                summary += f"  • {col}:\n"
                summary += f"    - Min: {data[col].min():,.2f}\n"
                summary += f"    - Max: {data[col].max():,.2f}\n"
                summary += f"    - Avg: {data[col].mean():,.2f}\n"
                summary += f"    - Total: {data[col].sum():,.2f}\n"
        
        return summary
    
    def export_to_excel(self, df: pd.DataFrame, filename: str = "export.xlsx") -> bytes:
        """Export dataframe to Excel"""
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Data')
        return output.getvalue()
    
    def detect_numeric_columns(self) -> List[str]:
        """Get list of numeric columns"""
        return self.df.select_dtypes(include=[np.number]).columns.tolist()
    
    def detect_categorical_columns(self) -> List[str]:
        """Get list of categorical/object columns"""
        return self.df.select_dtypes(include=['object']).columns.tolist()
    
    def detect_date_columns(self) -> List[str]:
        """Try to detect date/datetime columns"""
        date_cols = []
        for col in self.df.columns:
            if pd.api.types.is_datetime64_any_dtype(self.df[col]):
                date_cols.append(col)
            elif self.df[col].dtype == 'object':
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        pd.to_datetime(self.df[col], dayfirst=True, errors='coerce', format='mixed')
                    date_cols.append(col)
                except:
                    pass
        return date_cols