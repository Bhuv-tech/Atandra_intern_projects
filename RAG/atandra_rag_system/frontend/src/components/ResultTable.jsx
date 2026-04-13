import React, { useState, useMemo } from "react";
import { Download, Search, ArrowUp, ArrowDown, ArrowUpDown, Maximize2, Minimize2 } from "lucide-react";

export default function ResultTable({ data }) {
  const [searchTerm, setSearchTerm] = useState("");
  const [sortConfig, setSortConfig] = useState({ key: null, direction: 'asc' });
  const [isExpanded, setIsExpanded] = useState(false);

  if (!data || data.length === 0) return null;

  const headers = Object.keys(data[0]);

  // Handle Sorting
  const requestSort = (key) => {
    let direction = 'asc';
    if (sortConfig.key === key && sortConfig.direction === 'asc') {
      direction = 'desc';
    }
    setSortConfig({ key, direction });
  };

  // Filter and Sort Data
  const processedData = useMemo(() => {
    let items = [...data];
    
    // Filter
    if (searchTerm) {
      items = items.filter(row => 
        Object.values(row).some(val => 
          String(val).toLowerCase().includes(searchTerm.toLowerCase())
        )
      );
    }

    // Sort
    if (sortConfig.key) {
      items.sort((a, b) => {
        const aVal = a[sortConfig.key];
        const bVal = b[sortConfig.key];
        
        if (aVal < bVal) return sortConfig.direction === 'asc' ? -1 : 1;
        if (aVal > bVal) return sortConfig.direction === 'asc' ? 1 : -1;
        return 0;
      });
    }

    return items;
  }, [data, searchTerm, sortConfig]);

  // Handle Truncation
  const shouldTruncate = processedData.length > 10;
  const renderedData = (!isExpanded && shouldTruncate) 
    ? processedData.slice(0, 10) 
    : processedData;

  // Export to CSV
  const downloadCSV = () => {
    const csvRows = [
      headers.join(','),
      ...processedData.map(row => 
        headers.map(h => {
          const val = row[h];
          return typeof val === 'string' ? `"${val.replace(/"/g, '""')}"` : val;
        }).join(',')
      )
    ];
    
    const blob = new Blob([csvRows.join('\n')], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.setAttribute('href', url);
    a.setAttribute('download', `query_results_${new Date().toISOString().slice(0,10)}.csv`);
    a.click();
  };

  return (
    <div className="mt-4 flex flex-col gap-3">
      {/* Table Actions Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-1">
        <div className="relative flex-1 min-w-[200px] max-w-sm">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400" />
          <input
            type="text"
            placeholder="Search results..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-9 pr-4 py-1.5 text-sm bg-white border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-cyan-500/20 focus:border-cyan-500 transition shadow-sm"
          />
        </div>
        
        <div className="flex items-center gap-2">
          {shouldTruncate && (
            <button
              onClick={() => setIsExpanded(!isExpanded)}
              className={`flex items-center gap-2 px-3 py-1.5 text-xs font-semibold rounded-lg transition shadow-sm active:scale-95 border ${
                isExpanded 
                  ? "bg-cyan-50 border-cyan-200 text-cyan-700 hover:bg-cyan-100" 
                  : "bg-white border-slate-200 text-slate-600 hover:bg-slate-50 hover:text-cyan-600"
              }`}
            >
              {isExpanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
              {isExpanded ? "Minimize Table" : "View Full Table"}
            </button>
          )}

          <button
            onClick={downloadCSV}
            className="flex items-center gap-2 px-3 py-1.5 text-xs font-semibold text-slate-600 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 hover:text-cyan-600 transition shadow-sm active:scale-95"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </button>
        </div>
      </div>

      {/* Table Container - Scrollable Box */}
      <div className={`overflow-auto border border-slate-200 rounded-xl shadow-sm bg-white scrollbar-thin scrollbar-thumb-slate-200 scrollbar-track-transparent transition-all duration-300 ${
        isExpanded ? "max-h-[800px]" : "max-h-[500px]"
      }`}>
        <table className="w-full text-sm text-left border-collapse">
          <thead className="bg-slate-50/80 text-slate-700 backdrop-blur-sm sticky top-0 border-b border-slate-200 z-10">
            <tr>
              {headers.map((h, i) => (
                <th 
                  key={i} 
                  onClick={() => requestSort(h)}
                  className="px-4 py-3 font-semibold whitespace-nowrap cursor-pointer hover:bg-slate-100 transition group select-none"
                >
                  <div className="flex items-center gap-2">
                    {h.replace(/_/g, " ").toUpperCase()}
                    {sortConfig.key === h ? (
                      sortConfig.direction === 'asc' ? <ArrowUp className="w-3.5 h-3.5 text-cyan-600" /> : <ArrowDown className="w-3.5 h-3.5 text-cyan-600" />
                    ) : (
                      <ArrowUpDown className="w-3.5 h-3.5 text-slate-300 opacity-0 group-hover:opacity-100 transition" />
                    )}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {renderedData.length > 0 ? (
              renderedData.map((row, rowIndex) => (
                <tr 
                  key={rowIndex} 
                  className="border-b border-slate-50 last:border-0 hover:bg-cyan-50/30 transition group"
                >
                  {headers.map((h, colIndex) => {
                    const cellValue = row[h];
                    const formatVal = typeof cellValue === 'number' 
                      ? Number.isInteger(cellValue) ? cellValue : cellValue.toFixed(2)
                      : cellValue;
                      
                    return (
                      <td key={colIndex} className="px-4 py-2.5 text-slate-600 whitespace-nowrap group-hover:text-cyan-900 transition font-medium">
                        {formatVal}
                      </td>
                    );
                  })}
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan={headers.length} className="px-4 py-12 text-center text-slate-400 italic font-medium">
                  No matching records found
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      
      {/* Row Count Footer */}
      <div className="flex items-center justify-between px-2">
        <div className="text-[11px] text-slate-400 font-black uppercase tracking-widest">
          {processedData.length > renderedData.length 
            ? `Showing first 10 of ${processedData.length} records` 
            : `Showing all ${processedData.length} records`}
        </div>
        
        {!isExpanded && shouldTruncate && (
          <button 
            onClick={() => setIsExpanded(true)}
            className="text-[11px] text-cyan-600 font-black uppercase tracking-widest hover:underline active:scale-95 transition-transform"
          >
            + {processedData.length - 10} more records (Click to view)
          </button>
        )}
      </div>
    </div>
  );
}
