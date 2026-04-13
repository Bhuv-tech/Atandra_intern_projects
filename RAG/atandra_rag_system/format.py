with open('c:\\Users\\bhuva\\OneDrive\\Desktop\\Atandra_Internship\\RAG\\atandra_rag_system\\schema_output_utf8.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

chunk_out = ""
sql_monitor_out = ""
tables = []
for line in lines:
    if ':' in line:
        t, c = line.split(':', 1)
        t = t.strip()
        tables.append(t)
        cols_str = c.strip()
        cols_list = [f'"{col.strip()}"' for col in c.split(',')]
        
        # For chunk.py
        chunk_out += f'{t.upper()}_SCHEMA_CHUNK = f"TABLE: {{SCHEMA_NAME}}.{t}\\nCOLUMNS: {cols_str}"\n'
        
        # For sql_monitor.py
        sql_monitor_out += f'    "{t}": {{\n        {", ".join(cols_list)}\n    }},\n'

with open('c:\\Users\\bhuva\\OneDrive\\Desktop\\Atandra_Internship\\RAG\\atandra_rag_system\\replacement_texts.txt', 'w', encoding='utf-8') as f:
    f.write("=== CHUNK ===\n" + chunk_out + "\n=== SQL MONITOR ===\n" + sql_monitor_out)
