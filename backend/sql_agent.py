import re
from typing import Dict, Any, List, Tuple
from sqlalchemy import create_engine, MetaData, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

class SQLAgent:
    def __init__(self):
        self.engine: Engine = None
        self.metadata: MetaData = None
        self.db_uri: str = None
        self.extra_context: str = ""
        
    def connect(self, db_uri: str, extra_context: str = "") -> str:
        """Connect to a database via SQLAlchemy URI and reflect schema."""
        try:
            self.engine = create_engine(db_uri)
            self.metadata = MetaData()
            self.metadata.reflect(bind=self.engine)
            self.db_uri = db_uri
            self.extra_context = extra_context
            return f"Successfully connected to database with {len(self.metadata.tables)} tables."
        except Exception as e:
            raise RuntimeError(f"Database connection failed: {e}")

    def get_schema_context(self) -> str:
        """Generate a text representation of the DB schema to feed to the LLM."""
        if not self.metadata or not self.engine:
            return "No database connected."
            
        schema = []
        if self.extra_context:
            schema.append(f"## Additional Documentation\n{self.extra_context}\n")
            
        for table_name, table in self.metadata.tables.items():
            cols = []
            for col in table.columns:
                col_type = str(col.type)
                pk_mark = "(PRIMARY KEY)" if col.primary_key else ""
                cols.append(f"    - {col.name} {col_type} {pk_mark}")
            schema.append(f"Table: {table_name}\n" + "\n".join(cols))
            
        return "\n\n".join(schema)

    def clean_sql(self, query: str) -> str:
        """Clean LLM-generated SQL by removing markdown markers and extra chatter."""
        # 1. Remove markdown code blocks if present
        query = re.sub(r'```sql\s*', '', query, flags=re.IGNORECASE)
        query = re.sub(r'```\s*', '', query)
        
        # 2. Find the first SELECT and the last (optional) semicolon
        match = re.search(r'(SELECT.*)', query, re.IGNORECASE | re.DOTALL)
        if match:
            query = match.group(1)
        
        # 3. Basic whitespace cleanup
        query = query.strip()
        return query

    def is_safe_query(self, query: str) -> Tuple[bool, str]:
        """Strictly validate that the query is read-only (SELECT)."""
        clean_query = self.clean_sql(query)
        if not clean_query:
            return False, "Error: Could not extract a valid SQL query from the response."
            
        # Strip comments for safety analysis
        analysis_query = re.sub(r'--.*$', '', clean_query, flags=re.MULTILINE)
        analysis_query = re.sub(r'/\*.*?\*/', '', analysis_query, flags=re.DOTALL)
        analysis_query = analysis_query.strip().upper()
        
        # Check explicit start
        if not analysis_query.startswith("SELECT"):
            return False, "Security Error: Only SELECT queries are permitted."
            
        # Check for multiple statements
        parts = [p.strip() for p in analysis_query.split(';') if p.strip()]
        if len(parts) > 1:
            return False, "Security Error: Multiple SQL statements are not allowed."
            
        # Forbidden keywords
        forbidden = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "REPLACE", "CREATE", "GRANT", "REVOKE"]
        for kw in forbidden:
            if re.search(r'\b' + kw + r'\b', analysis_query):
                return False, f"Security Error: Forbidden keyword '{kw}' detected. Only read operations allowed."

        return True, ""

    def execute_query(self, query: str, limit: int = 100) -> str:
        """Execute a validated query and format results."""
        if not self.engine:
            return "Error: No database connected."
            
        # First clean the query
        cleaned_query = self.clean_sql(query)
        
        is_safe, err_msg = self.is_safe_query(cleaned_query)
        if not is_safe:
            return err_msg
            
        # Enforce limit implicitly if not present
        exec_query = cleaned_query
        if "LIMIT " not in exec_query.upper():
            exec_query = f"{exec_query.rstrip(';')} LIMIT {limit};"
            
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(exec_query))
                rows = result.fetchall()
                cols = result.keys()
                
                if not rows:
                    return "Result: No rows found."
                    
                output = []
                for row in rows:
                    row_dict = dict(zip(cols, row))
                    output.append(str(row_dict))
                    
                res_str = "\n".join(output)
                if len(res_str) > 8000:
                    res_str = res_str[:8000] + "\n... (truncated)"
                return f"Execution successful. Returned {len(rows)} rows:\n{res_str}"
                
        except SQLAlchemyError as e:
            err_str = str(e).lower()
            # If it's a "no such column" error, try to provide help
            if "no such column" in err_str or "unknown column" in err_str:
                # Find which table was involved
                for table_name in self.metadata.tables.keys():
                    if table_name.lower() in cleaned_query.lower():
                        table = self.metadata.tables[table_name]
                        available = [c.name for c in table.columns]
                        return f"Execution Error: Missing column in table '{table_name}'. Available columns are: {', '.join(available)}"
            
            return f"Execution Error: {str(e.__class__.__name__)} - {str(e)}"
