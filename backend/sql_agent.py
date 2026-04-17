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

    def is_safe_query(self, query: str) -> Tuple[bool, str]:
        """Strictly validate that the query is read-only (SELECT)."""
        clean_query = query.strip()
        if not clean_query:
            return False, "Empty query."
            
        # Strip comments that might hide malicious commands
        clean_query = re.sub(r'--.*$', '', clean_query, flags=re.MULTILINE)
        clean_query = re.sub(r'/\*.*?\*/', '', clean_query, flags=re.DOTALL)
        clean_query = clean_query.strip()
        
        # Check explicit start
        if not clean_query.upper().startswith("SELECT"):
            return False, "Security Error: Only SELECT queries are permitted."
            
        # Check for multiple statements separated by semicolon
        # We allow a semicolon at the very end, but nowhere else
        parts = [p.strip() for p in clean_query.split(';') if p.strip()]
        if len(parts) > 1:
            return False, "Security Error: Multiple SQL statements are not allowed."
            
        # Optional basic keyword block list just to be paranoid
        forbidden = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "REPLACE", "CREATE", "GRANT", "REVOKE"]
        upper_query = clean_query.upper()
        # Find exact word matches to avoid blocking 'select drop_column from...' if that happened
        for kw in forbidden:
            if re.search(r'\b' + kw + r'\b', upper_query):
                return False, f"Security Error: Forbidden keyword '{kw}' detected. Only read operations allowed."

        return True, ""

    def execute_query(self, query: str, limit: int = 100) -> str:
        """Execute a validated query and format results."""
        if not self.engine:
            return "Error: No database connected."
            
        is_safe, err_msg = self.is_safe_query(query)
        if not is_safe:
            return err_msg
            
        # Enforce limit implicitly if not present
        if "LIMIT " not in query.upper():
            query = f"{query.rstrip(';')} LIMIT {limit};"
            
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(query))
                rows = result.fetchall()
                cols = result.keys()
                
                if not rows:
                    return "Result: No rows found."
                    
                # Format as a simple markdown table-like structure or JSON
                # Returning JSON string is compact for LLM
                output = []
                for row in rows:
                    # Convert row to dict
                    row_dict = dict(zip(cols, row))
                    # simple string rep
                    output.append(str(row_dict))
                    
                # Truncate string if absolutely massive just in case
                res_str = "\n".join(output)
                if len(res_str) > 8000:
                    res_str = res_str[:8000] + "\n... (truncated)"
                return f"Execution successful. Returned {len(rows)} rows:\n{res_str}"
                
        except SQLAlchemyError as e:
            return f"Execution Error: {str(e.__class__.__name__)} - {str(e)}"
