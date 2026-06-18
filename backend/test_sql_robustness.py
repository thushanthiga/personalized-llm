import sys
import os
from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, text

# Add the current directory to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sql_agent import SQLAgent

def test_robustness():
    # 1. Setup a dummy SQLite database for testing
    db_uri = "sqlite:///test_robustness.sqlite"
    engine = create_engine(db_uri)
    metadata = MetaData()
    vacancies = Table('vacancies', metadata,
        Column('id', Integer, primary_key=True),
        Column('title', String),
        Column('company_id', Integer)
    )
    metadata.create_all(engine)
    
    # Insert some dummy data
    with engine.connect() as conn:
        conn.execute(text("INSERT INTO vacancies (title, company_id) VALUES ('Engineer', 1)"))
        conn.execute(text("INSERT INTO vacancies (title, company_id) VALUES ('Manager', 2)"))
        conn.commit()

    agent = SQLAgent()
    agent.connect(db_uri)
    
    print("--- Test 1: Code block cleaning ---")
    query_with_blocks = "```sql\nSELECT COUNT(*) FROM vacancies;\n```"
    res = agent.execute_query(query_with_blocks)
    print(f"Input: {query_with_blocks}")
    print(f"Result: {res}")
    assert "Returned 1 rows" in res # Because it returns a list with one row count dict
    
    print("\n--- Test 2: Preamble cleaning ---")
    query_with_preamble = "Sure, I can help. The query is SELECT title FROM vacancies"
    res = agent.execute_query(query_with_preamble)
    print(f"Input: {query_with_preamble}")
    print(f"Result: {res}")
    assert "Engineer" in res
    
    print("\n--- Test 3: Missing column help ---")
    query_wrong_col = "SELECT vacancy_id FROM vacancies"
    res = agent.execute_query(query_wrong_col)
    print(f"Input: {query_wrong_col}")
    print(f"Result: {res}")
    assert "Available columns are: id, title, company_id" in res
    
    print("\n--- All Tests Passed! ---")
    # Cleanup
    os.remove("test_robustness.sqlite")

if __name__ == "__main__":
    try:
        test_robustness()
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
