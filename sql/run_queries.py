import sqlite3
import pandas as pd

connection = sqlite3.connect("data/tataplay.db")

with open("sql/queries.sql", "r") as file:
    queries = file.read().split(";")

for i, query in enumerate(queries, start=1):
    if query.strip():
        print("\nQUERY", i)
        result = pd.read_sql_query(query, connection)
        print(result)

connection.close()