import os
import asyncio
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

def wipe():
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    print("Wiping Neo4j DB...")
    driver.execute_query("MATCH (n) DETACH DELETE n")
    print("Done")
    driver.close()

if __name__ == '__main__':
    wipe()
