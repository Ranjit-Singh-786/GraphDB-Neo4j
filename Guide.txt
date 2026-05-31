1.  RESEARCH_1.PY

I built an LLM-based pipeline that converts unstructured text into a structured knowledge graph using custom node and relationship schemas.
I implemented validation and safe parsing logic to clean LLM-generated JSON and remove invalid relationships with missing nodes.
I designed a Neo4j integration layer to automatically create graph nodes and relationships in the database using Cypher queries.
The system enables automated knowledge graph generation from natural language text for GraphRAG