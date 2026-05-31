from LLMGraphTransformer import LLMGraphTransformer
from LLMGraphTransformer.schema import GraphDocument, Node, NodeSchema, Relationship, RelationshipSchema
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from neo4j import GraphDatabase
from dotenv import load_dotenv
import json_repair
import os

load_dotenv()

# -----------------------------
# LLM SETUP
# -----------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# -----------------------------
# GRAPH SCHEMA
# -----------------------------
node_schemas = [
    NodeSchema(
        "Person",  # Node Type 
        ["name", "birth_year", "death_year", "nationality", "profession"],    # Node related properties
        "Represents an individual"    # Node description
    ),

    NodeSchema(
        "Organization",
        ["name", "founding_year", "industry"],
        "Represents a company or institution"
    ),

    NodeSchema(
        "Location",
        ["name"],
        "Represents a geographical location"
    ),

    NodeSchema(
        "Award",
        ["name", "field"],
        "Represents an award or recognition"
    )
]

relationship_schemas = [
                      # source    relat..       target 
    RelationshipSchema("Person", "SPOUSE_OF", "Person"),

    RelationshipSchema(
        "Person",
        "MEMBER_OF",
        "Organization",
        ["start_year", "end_year", "year"]
    ),

    RelationshipSchema(
        "Person",
        "AWARDED",
        "Award",
        ["year"]
    ),

    RelationshipSchema(
        "Person",
        "LOCATED_IN",
        "Location"
    ),

    RelationshipSchema(
        "Organization",
        "LOCATED_IN",
        "Location"
    )
]

additional_instructions = """
- all names must be extracted as uppercase
- relationship source and target values must exactly match an existing node id
- if a relationship source or target node is not present, omit that relationship
"""

# -----------------------------
# INPUT TEXT
# -----------------------------
text = """
Jigar, born in 1867, was a Polish and naturalised-French physicist and chemist.

Her husband, Radhey, was a co-winner of the Nobel Prize.

She became professor at the University of Paris. Radhey is also hold Btech from university of paris and it is founding_year in 1546
"""

# -----------------------------
# GRAPH TRANSFORMATION
# -----------------------------
llm_transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=node_schemas,
    allowed_relationships=relationship_schemas,
    additional_instructions=additional_instructions
)

document = Document(page_content=text)

def _clean_properties(properties):
    if not properties:
        return {}

    cleaned = {}
    for key, value in properties.items():
        if isinstance(value, list):
            if not value:
                continue
            cleaned[key] = value[0] if len(value) == 1 else value
        else:
            cleaned[key] = value
    return cleaned


def convert_to_graph_document_safely(transformer, document):
    raw_schema = transformer.chain.invoke({"input_text": document.page_content})
    raw_content = raw_schema if isinstance(raw_schema, str) else raw_schema.content
    parsed_json = json_repair.loads(raw_content)

    nodes = []
    node_map = {}
    for node_data in parsed_json.get("nodes", []):
        node = Node(
            id=node_data["id"],
            type=node_data.get("type", "Node"),
            properties=_clean_properties(node_data.get("properties", {})),
        )
        nodes.append(node)
        node_map[str(node.id).strip().lower()] = node

    relationships = []
    for rel_data in parsed_json.get("relationships", []):
        source_id = str(rel_data.get("source", "")).strip().lower()
        target_id = str(rel_data.get("target", "")).strip().lower()
        source_node = node_map.get(source_id)
        target_node = node_map.get(target_id)

        if source_node is None or target_node is None:
            print(
                "Skipping relationship with missing endpoint:",
                {
                    "source": rel_data.get("source"),
                    "target": rel_data.get("target"),
                    "type": rel_data.get("type"),
                },
            )
            continue

        relationships.append(
            Relationship(
                source=source_node,
                target=target_node,
                type=rel_data["type"],
                properties=_clean_properties(rel_data.get("properties", {})),
            )
        )

    nodes, relationships = transformer.graph_strict_mode_filtering(nodes, relationships)
    return GraphDocument(nodes=nodes, relationships=relationships, source=document)


graph_document = convert_to_graph_document_safely(llm_transformer, document)

print("\n========== NODES ==========")
for node in graph_document.nodes:
    print(node)

print("\n======= RELATIONSHIPS =======")
for rel in graph_document.relationships:
    print(rel)

# -----------------------------
# NEO4J CONNECTION
# -----------------------------
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def create_node(tx, node):
    """
    Create or merge node in Neo4j
    """

    label = node.type
    properties = node.properties

    # Use name as unique identifier
    name = properties.get("name")

    query = f"""
    MERGE (n:{label} {{name: $name}})
    SET n += $properties
    """

    tx.run(
        query,
        name=name,
        properties=properties
    )


def create_relationship(tx, rel):
    """
    Create relationship between nodes
    """

    source_label = rel.source.type
    target_label = rel.target.type

    source_name = rel.source.properties.get("name")
    target_name = rel.target.properties.get("name")

    rel_type = rel.type
    rel_props = rel.properties if rel.properties else {}

    query = f"""
    MATCH (a:{source_label} {{name: $source_name}})
    MATCH (b:{target_label} {{name: $target_name}})

    MERGE (a)-[r:{rel_type}]->(b)

    SET r += $rel_props
    """

    tx.run(
        query,
        source_name=source_name,
        target_name=target_name,
        rel_props=rel_props
    )

# -----------------------------
# EXPORT TO NEO4J
# -----------------------------
with driver.session() as session:

    # Create nodes
    for node in graph_document.nodes:
        session.execute_write(create_node, node)

    # Create relationships
    for rel in graph_document.relationships:
        session.execute_write(create_relationship, rel)

print("\nGraph exported to Neo4j successfully!")

driver.close()
