# Example Cypher queries
Run these in Neo4j Browser or the Aura Query tool against the loaded graph.

## Total nodes and relationships

```cypher
MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes, count(r) AS relationships
```

## Nodes per label

```cypher
MATCH (n) UNWIND labels(n) AS label WITH label WHERE label <> 'Fact' RETURN label, count(*) AS nodes ORDER BY nodes DESC
```

## Everything the graph knows about one condition (with sources)

```cypher
MATCH (c:Condition {name:'Dengue fever'})-[r]->(x) WHERE type(r) <> 'DESCRIBED_IN' OPTIONAL MATCH (x)-[:SOURCE]->(p:Page) RETURN type(r) AS relation, coalesce(x.text, x.name, x.code) AS fact, p.url AS source LIMIT 25
```

## Drug regimens for a condition

```cypher
MATCH (c:Condition)-[:HAS_TREATMENT]->(t:Treatment)-[:USES_DRUG]->(d:Drug) WHERE toLower(c.name) CONTAINS 'scrub typhus' RETURN d.name AS drug, t.dose AS dose, t.route AS route, t.duration AS duration, t.indication AS indication
```

## Which conditions use a given drug (cross-guideline)

```cypher
MATCH (d:Drug {name:'Doxycycline'})<-[:USES_DRUG]-(:Treatment)<-[:HAS_TREATMENT]-(c:Condition) RETURN DISTINCT c.name AS condition ORDER BY condition LIMIT 25
```

## Referral criteria and their guideline page

```cypher
MATCH (c:Condition)-[:HAS_REFERRAL_CRITERION]->(f)-[:SOURCE]->(p:Page)-[:PAGE_OF]->(g:Guideline) WHERE toLower(c.name) CONTAINS 'acute kidney injury' RETURN f.statement AS referral_criterion, g.title AS guideline, p.page_no AS page
```

## Guidelines per specialty

```cypher
MATCH (g:Guideline)-[:IN_SPECIALTY]->(s:Specialty) RETURN s.name AS specialty, count(g) AS guidelines ORDER BY guidelines DESC
```

## Vector search (top facts similar to a node's embedding)

```cypher
MATCH (seed:Condition {name:'Dengue fever'}) CALL db.index.vector.queryNodes('fact_embedding', 5, seed.embedding) YIELD node, score RETURN node.text AS fact, round(score,3) AS score
```
