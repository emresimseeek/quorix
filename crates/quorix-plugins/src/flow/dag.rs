//! Flow Framework workflow template model, JSON (de)serialization, and topological DAG analysis.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use super::json::FlowJson;
use super::steps::is_known_step_type;

/// A complete Flow Framework workflow template.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkflowTemplate {
    /// Human-readable workflow template name.
    pub name: String,
    /// Optional template description.
    pub description: String,
    /// Flow Framework use case (for example `SEMANTIC_SEARCH`).
    pub use_case: String,
    /// OpenSearch template version metadata (string or `{template, compatibility}` object).
    pub version: FlowJson,
    /// Named workflow graphs (usually `"provision"` and optionally `"deprovision"`).
    pub workflows: BTreeMap<String, WorkflowGraph>,
}

impl WorkflowTemplate {
    /// Creates a template with version `"1.0.0"`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        use_case: impl Into<String>,
        workflows: BTreeMap<String, WorkflowGraph>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            use_case: use_case.into(),
            version: FlowJson::string("1.0.0"),
            workflows,
        }
    }

    /// Replaces the template version metadata.
    #[must_use]
    pub fn with_version(mut self, version: FlowJson) -> Self {
        self.version = version;
        self
    }

    /// Parses a template from a JSON value.
    pub fn from_json(value: &FlowJson) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "workflow template must be a JSON object".to_owned())?;

        // Accept `{ "template": { ... } }` envelopes used by some ingestion flows.
        if !obj.contains_key("name")
            && let Some(nested) = obj.get("template").and_then(FlowJson::as_object)
        {
            return Self::from_json(&FlowJson::Object(nested.clone()));
        }

        let name = obj
            .get("name")
            .and_then(FlowJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "workflow template requires a non-empty 'name'".to_owned())?
            .to_owned();
        let description = obj
            .get("description")
            .and_then(FlowJson::as_str)
            .unwrap_or("")
            .to_owned();
        let use_case = obj
            .get("use_case")
            .and_then(FlowJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("CUSTOM")
            .to_owned();
        let version = obj
            .get("version")
            .cloned()
            .unwrap_or_else(|| FlowJson::string("1.0.0"));
        let workflows_value = obj
            .get("workflows")
            .and_then(FlowJson::as_object)
            .ok_or_else(|| "workflow template requires a 'workflows' object".to_owned())?;
        if workflows_value.is_empty() {
            return Err("workflow template 'workflows' must not be empty".to_owned());
        }
        let mut workflows = BTreeMap::new();
        for (name, graph_value) in workflows_value {
            workflows.insert(name.clone(), WorkflowGraph::from_json(graph_value)?);
        }
        Ok(Self {
            name,
            description,
            use_case,
            version,
            workflows,
        })
    }

    /// Serializes the template back into Flow Framework JSON.
    #[must_use]
    pub fn to_json(&self) -> FlowJson {
        let mut obj = BTreeMap::new();
        obj.insert("name".to_owned(), FlowJson::string(&self.name));
        obj.insert(
            "description".to_owned(),
            FlowJson::string(&self.description),
        );
        obj.insert("use_case".to_owned(), FlowJson::string(&self.use_case));
        obj.insert("version".to_owned(), self.version.clone());
        let mut workflows = BTreeMap::new();
        for (name, graph) in &self.workflows {
            workflows.insert(name.clone(), graph.to_json());
        }
        obj.insert("workflows".to_owned(), FlowJson::Object(workflows));
        FlowJson::Object(obj)
    }

    /// Returns the named workflow graph if present.
    #[must_use]
    pub fn workflow(&self, name: &str) -> Option<&WorkflowGraph> {
        self.workflows.get(name)
    }

    /// Validates every workflow DAG (unique node ids, valid edges/previous-node references,
    /// acyclicity, and known step types).
    pub fn validate(&self) -> Result<(), String> {
        for (name, graph) in &self.workflows {
            let waves = graph
                .topological_waves()
                .map_err(|e| format!("workflow '{name}': {e}"))?;
            let _ = waves;
            for node in &graph.nodes {
                if !is_known_step_type(&node.r#type) {
                    return Err(format!(
                        "workflow '{name}' node '{}' references unknown step type '{}'",
                        node.id, node.r#type
                    ));
                }
            }
        }
        if !self.workflows.contains_key("provision") {
            return Err("workflow template must contain a 'provision' workflow".to_owned());
        }
        Ok(())
    }
}

/// A single named workflow graph (`provision`, `deprovision`, ...).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct WorkflowGraph {
    /// Nodes belonging to this workflow graph.
    pub nodes: Vec<WorkflowNode>,
    /// Directed dependency edges (`source` must finish before `dest` starts).
    pub edges: Vec<WorkflowEdge>,
}

impl WorkflowGraph {
    /// Creates a workflow graph from explicit nodes and edges.
    #[must_use]
    pub fn new(nodes: Vec<WorkflowNode>, edges: Vec<WorkflowEdge>) -> Self {
        Self { nodes, edges }
    }

    /// Parses a workflow graph from JSON.
    pub fn from_json(value: &FlowJson) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "workflow graph must be a JSON object".to_owned())?;
        let nodes_arr = obj
            .get("nodes")
            .and_then(FlowJson::as_array)
            .ok_or_else(|| "workflow graph requires a 'nodes' array".to_owned())?;
        let mut nodes = Vec::with_capacity(nodes_arr.len());
        for node_value in nodes_arr {
            nodes.push(WorkflowNode::from_json(node_value)?);
        }
        let edges_arr = match obj.get("edges") {
            Some(v) => v
                .as_array()
                .ok_or_else(|| "workflow graph 'edges' must be an array".to_owned())?,
            None => &[],
        };
        let mut edges = Vec::with_capacity(edges_arr.len());
        for edge_value in edges_arr {
            edges.push(WorkflowEdge::from_json(edge_value)?);
        }

        // Normalize `previous_node_inputs` allowing either `{prev_node: input_key}` (standard)
        // or `{input_key: prev_node}` plus a plain array of previous node ids.
        let node_ids: BTreeSet<String> = nodes.iter().map(|n| n.id.clone()).collect();
        for (idx, node_value) in nodes_arr.iter().enumerate() {
            let Some(prev) = node_value.get("previous_node_inputs") else {
                continue;
            };
            let normalized = match prev {
                FlowJson::Object(map) => {
                    let mut out = BTreeMap::new();
                    for (k, v) in map {
                        let input = v.as_str().ok_or_else(|| {
                            format!(
                                "node '{}' previous_node_inputs values must be strings",
                                nodes[idx].id
                            )
                        })?;
                        if node_ids.contains(k) {
                            out.insert(k.clone(), input.to_owned());
                        } else if node_ids.contains(input) {
                            out.insert(input.to_owned(), k.clone());
                        } else {
                            out.insert(k.clone(), input.to_owned());
                        }
                    }
                    out
                }
                FlowJson::Array(items) => {
                    let mut out = BTreeMap::new();
                    for item in items {
                        let prev_id = item
                            .as_str()
                            .ok_or_else(|| {
                                format!(
                                    "node '{}' previous_node_inputs array must contain strings",
                                    nodes[idx].id
                                )
                            })?
                            .to_owned();
                        out.insert(prev_id, "resource_id".to_owned());
                    }
                    out
                }
                FlowJson::Null => BTreeMap::new(),
                _ => {
                    return Err(format!(
                        "node '{}' previous_node_inputs must be an object or array",
                        nodes[idx].id
                    ));
                }
            };
            nodes[idx].previous_node_inputs = normalized;
        }
        Ok(Self { nodes, edges })
    }

    /// Serializes this graph into Flow Framework JSON.
    #[must_use]
    pub fn to_json(&self) -> FlowJson {
        let nodes = self
            .nodes
            .iter()
            .map(WorkflowNode::to_json)
            .collect::<Vec<_>>();
        let edges = self
            .edges
            .iter()
            .map(WorkflowEdge::to_json)
            .collect::<Vec<_>>();
        let mut obj = BTreeMap::new();
        obj.insert("nodes".to_owned(), FlowJson::Array(nodes));
        obj.insert("edges".to_owned(), FlowJson::Array(edges));
        FlowJson::Object(obj)
    }

    /// Computes level-by-level topological waves using Kahn's algorithm.
    ///
    /// Dependencies include explicit `edges` plus any `previous_node_inputs` references so
    /// downstream nodes always execute after the nodes whose outputs they consume.
    /// Independent nodes at the same level form one parallel execution wave.
    pub fn topological_waves(&self) -> Result<Vec<Vec<String>>, String> {
        let n = self.nodes.len();
        let mut index_by_id: BTreeMap<&str, usize> = BTreeMap::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.id.trim().is_empty() {
                return Err("workflow node id must not be empty".to_owned());
            }
            if index_by_id.insert(node.id.as_str(), idx).is_some() {
                return Err(format!("duplicate workflow node id '{}'", node.id));
            }
        }

        let mut edge_set: BTreeSet<(usize, usize)> = BTreeSet::new();
        for edge in &self.edges {
            let source = *index_by_id.get(edge.source.as_str()).ok_or_else(|| {
                format!(
                    "workflow edge references unknown source node '{}'",
                    edge.source
                )
            })?;
            let dest = *index_by_id.get(edge.dest.as_str()).ok_or_else(|| {
                format!("workflow edge references unknown dest node '{}'", edge.dest)
            })?;
            if source == dest {
                return Err(format!(
                    "workflow DAG contains a cycle: self-edge on node '{}'",
                    edge.source
                ));
            }
            edge_set.insert((source, dest));
        }
        for (idx, node) in self.nodes.iter().enumerate() {
            for prev_id in node.previous_node_inputs.keys() {
                let prev = *index_by_id.get(prev_id.as_str()).ok_or_else(|| {
                    format!(
                        "node '{}' previous_node_inputs references unknown node '{}'",
                        node.id, prev_id
                    )
                })?;
                if prev == idx {
                    return Err(format!(
                        "workflow DAG contains a cycle: node '{}' references itself",
                        node.id
                    ));
                }
                edge_set.insert((prev, idx));
            }
        }

        let mut adjacency = vec![Vec::new(); n];
        let mut indegree = vec![0usize; n];
        for &(source, dest) in &edge_set {
            adjacency[source].push(dest);
            indegree[dest] += 1;
        }
        for neighbors in &mut adjacency {
            neighbors.sort_unstable();
        }

        let mut current: Vec<usize> = (0..n).filter(|&idx| indegree[idx] == 0).collect();
        let mut waves: Vec<Vec<String>> = Vec::new();
        let mut processed = 0usize;
        while !current.is_empty() {
            let mut next: Vec<usize> = Vec::new();
            for &node_idx in &current {
                processed += 1;
                for &neighbor in &adjacency[node_idx] {
                    indegree[neighbor] -= 1;
                    if indegree[neighbor] == 0 {
                        next.push(neighbor);
                    }
                }
            }
            next.sort_unstable();
            next.dedup();
            waves.push(
                current
                    .iter()
                    .map(|&idx| self.nodes[idx].id.clone())
                    .collect(),
            );
            current = next;
        }
        if processed != n {
            return Err(format!(
                "workflow DAG contains a cycle affecting {} node(s)",
                n - processed
            ));
        }
        Ok(waves)
    }

    /// Returns a flat deterministic topological node-id ordering.
    pub fn topological_order(&self) -> Result<Vec<String>, String> {
        Ok(self.topological_waves()?.into_iter().flatten().collect())
    }

    /// Looks up a node by id.
    #[must_use]
    pub fn node(&self, id: &str) -> Option<&WorkflowNode> {
        self.nodes.iter().find(|node| node.id == id)
    }
}

/// A step node inside a workflow graph.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkflowNode {
    /// Unique node identifier within the graph.
    pub id: String,
    /// Step type / name (for example `create_connector`).
    pub r#type: String,
    /// Map of previous node id -> input key on this node that receives that node's output.
    pub previous_node_inputs: BTreeMap<String, String>,
    /// Static user inputs supplied when the workflow template is provisioned.
    pub user_inputs: BTreeMap<String, FlowJson>,
}

impl WorkflowNode {
    /// Creates a node with no inputs.
    #[must_use]
    pub fn new(id: impl Into<String>, step_type: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            r#type: step_type.into(),
            previous_node_inputs: BTreeMap::new(),
            user_inputs: BTreeMap::new(),
        }
    }

    /// Returns the step type / name of this node.
    #[must_use]
    pub fn step_type(&self) -> &str {
        &self.r#type
    }

    /// Adds a previous-node output input binding.
    #[must_use]
    pub fn with_previous_node_input(
        mut self,
        previous_node_id: impl Into<String>,
        input_key: impl Into<String>,
    ) -> Self {
        self.previous_node_inputs
            .insert(previous_node_id.into(), input_key.into());
        self
    }

    /// Adds a single user input.
    #[must_use]
    pub fn with_user_input(mut self, key: impl Into<String>, value: FlowJson) -> Self {
        self.user_inputs.insert(key.into(), value);
        self
    }

    /// Replaces all user inputs.
    #[must_use]
    pub fn with_user_inputs(mut self, inputs: BTreeMap<String, FlowJson>) -> Self {
        self.user_inputs = inputs;
        self
    }

    /// Parses a node from JSON.
    pub fn from_json(value: &FlowJson) -> Result<Self, String> {
        let id = value
            .get_str("id")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "workflow node requires a non-empty 'id'".to_owned())?
            .to_owned();
        let step_type = value
            .get_str("type")
            .or_else(|| value.get_str("step_name"))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("workflow node '{id}' requires a non-empty 'type'"))?
            .to_owned();
        let user_inputs = match value.get("user_inputs") {
            Some(v) => v
                .as_object()
                .ok_or_else(|| format!("node '{id}' user_inputs must be an object"))?
                .clone(),
            None => BTreeMap::new(),
        };
        let previous_node_inputs = match value.get("previous_node_inputs") {
            Some(v) => match v {
                FlowJson::Object(map) => {
                    let mut out = BTreeMap::new();
                    for (key, val) in map {
                        let input_key = val.as_str().ok_or_else(|| {
                            format!("node '{id}' previous_node_inputs values must be strings")
                        })?;
                        out.insert(key.clone(), input_key.to_owned());
                    }
                    out
                }
                FlowJson::Array(items) => {
                    let mut out = BTreeMap::new();
                    for item in items {
                        let prev_id = item.as_str().ok_or_else(|| {
                            format!("node '{id}' previous_node_inputs array must contain strings")
                        })?;
                        out.insert(prev_id.to_owned(), "resource_id".to_owned());
                    }
                    out
                }
                FlowJson::Null => BTreeMap::new(),
                _ => {
                    return Err(format!(
                        "node '{id}' previous_node_inputs must be an object or array"
                    ));
                }
            },
            None => BTreeMap::new(),
        };
        Ok(Self {
            id,
            r#type: step_type,
            previous_node_inputs,
            user_inputs,
        })
    }

    /// Serializes this node into Flow Framework JSON.
    #[must_use]
    pub fn to_json(&self) -> FlowJson {
        let mut obj = BTreeMap::new();
        obj.insert("id".to_owned(), FlowJson::string(&self.id));
        obj.insert("type".to_owned(), FlowJson::string(&self.r#type));
        if !self.previous_node_inputs.is_empty() {
            let mut prev = BTreeMap::new();
            for (k, v) in &self.previous_node_inputs {
                prev.insert(k.clone(), FlowJson::string(v));
            }
            obj.insert("previous_node_inputs".to_owned(), FlowJson::Object(prev));
        }
        let mut inputs = BTreeMap::new();
        for (k, v) in &self.user_inputs {
            inputs.insert(k.clone(), v.clone());
        }
        obj.insert("user_inputs".to_owned(), FlowJson::Object(inputs));
        FlowJson::Object(obj)
    }
}

/// A directed edge between two workflow nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkflowEdge {
    /// Upstream node id.
    pub source: String,
    /// Downstream node id.
    pub dest: String,
}

impl WorkflowEdge {
    /// Creates an edge from `source` to `dest`.
    #[must_use]
    pub fn new(source: impl Into<String>, dest: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            dest: dest.into(),
        }
    }

    /// Parses an edge from JSON.
    pub fn from_json(value: &FlowJson) -> Result<Self, String> {
        let source = value
            .get_str("source")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "workflow edge requires a non-empty 'source'".to_owned())?
            .to_owned();
        let dest = value
            .get_str("dest")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "workflow edge requires a non-empty 'dest'".to_owned())?
            .to_owned();
        Ok(Self { source, dest })
    }

    /// Serializes this edge into Flow Framework JSON.
    #[must_use]
    pub fn to_json(&self) -> FlowJson {
        let mut obj = BTreeMap::new();
        obj.insert("source".to_owned(), FlowJson::string(&self.source));
        obj.insert("dest".to_owned(), FlowJson::string(&self.dest));
        FlowJson::Object(obj)
    }
}
