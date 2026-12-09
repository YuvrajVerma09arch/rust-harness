pub mod fs;
pub mod git;
pub mod search;
pub mod shell;

use crate::config::{HarnessConfig, PermissionPolicy};
use crate::protocol::{ToolDefinition, ToolFunctionDefinition};
use crate::sandbox::WorkspaceSandbox;
use anyhow::{bail, Result};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Mutex;

#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub content: String,
    pub is_error: bool,
    pub duration_ms: u128,
}

#[derive(Clone)]
pub struct ToolContext {
    pub sandbox: Arc<WorkspaceSandbox>,
    pub config: Arc<HarnessConfig>,
    pub todos: Arc<Mutex<Vec<TodoItem>>>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TodoItem {
    pub id: String,
    pub content: String,
    pub status: String,
}

#[async_trait]
pub trait HarnessTool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn parameters_schema(&self) -> Value;
    fn is_read_only(&self) -> bool;
    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String>;
}

pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn HarnessTool>>,
    ordered_names: Vec<String>,
}

impl ToolRegistry {
    pub fn default_codebase_tools() -> Self {
        let mut reg = Self {
            tools: HashMap::new(),
            ordered_names: Vec::new(),
        };

        reg.register(Arc::new(fs::ReadFileTool));
        reg.register(Arc::new(fs::WriteFileTool));
        reg.register(Arc::new(fs::EditFileTool));
        reg.register(Arc::new(fs::MultiEditTool));
        reg.register(Arc::new(fs::ListDirTool));
        reg.register(Arc::new(search::GlobTool));
        reg.register(Arc::new(search::GrepTool));
        reg.register(Arc::new(search::AstSymbolsTool));
        reg.register(Arc::new(shell::BashTool));
        reg.register(Arc::new(git::GitStatusTool));
        reg.register(Arc::new(git::GitDiffTool));
        reg.register(Arc::new(TodoWriteTool));

        reg
    }

    pub fn register(&mut self, tool: Arc<dyn HarnessTool>) {
        let name = tool.name().to_string();
        self.ordered_names.push(name.clone());
        self.tools.insert(name, tool);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn HarnessTool>> {
        self.tools.get(name).cloned()
    }

    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.ordered_names
            .iter()
            .filter_map(|name| self.tools.get(name))
            .map(|tool| ToolDefinition {
                kind: "function",
                function: ToolFunctionDefinition {
                    name: tool.name().to_string(),
                    description: tool.description().to_string(),
                    parameters: tool.parameters_schema(),
                },
            })
            .collect()
    }

    pub fn summaries(&self) -> Vec<(&'static str, bool, &'static str)> {
        self.ordered_names
            .iter()
            .filter_map(|name| self.tools.get(name))
            .map(|tool| (tool.name(), tool.is_read_only(), tool.description()))
            .collect()
    }

    pub fn requires_approval(&self, tool_name: &str, policy: PermissionPolicy) -> bool {
        let is_ro = self
            .tools
            .get(tool_name)
            .map(|t| t.is_read_only())
            .unwrap_or(false);

        match policy {
            PermissionPolicy::FullSandbox => false,
            PermissionPolicy::ReadAuto => !is_ro,
            PermissionPolicy::StrictAsk => true,
        }
    }
}

pub struct TodoWriteTool;

#[async_trait]
impl HarnessTool for TodoWriteTool {
    fn name(&self) -> &'static str {
        "todo_write"
    }

    fn description(&self) -> &'static str {
        "Create or update the structured task checklist for multi-step codebase changes."
    }

    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "content": { "type": "string" },
                            "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] }
                        },
                        "required": ["id", "content", "status"]
                    }
                }
            },
            "required": ["todos"]
        })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let items: Vec<TodoItem> = match args.get("todos") {
            Some(v) => serde_json::from_value(v.clone())?,
            None => bail!("Missing required 'todos' array"),
        };
        let count = items.len();
        let mut guard = ctx.todos.lock().await;
        *guard = items;
        Ok(format!("Updated task list with {count} item(s)."))
    }
}
