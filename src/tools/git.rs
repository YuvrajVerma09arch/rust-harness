use super::{HarnessTool, ToolContext};
use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::process::Command;

pub struct GitStatusTool;

#[async_trait]
impl HarnessTool for GitStatusTool {
    fn name(&self) -> &'static str {
        "git_status"
    }

    fn description(&self) -> &'static str {
        "Inspect current branch and modified/untracked files in the local git repository."
    }

    fn parameters_schema(&self) -> Value {
        json!({ "type": "object", "properties": {} })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, _args: Value, ctx: &ToolContext) -> Result<String> {
        let output = Command::new("git")
            .args(["status", "--short", "--branch"])
            .current_dir(ctx.sandbox.root())
            .output()
            .await?;

        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if text.is_empty() {
            Ok(String::from_utf8_lossy(&output.stderr).trim().to_string())
        } else {
            Ok(text)
        }
    }
}

pub struct GitDiffTool;

#[async_trait]
impl HarnessTool for GitDiffTool {
    fn name(&self) -> &'static str {
        "git_diff"
    }

    fn description(&self) -> &'static str {
        "Show unstaged or staged git diff for the local repository or a specific file."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "staged": { "type": "boolean" }
            }
        })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let mut cmd = Command::new("git");
        cmd.arg("diff").current_dir(ctx.sandbox.root());

        if args["staged"].as_bool().unwrap_or(false) {
            cmd.arg("--cached");
        }
        if let Some(p) = args["path"].as_str() {
            let safe = ctx.sandbox.resolve_existing(p)?;
            cmd.arg("--").arg(ctx.sandbox.relative_display(&safe));
        }

        let output = cmd.output().await?;
        let mut diff = String::from_utf8_lossy(&output.stdout).to_string();
        if diff.trim().is_empty() {
            return Ok("Working tree diff is clean.".to_string());
        }
        if diff.len() > 20_000 {
            diff.truncate(20_000);
            diff.push_str("\n...[diff truncated at 20KB]");
        }
        Ok(diff)
    }
}
