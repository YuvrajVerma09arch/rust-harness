use super::{HarnessTool, ToolContext};
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

const DENY_PATTERNS: &[&str] = &["rm -rf /", "mkfs", ":(){:|:&};:", "shutdown", "reboot"];

pub struct BashTool;

#[async_trait]
impl HarnessTool for BashTool {
    fn name(&self) -> &'static str {
        "bash"
    }

    fn description(&self) -> &'static str {
        "Execute a shell command strictly inside the local workspace directory with timeout and output capping."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Shell command to run inside workspace_root" }
            },
            "required": ["command"]
        })
    }

    fn is_read_only(&self) -> bool {
        false
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let cmd_str = args["command"].as_str().context("Missing 'command'")?;
        for denied in DENY_PATTERNS {
            if cmd_str.contains(denied) {
                bail!("Command blocked by safety policy: contains '{denied}'");
            }
        }

        let mut child = Command::new("sh");
        child
            .arg("-lc")
            .arg(cmd_str)
            .current_dir(ctx.sandbox.root())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let timeout = Duration::from_secs(ctx.config.command_timeout_secs);
        let output = tokio::time::timeout(timeout, child.output())
            .await
            .context("Command timed out")??;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let status = output.status.code().unwrap_or(-1);

        let mut combined = format!("exit_code: {status}\n");
        if !stdout.trim().is_empty() {
            combined.push_str(&format!("--- stdout ---\n{stdout}\n"));
        }
        if !stderr.trim().is_empty() {
            combined.push_str(&format!("--- stderr ---\n{stderr}\n"));
        }

        if combined.len() > 16_000 {
            combined.truncate(16_000);
            combined.push_str("\n...[output truncated at 16KB]");
        }
        Ok(combined)
    }
}
