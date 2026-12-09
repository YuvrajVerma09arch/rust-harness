use super::{HarnessTool, ToolContext};
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use similar::TextDiff;
use tokio::fs;

pub struct ReadFileTool;

#[async_trait]
impl HarnessTool for ReadFileTool {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn description(&self) -> &'static str {
        "Read a file inside the local workspace with 1-based line numbers and optional offset/limit."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Relative or workspace path to the file" },
                "offset": { "type": "integer", "description": "1-based start line (default 1)" },
                "limit": { "type": "integer", "description": "Maximum lines to return (default 300)" }
            },
            "required": ["path"]
        })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let path_arg = args["path"].as_str().context("Missing 'path'")?;
        let offset = args["offset"].as_u64().unwrap_or(1).max(1) as usize;
        let limit = args["limit"].as_u64().unwrap_or(300).min(1500) as usize;

        let resolved = ctx.sandbox.resolve_existing(path_arg)?;
        let content = fs::read_to_string(&resolved)
            .await
            .with_context(|| format!("Failed to read UTF-8 file: {}", path_arg))?;

        let lines: Vec<&str> = content.lines().collect();
        let start_idx = offset.saturating_sub(1).min(lines.len());
        let end_idx = (start_idx + limit).min(lines.len());

        let mut out = format!(
            "File: {} (lines {}-{} of {})\n",
            ctx.sandbox.relative_display(&resolved),
            start_idx + 1,
            end_idx,
            lines.len()
        );
        for (idx, line) in lines[start_idx..end_idx].iter().enumerate() {
            out.push_str(&format!("{:>5} | {}\n", start_idx + idx + 1, line));
        }
        Ok(out)
    }
}

pub struct WriteFileTool;

#[async_trait]
impl HarnessTool for WriteFileTool {
    fn name(&self) -> &'static str {
        "write_file"
    }

    fn description(&self) -> &'static str {
        "Create or overwrite a file inside the workspace sandbox, creating parent directories if needed."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "content": { "type": "string" }
            },
            "required": ["path", "content"]
        })
    }

    fn is_read_only(&self) -> bool {
        false
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let path_arg = args["path"].as_str().context("Missing 'path'")?;
        let content = args["content"].as_str().context("Missing 'content'")?;

        let resolved = ctx.sandbox.resolve_for_write(path_arg)?;
        if let Some(parent) = resolved.parent() {
            fs::create_dir_all(parent).await?;
        }
        fs::write(&resolved, content).await?;

        Ok(format!(
            "Wrote {} bytes to {}",
            content.len(),
            ctx.sandbox.relative_display(&resolved)
        ))
    }
}

pub struct EditFileTool;

#[async_trait]
impl HarnessTool for EditFileTool {
    fn name(&self) -> &'static str {
        "edit_file"
    }

    fn description(&self) -> &'static str {
        "Perform an exact search-and-replace edit in a workspace file and return a unified diff."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "old_string": { "type": "string" },
                "new_string": { "type": "string" },
                "replace_all": { "type": "boolean" }
            },
            "required": ["path", "old_string", "new_string"]
        })
    }

    fn is_read_only(&self) -> bool {
        false
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let path_arg = args["path"].as_str().context("Missing 'path'")?;
        let old_str = args["old_string"].as_str().context("Missing 'old_string'")?;
        let new_str = args["new_string"].as_str().context("Missing 'new_string'")?;
        let replace_all = args["replace_all"].as_bool().unwrap_or(false);

        if old_str.is_empty() {
            bail!("'old_string' must not be empty");
        }

        let resolved = ctx.sandbox.resolve_existing(path_arg)?;
        let original = fs::read_to_string(&resolved).await?;
        let matches = original.matches(old_str).count();

        if matches == 0 {
            bail!("'old_string' not found in {}", path_arg);
        }
        if matches > 1 && !replace_all {
            bail!(
                "'old_string' matched {matches} times in {}; provide more context or set replace_all=true",
                path_arg
            );
        }

        let updated = if replace_all {
            original.replace(old_str, new_str)
        } else {
            original.replacen(old_str, new_str, 1)
        };

        fs::write(&resolved, &updated).await?;
        let rel = ctx.sandbox.relative_display(&resolved);
        let diff = TextDiff::from_lines(&original, &updated)
            .unified_diff()
            .header(&format!("a/{rel}"), &format!("b/{rel}"))
            .to_string();

        Ok(format!("Edited {rel}:\n{diff}"))
    }
}

#[derive(Deserialize)]
struct EditHunk {
    old_string: String,
    new_string: String,
}

pub struct MultiEditTool;

#[async_trait]
impl HarnessTool for MultiEditTool {
    fn name(&self) -> &'static str {
        "multi_edit"
    }

    fn description(&self) -> &'static str {
        "Apply multiple ordered exact edits to a single file atomically."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_string": { "type": "string" },
                            "new_string": { "type": "string" }
                        },
                        "required": ["old_string", "new_string"]
                    }
                }
            },
            "required": ["path", "edits"]
        })
    }

    fn is_read_only(&self) -> bool {
        false
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let path_arg = args["path"].as_str().context("Missing 'path'")?;
        let hunks: Vec<EditHunk> = serde_json::from_value(args["edits"].clone())?;

        let resolved = ctx.sandbox.resolve_existing(path_arg)?;
        let original = fs::read_to_string(&resolved).await?;
        let mut current = original.clone();

        for (idx, hunk) in hunks.iter().enumerate() {
            let count = current.matches(&hunk.old_string).count();
            if count != 1 {
                bail!("Hunk #{idx} matched {count} times (expected exactly 1)");
            }
            current = current.replacen(&hunk.old_string, &hunk.new_string, 1);
        }

        fs::write(&resolved, &current).await?;
        let rel = ctx.sandbox.relative_display(&resolved);
        let diff = TextDiff::from_lines(&original, &current)
            .unified_diff()
            .header(&format!("a/{rel}"), &format!("b/{rel}"))
            .to_string();

        Ok(format!("Applied {} edits to {rel}:\n{diff}", hunks.len()))
    }
}

pub struct ListDirTool;

#[async_trait]
impl HarnessTool for ListDirTool {
    fn name(&self) -> &'static str {
        "list_dir"
    }

    fn description(&self) -> &'static str {
        "List files and subdirectories in a workspace directory."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory relative to workspace root (default '.')" }
            }
        })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let path_arg = args["path"].as_str().unwrap_or(".");
        let resolved = ctx.sandbox.resolve_existing(path_arg)?;
        let mut entries = fs::read_dir(&resolved).await?;
        let mut rows = Vec::new();

        while let Some(entry) = entries.next_entry().await? {
            let meta = entry.metadata().await?;
            let name = entry.file_name().to_string_lossy().to_string();
            if meta.is_dir() {
                rows.push(format!("{name}/"));
            } else {
                rows.push(format!("{name} ({} B)", meta.len()));
            }
        }
        rows.sort();
        Ok(rows.join("\n"))
    }
}
