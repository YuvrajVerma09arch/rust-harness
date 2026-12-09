use super::{HarnessTool, ToolContext};
use anyhow::{Context, Result};
use async_trait::async_trait;
use globset::Glob;
use ignore::WalkBuilder;
use regex::RegexBuilder;
use serde_json::{json, Value};
use std::fs;

pub struct GlobTool;

#[async_trait]
impl HarnessTool for GlobTool {
    fn name(&self) -> &'static str {
        "glob"
    }

    fn description(&self) -> &'static str {
        "Find files in the local workspace matching a glob pattern while respecting .gitignore."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Glob pattern such as '**/*.rs' or 'src/**/*.ts'" },
                "limit": { "type": "integer", "description": "Maximum paths to return (default 200)" }
            },
            "required": ["pattern"]
        })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let pattern = args["pattern"].as_str().context("Missing 'pattern'")?.to_string();
        let limit = args["limit"].as_u64().unwrap_or(200).min(1000) as usize;
        let root = ctx.sandbox.root().to_path_buf();

        let matches = tokio::task::spawn_blocking(move || -> Result<Vec<String>> {
            let matcher = Glob::new(&pattern)?.compile_matcher();
            let mut results = Vec::new();
            for entry in WalkBuilder::new(&root).hidden(false).build().flatten() {
                if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                    continue;
                }
                if let Ok(rel) = entry.path().strip_prefix(&root) {
                    let rel_str = rel.to_string_lossy().replace('\\', "/");
                    if matcher.is_match(&rel_str) {
                        results.push(rel_str);
                        if results.len() >= limit {
                            break;
                        }
                    }
                }
            }
            results.sort();
            Ok(results)
        })
        .await??;

        if matches.is_empty() {
            Ok("No files matched pattern.".to_string())
        } else {
            Ok(matches.join("\n"))
        }
    }
}

pub struct GrepTool;

#[async_trait]
impl HarnessTool for GrepTool {
    fn name(&self) -> &'static str {
        "grep"
    }

    fn description(&self) -> &'static str {
        "Search local codebase files with regex using gitignore-aware traversal."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regular expression to search for" },
                "glob": { "type": "string", "description": "Optional file filter glob (e.g. '*.rs')" },
                "case_insensitive": { "type": "boolean" },
                "max_results": { "type": "integer" }
            },
            "required": ["pattern"]
        })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let pattern = args["pattern"].as_str().context("Missing 'pattern'")?.to_string();
        let file_glob = args["glob"].as_str().map(str::to_string);
        let case_insensitive = args["case_insensitive"].as_bool().unwrap_or(false);
        let max_results = args["max_results"].as_u64().unwrap_or(100).min(500) as usize;
        let root = ctx.sandbox.root().to_path_buf();

        let hits = tokio::task::spawn_blocking(move || -> Result<Vec<String>> {
            let re = RegexBuilder::new(&pattern)
                .case_insensitive(case_insensitive)
                .build()?;
            let glob_matcher = match file_glob {
                Some(g) => Some(Glob::new(&g)?.compile_matcher()),
                None => None,
            };

            let mut out = Vec::new();
            for entry in WalkBuilder::new(&root).hidden(false).build().flatten() {
                if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                    continue;
                }
                let Ok(rel) = entry.path().strip_prefix(&root) else { continue };
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if rel_str.starts_with(".env") {
                    continue;
                }
                if let Some(m) = &glob_matcher {
                    if !m.is_match(&rel_str) && !m.is_match(entry.file_name()) {
                        continue;
                    }
                }

                if let Ok(content) = fs::read_to_string(entry.path()) {
                    for (line_idx, line) in content.lines().enumerate() {
                        if let Some(mat) = re.find(line) {
                            out.push(format!(
                                "{}:{}:{}: {}",
                                rel_str,
                                line_idx + 1,
                                mat.start() + 1,
                                line.trim()
                            ));
                            if out.len() >= max_results {
                                return Ok(out);
                            }
                        }
                    }
                }
            }
            Ok(out)
        })
        .await??;

        if hits.is_empty() {
            Ok("No matches found.".to_string())
        } else {
            Ok(hits.join("\n"))
        }
    }
}

pub struct AstSymbolsTool;

#[async_trait]
impl HarnessTool for AstSymbolsTool {
    fn name(&self) -> &'static str {
        "ast_symbols"
    }

    fn description(&self) -> &'static str {
        "Extract top-level functions, structs, traits, classes, and interfaces from a source file."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" }
            },
            "required": ["path"]
        })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String> {
        let path_arg = args["path"].as_str().context("Missing 'path'")?;
        let resolved = ctx.sandbox.resolve_existing(path_arg)?;
        let content = tokio::fs::read_to_string(&resolved).await?;
        let re = regex::Regex::new(
            r"^\s*(?:pub(?:\([^)]+\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|mod|export\s+(?:default\s+)?(?:function|class|interface|type|const)|def|class|func)\s+([A-Za-z0-9_]+)"
        )?;

        let mut symbols = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            if re.is_match(line) {
                symbols.push(format!("L{:<4} {}", idx + 1, line.trim()));
            }
        }
        if symbols.is_empty() {
            Ok("No structural symbols extracted.".to_string())
        } else {
            Ok(symbols.join("\n"))
        }
    }
}
