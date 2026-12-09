use crate::agent::AgentHarness;
use crate::config::{HarnessConfig, PermissionPolicy, ProviderKind};
use anyhow::Result;
use serde_json::json;
use std::io::{self, BufRead, Write};

#[derive(Debug, Clone, Copy)]
pub struct SlashCommandSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub usage: &'static str,
    pub description: &'static str,
}

pub const SLASH_COMMANDS: &[SlashCommandSpec] = &[
    SlashCommandSpec {
        name: "/help",
        aliases: &["/?", "/commands"],
        usage: "/help",
        description: "Show all TUI slash commands and keyboard shortcuts",
    },
    SlashCommandSpec {
        name: "/model",
        aliases: &["/m"],
        usage: "/model [model-id]",
        description: "Switch model or pick interactively from presets & live catalog",
    },
    SlashCommandSpec {
        name: "/models",
        aliases: &[],
        usage: "/models",
        description: "Query live models from active endpoint (/api/tags or /models)",
    },
    SlashCommandSpec {
        name: "/provider",
        aliases: &["/p"],
        usage: "/provider <ollama|openai-compat|opencode-free|opencode-go> [base_url]",
        description: "Switch inference backend provider and optional base URL",
    },
    SlashCommandSpec {
        name: "/policy",
        aliases: &[],
        usage: "/policy [read-auto|strict-ask|full-sandbox]",
        description: "View or change tool approval policy",
    },
    SlashCommandSpec {
        name: "/status",
        aliases: &[],
        usage: "/status",
        description: "Show workspace, endpoint, model, API key status, and session ID",
    },
    SlashCommandSpec {
        name: "/cost",
        aliases: &["/usage"],
        usage: "/cost",
        description: "Display token usage (in/out/cached), cache hit %, TTFT, and throughput",
    },
    SlashCommandSpec {
        name: "/context",
        aliases: &[],
        usage: "/context",
        description: "Inspect conversation message counts and char budget utilization",
    },
    SlashCommandSpec {
        name: "/compact",
        aliases: &[],
        usage: "/compact",
        description: "Trim older conversation turns immediately to reclaim context",
    },
    SlashCommandSpec {
        name: "/clear",
        aliases: &["/new", "/reset"],
        usage: "/clear",
        description: "Reset conversation history and rotate sticky session ID",
    },
    SlashCommandSpec {
        name: "/undo",
        aliases: &["/rewind"],
        usage: "/undo",
        description: "Remove the last user + assistant turn pair from history",
    },
    SlashCommandSpec {
        name: "/tools",
        aliases: &[],
        usage: "/tools",
        description: "List all 12 registered workspace sandbox tools",
    },
    SlashCommandSpec {
        name: "/todos",
        aliases: &[],
        usage: "/todos",
        description: "Display current todo_write refactor task checklist",
    },
    SlashCommandSpec {
        name: "/diff",
        aliases: &["/git"],
        usage: "/diff",
        description: "Show git status and diff stat directly in the workspace",
    },
    SlashCommandSpec {
        name: "/init",
        aliases: &[],
        usage: "/init [--write]",
        description: "Inspect repo manifests and optionally write AGENTS.md summary",
    },
    SlashCommandSpec {
        name: "/temp",
        aliases: &[],
        usage: "/temp <0.0..1.0>",
        description: "Set sampling temperature for subsequent turns",
    },
    SlashCommandSpec {
        name: "/turns",
        aliases: &[],
        usage: "/turns <1..64>",
        description: "Set maximum tool-loop turns per prompt",
    },
    SlashCommandSpec {
        name: "/session",
        aliases: &[],
        usage: "/session [new|<id>]",
        description: "View or rotate sticky x-opencode-session header ID",
    },
    SlashCommandSpec {
        name: "/export",
        aliases: &[],
        usage: "/export [filename.md]",
        description: "Save session transcript as Markdown inside workspace",
    },
    SlashCommandSpec {
        name: "/shell",
        aliases: &["/sh", "/!"],
        usage: "/shell <command> (or !<command>)",
        description: "Run a workspace-sandboxed shell command without calling the LLM",
    },
    SlashCommandSpec {
        name: "/exit",
        aliases: &["/quit", "/q"],
        usage: "/exit",
        description: "Exit the ForgeCode TUI session",
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedInput {
    Slash { command: String, args: String },
    ShellShortcut(String),
    Prompt(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandOutcome {
    Handled,
    Exit,
}

pub fn parse_input(raw: &str) -> ParsedInput {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('!') {
        return ParsedInput::ShellShortcut(rest.trim().to_string());
    }
    if trimmed.starts_with('/') {
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
        let args = parts.next().unwrap_or("").trim().to_string();
        return ParsedInput::Slash { command: cmd, args };
    }
    ParsedInput::Prompt(trimmed.to_string())
}

pub fn matching_commands(prefix: &str) -> Vec<&'static SlashCommandSpec> {
    let clean = prefix.trim().to_ascii_lowercase();
    if !clean.starts_with('/') {
        return Vec::new();
    }
    SLASH_COMMANDS
        .iter()
        .filter(|spec| {
            spec.name.starts_with(&clean)
                || spec.aliases.iter().any(|alias| alias.starts_with(&clean))
        })
        .collect()
}

pub fn canonical_command(cmd: &str) -> Option<&'static SlashCommandSpec> {
    let clean = cmd.trim().to_ascii_lowercase();
    SLASH_COMMANDS
        .iter()
        .find(|spec| spec.name == clean || spec.aliases.iter().any(|a| *a == clean))
}

pub async fn handle_slash_command(
    harness: &mut AgentHarness,
    cmd: &str,
    args: &str,
    interactive: bool,
) -> Result<CommandOutcome> {
    let canonical = canonical_command(cmd).map(|s| s.name).unwrap_or(cmd);

    match canonical {
        "/exit" => {
            println!("\x1b[2mGoodbye.\x1b[0m");
            return Ok(CommandOutcome::Exit);
        }
        "/help" => {
            println!("\n\x1b[1;33mForgeCode TUI Slash Commands\x1b[0m");
            for spec in SLASH_COMMANDS {
                let alias_text = if spec.aliases.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", spec.aliases.join(", "))
                };
                println!(
                    "  \x1b[36m{:<36}\x1b[0m {}{}",
                    spec.usage, spec.description, alias_text
                );
            }
            println!(
                "\x1b[2mTip: Type '/' + Tab to autocomplete, Up/Down for history, or '!<cmd>' for direct workspace shell.\x1b[0m"
            );
        }
        "/model" => {
            if !args.is_empty() {
                harness.set_model(args.trim());
                println!(
                    "\x1b[32m[model]\x1b[0m Switched to '{}' on {} ({})",
                    harness.config().model,
                    harness.config().provider,
                    harness.config().base_url
                );
            } else {
                let provider = harness.config().provider;
                let recommended = HarnessConfig::recommended_models(provider);
                let live = harness.fetch_models().await.unwrap_or_default();

                let mut choices: Vec<String> = Vec::new();
                for m in recommended {
                    choices.push((*m).to_string());
                }
                for m in live {
                    if !choices.iter().any(|c| c == &m) {
                        choices.push(m);
                    }
                }

                println!(
                    "\n\x1b[1mActive model:\x1b[0m \x1b[33m{}\x1b[0m (provider={})",
                    harness.config().model,
                    provider
                );
                for (idx, m) in choices.iter().enumerate() {
                    let marker = if m == &harness.config().model { "*" } else { " " };
                    println!("  [{idx:>2}] {marker} {m}");
                }

                if interactive && !choices.is_empty() {
                    print!("Select index or model ID (Enter to keep current): ");
                    io::stdout().flush()?;
                    let mut input = String::new();
                    if io::stdin().lock().read_line(&mut input).is_ok() {
                        let pick = input.trim();
                        if !pick.is_empty() {
                            if let Ok(idx) = pick.parse::<usize>() {
                                if let Some(chosen) = choices.get(idx) {
                                    harness.set_model(chosen.clone());
                                    println!("\x1b[32m[model]\x1b[0m Switched to '{}'", chosen);
                                } else {
                                    println!("\x1b[31mInvalid index {idx}\x1b[0m");
                                }
                            } else {
                                harness.set_model(pick.to_string());
                                println!("\x1b[32m[model]\x1b[0m Switched to '{}'", pick);
                            }
                        }
                    }
                }
            }
        }
        "/models" => {
            println!("Querying {}...", harness.config().base_url);
            match harness.fetch_models().await {
                Ok(models) if models.is_empty() => {
                    println!("Endpoint reachable, but returned 0 tool-capable models.");
                }
                Ok(models) => {
                    println!("Available models ({}):", models.len());
                    for m in models {
                        let marker = if m == harness.config().model { "*" } else { " " };
                        println!("  {marker} {m}");
                    }
                }
                Err(err) => {
                    println!("\x1b[31mFailed to fetch models:\x1b[0m {err:#}");
                }
            }
        }
        "/provider" => {
            let mut parts = args.split_whitespace();
            let Some(p_raw) = parts.next() else {
                println!(
                    "Active provider: {} ({})\nUsage: /provider <ollama|openai-compat|opencode-free|opencode-go> [base_url]",
                    harness.config().provider,
                    harness.config().base_url
                );
                return Ok(CommandOutcome::Handled);
            };
            match p_raw.parse::<ProviderKind>() {
                Ok(kind) => {
                    let custom_url = parts.next().map(|s| s.to_string());
                    harness.set_provider(kind, custom_url, None);
                    let key_state = if harness.config().api_key.is_some() {
                        "env key loaded"
                    } else {
                        "no env key"
                    };
                    println!(
                        "\x1b[32m[provider]\x1b[0m {} -> {} | model={} ({key_state})",
                        harness.config().provider,
                        harness.config().base_url,
                        harness.config().model
                    );
                }
                Err(msg) => println!("\x1b[31m{msg}\x1b[0m"),
            }
        }
        "/policy" => {
            if args.is_empty() {
                println!(
                    "Active tool policy: {} (options: read-auto, strict-ask, full-sandbox)",
                    harness.config().permission_policy
                );
            } else {
                match args.parse::<PermissionPolicy>() {
                    Ok(policy) => {
                        harness.set_policy(policy);
                        println!("\x1b[32m[policy]\x1b[0m Set tool policy to '{policy}'");
                    }
                    Err(msg) => println!("\x1b[31m{msg}\x1b[0m"),
                }
            }
        }
        "/status" => {
            let cfg = harness.config();
            let ctx = harness.context_summary();
            let key_label = match cfg.provider {
                ProviderKind::OpencodeFree | ProviderKind::OpencodeGo => {
                    if cfg.api_key.is_some() {
                        "OPENCODE_API_KEY configured"
                    } else {
                        "OPENCODE_API_KEY missing"
                    }
                }
                _ => {
                    if cfg.api_key.is_some() {
                        "LOCAL_LLM_API_KEY configured"
                    } else {
                        "not required / unset"
                    }
                }
            };
            println!(
                "\n\x1b[1mForgeCode Status\x1b[0m\n  Workspace : {}\n  Provider  : {} ({})\n  Endpoint  : {}\n  Model     : {}\n  Policy    : {}\n  API Key   : {}\n  Temp/Turns: {:.2} / {}\n  Session ID: {}\n  Messages  : {} ({} chars / {} budget)",
                harness.sandbox().root().display(),
                cfg.provider,
                cfg.provider.display_name(),
                cfg.base_url,
                cfg.model,
                cfg.permission_policy,
                key_label,
                cfg.temperature,
                cfg.max_turns,
                cfg.session_id,
                ctx.total_messages,
                ctx.total_chars,
                ctx.budget_chars
            );
        }
        "/cost" => {
            let st = harness.stats();
            let tilde = if st.has_estimated { "~" } else { "" };
            let last_ttft = st
                .last_ttft_ms
                .map(|v| format!("{v} ms"))
                .unwrap_or_else(|| "—".to_string());
            let avg_ttft = st
                .avg_ttft_ms()
                .map(|v| format!("{v} ms"))
                .unwrap_or_else(|| "—".to_string());
            println!(
                "\n\x1b[1mSession Usage & Latency\x1b[0m\n  Turns       : {}\n  Prompt      : {}{} tokens\n  Completion  : {}{} tokens\n  Cached Read : {} tokens ({}% cache hit)\n  Last TTFT   : {} (avg {})\n  Last Turn   : {} ms ({} tok/s)",
                st.turns,
                tilde,
                st.prompt_tokens,
                tilde,
                st.completion_tokens,
                st.cached_tokens,
                st.cache_hit_pct(),
                last_ttft,
                avg_ttft,
                st.last_total_ms,
                st.last_tokens_per_sec
            );
        }
        "/context" => {
            let ctx = harness.context_summary();
            let pct = ((ctx.total_chars as f64 / ctx.budget_chars.max(1) as f64) * 100.0)
                .min(100.0);
            println!(
                "\n\x1b[1mContext Window\x1b[0m\n  Total messages: {} (system={}, user={}, assistant={}, tool={})\n  Char usage    : {} / {} ({:.1}%)\n  Approx tokens : ~{}",
                ctx.total_messages,
                ctx.system_messages,
                ctx.user_messages,
                ctx.assistant_messages,
                ctx.tool_messages,
                ctx.total_chars,
                ctx.budget_chars,
                pct,
                (ctx.total_chars + 3) / 4
            );
        }
        "/compact" => {
            let (removed, freed_chars) = harness.compact_now();
            println!(
                "\x1b[32m[compact]\x1b[0m Removed {removed} older message(s), reclaimed {freed_chars} chars (~{} tokens).",
                (freed_chars + 3) / 4
            );
        }
        "/clear" => {
            let cleared = harness.clear_session();
            println!(
                "\x1b[32m[clear]\x1b[0m Cleared {cleared} message(s) and rotated session ID to {}",
                harness.config().session_id
            );
        }
        "/undo" => {
            let removed = harness.rewind_last_turn();
            if removed == 0 {
                println!("Nothing to rewind (history is already at system prompt).");
            } else {
                println!("\x1b[32m[undo]\x1b[0m Rewound {removed} message(s) from the last turn.");
            }
        }
        "/tools" => {
            println!("\n\x1b[1mRegistered Workspace Tools\x1b[0m");
            for (name, read_only, desc) in harness.registry().summaries() {
                let kind = if read_only { "read " } else { "write" };
                println!("  \x1b[33m{:<14}\x1b[0m [{kind}] {desc}", name);
            }
        }
        "/todos" => {
            let items = harness.todos_snapshot().await;
            if items.is_empty() {
                println!("No active todo_write items in this session.");
            } else {
                println!("\n\x1b[1mSession Tasks\x1b[0m");
                for item in items {
                    println!("  [{}] #{}: {}", item.status, item.id, item.content);
                }
            }
        }
        "/diff" => {
            let status = harness
                .run_direct_tool("git_status", json!({}))
                .await
                .unwrap_or_else(|e| format!("git_status error: {e}"));
            let diff = harness
                .run_direct_tool("git_diff", json!({}))
                .await
                .unwrap_or_else(|e| format!("git_diff error: {e}"));
            println!("\n\x1b[1mGit Status\x1b[0m\n{status}\n\n\x1b[1mGit Diff\x1b[0m\n{diff}");
        }
        "/init" => {
            let listing = harness
                .run_direct_tool("list_dir", json!({ "path": "." }))
                .await
                .unwrap_or_default();
            let mut detected = Vec::new();
            for manifest in ["Cargo.toml", "package.json", "pyproject.toml", "go.mod", "README.md"] {
                if harness.sandbox().resolve_existing(manifest).is_ok() {
                    detected.push(manifest);
                }
            }
            let summary = format!(
                "# ForgeCode Project Context\n\n- Workspace: `{}`\n- Detected manifests: {}\n- Top-level entries:\n```\n{}\n```\n",
                harness.sandbox().root().display(),
                if detected.is_empty() { "none".to_string() } else { detected.join(", ") },
                listing
            );
            if args.split_whitespace().any(|a| a == "--write") {
                harness
                    .run_direct_tool(
                        "write_file",
                        json!({ "path": "AGENTS.md", "content": summary }),
                    )
                    .await?;
                println!("\x1b[32m[init]\x1b[0m Wrote AGENTS.md inside workspace.");
            } else {
                println!("{summary}\n\x1b[2mPass `/init --write` to save this snapshot to AGENTS.md.\x1b[0m");
            }
        }
        "/temp" => {
            if args.is_empty() {
                println!("Current temperature: {:.2}", harness.config().temperature);
            } else if let Ok(v) = args.parse::<f32>() {
                harness.set_temperature(v);
                println!("\x1b[32m[temp]\x1b[0m Set temperature to {:.2}", harness.config().temperature);
            } else {
                println!("\x1b[31mInvalid float '{args}'. Example: /temp 0.2\x1b[0m");
            }
        }
        "/turns" => {
            if args.is_empty() {
                println!("Current max_turns: {}", harness.config().max_turns);
            } else if let Ok(v) = args.parse::<usize>() {
                harness.set_max_turns(v);
                println!("\x1b[32m[turns]\x1b[0m Set max_turns to {}", harness.config().max_turns);
            } else {
                println!("\x1b[31mInvalid integer '{args}'. Example: /turns 12\x1b[0m");
            }
        }
        "/session" => {
            let trimmed = args.trim();
            if trimmed.is_empty() {
                println!("Active x-opencode-session: {}", harness.config().session_id);
            } else if trimmed == "new" {
                let id = harness.rotate_session(None);
                println!("\x1b[32m[session]\x1b[0m Rotated session ID to {id}");
            } else {
                let id = harness.rotate_session(Some(trimmed.to_string()));
                println!("\x1b[32m[session]\x1b[0m Set session ID to {id}");
            }
        }
        "/export" => {
            let target = if args.is_empty() {
                "forgecode-session.md"
            } else {
                args.trim()
            };
            let md = harness.export_markdown();
            let res = harness
                .run_direct_tool("write_file", json!({ "path": target, "content": md }))
                .await?;
            println!("\x1b[32m[export]\x1b[0m {res}");
        }
        "/shell" => {
            if args.is_empty() {
                println!("Usage: /shell <command> or !<command>");
            } else {
                match harness.run_direct_shell(args).await {
                    Ok(out) => println!("{out}"),
                    Err(err) => println!("\x1b[31mShell error:\x1b[0m {err}"),
                }
            }
        }
        other => {
            let suggestions = matching_commands(other);
            if suggestions.is_empty() {
                println!(
                    "\x1b[31mUnknown command '{other}'.\x1b[0m Type `/help` to list all commands."
                );
            } else {
                let names: Vec<&str> = suggestions.iter().map(|s| s.name).collect();
                println!(
                    "\x1b[31mUnknown command '{other}'.\x1b[0m Did you mean: {}?",
                    names.join(", ")
                );
            }
        }
    }

    Ok(CommandOutcome::Handled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_slash_and_shell_shortcuts() {
        assert_eq!(
            parse_input("/model glm-5.3-flash"),
            ParsedInput::Slash {
                command: "/model".into(),
                args: "glm-5.3-flash".into(),
            }
        );
        assert_eq!(
            parse_input("!git status"),
            ParsedInput::ShellShortcut("git status".into())
        );
        assert_eq!(
            parse_input("Refactor stream.rs"),
            ParsedInput::Prompt("Refactor stream.rs".into())
        );
    }

    #[test]
    fn resolves_aliases_and_autocomplete() {
        assert_eq!(canonical_command("/usage").map(|c| c.name), Some("/cost"));
        assert_eq!(canonical_command("/?").map(|c| c.name), Some("/help"));
        assert_eq!(canonical_command("/new").map(|c| c.name), Some("/clear"));
        let matches: Vec<&str> = matching_commands("/mo").iter().map(|s| s.name).collect();
        assert_eq!(matches, vec!["/model", "/models"]);
    }
}
