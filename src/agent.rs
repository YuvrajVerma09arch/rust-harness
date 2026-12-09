use crate::config::{HarnessConfig, PermissionPolicy, ProviderKind};
use crate::protocol::{ChatMessage, Role, ToolCall};
use crate::sandbox::WorkspaceSandbox;
use crate::stream::{fetch_endpoint_models, stream_chat_completion, StreamEvent, TurnUsage};
use crate::tools::{TodoItem, ToolContext, ToolRegistry};
use anyhow::Result;
use futures_util::future::join_all;
use reqwest::Client;
use serde_json::{json, Value};
use std::io::{self, Write};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, Mutex};

#[derive(Debug, Clone, Default)]
pub struct SessionStats {
    pub turns: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub total_ms: u128,
    pub last_ttft_ms: Option<u128>,
    pub ttft_sum_ms: u128,
    pub ttft_count: usize,
    pub last_total_ms: u128,
    pub last_tokens_per_sec: u64,
    pub has_estimated: bool,
}

impl SessionStats {
    pub fn record_turn(
        &mut self,
        ttft_ms: Option<u128>,
        total_ms: u128,
        usage: &TurnUsage,
    ) {
        self.turns += 1;
        self.prompt_tokens += usage.prompt_tokens;
        self.completion_tokens += usage.completion_tokens;
        self.cached_tokens += usage.cached_tokens;
        self.total_ms += total_ms;
        self.last_ttft_ms = ttft_ms;
        self.last_total_ms = total_ms;
        if let Some(t) = ttft_ms {
            self.ttft_sum_ms += t;
            self.ttft_count += 1;
        }
        if usage.is_estimated {
            self.has_estimated = true;
        }
        let gen_ms = total_ms.saturating_sub(ttft_ms.unwrap_or(0)).max(1);
        self.last_tokens_per_sec = ((usage.completion_tokens as f64) * 1000.0 / (gen_ms as f64))
            .round() as u64;
    }

    pub fn avg_ttft_ms(&self) -> Option<u128> {
        if self.ttft_count == 0 {
            None
        } else {
            Some(self.ttft_sum_ms / (self.ttft_count as u128))
        }
    }

    pub fn cache_hit_pct(&self) -> u64 {
        if self.prompt_tokens == 0 {
            0
        } else {
            ((self.cached_tokens as f64 / self.prompt_tokens as f64) * 100.0)
                .round()
                .min(100.0) as u64
        }
    }
}

#[derive(Debug, Clone)]
pub struct ContextSummary {
    pub total_messages: usize,
    pub system_messages: usize,
    pub user_messages: usize,
    pub assistant_messages: usize,
    pub tool_messages: usize,
    pub total_chars: usize,
    pub budget_chars: usize,
}

pub struct AgentHarness {
    config: Arc<HarnessConfig>,
    sandbox: Arc<WorkspaceSandbox>,
    registry: Arc<ToolRegistry>,
    client: Client,
    messages: Vec<ChatMessage>,
    todos: Arc<Mutex<Vec<TodoItem>>>,
    stats: SessionStats,
    system_prompt: String,
}

impl AgentHarness {
    pub fn new(config: HarnessConfig, sandbox: WorkspaceSandbox) -> Self {
        let system_prompt = format!(
            "You are ForgeCode, a local-first coding agent operating strictly inside '{}'. \
             Never fabricate file contents—always inspect via read_file, glob, grep, or ast_symbols first. \
             Prefer surgical edit_file patches over full rewrites. Keep responses concise and grounded in tool output.",
            sandbox.root().display()
        );

        Self {
            config: Arc::new(config),
            sandbox: Arc::new(sandbox),
            registry: Arc::new(ToolRegistry::default_codebase_tools()),
            client: Client::builder()
                .tcp_nodelay(true)
                .pool_max_idle_per_host(4)
                .build()
                .expect("HTTP client"),
            messages: vec![ChatMessage::system(system_prompt.clone())],
            todos: Arc::new(Mutex::new(Vec::new())),
            stats: SessionStats::default(),
            system_prompt,
        }
    }

    pub fn config(&self) -> &HarnessConfig {
        &self.config
    }

    pub fn sandbox(&self) -> &WorkspaceSandbox {
        &self.sandbox
    }

    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    pub fn stats(&self) -> &SessionStats {
        &self.stats
    }

    pub fn set_model(&mut self, model: impl Into<String>) {
        Arc::make_mut(&mut self.config).model = model.into();
    }

    pub fn set_provider(&mut self, provider: ProviderKind, base_url: Option<String>, model: Option<String>) {
        let cfg = Arc::make_mut(&mut self.config);
        cfg.provider = provider;
        cfg.base_url = HarnessConfig::resolve_base_url(provider, base_url);
        cfg.model = HarnessConfig::resolve_model(provider, model);
        let (api_key, api_key_kind) = HarnessConfig::env_credential_for(provider)
            .map(|(key, kind)| (Some(key), kind))
            .unwrap_or((None, crate::config::ApiKeyKind::Bearer));
        cfg.api_key = api_key;
        cfg.api_key_kind = api_key_kind;
    }

    pub fn set_policy(&mut self, policy: PermissionPolicy) {
        Arc::make_mut(&mut self.config).permission_policy = policy;
    }

    pub fn set_temperature(&mut self, temp: f32) {
        Arc::make_mut(&mut self.config).temperature = temp.clamp(0.0, 1.0);
    }

    pub fn set_max_turns(&mut self, turns: usize) {
        Arc::make_mut(&mut self.config).max_turns = turns.clamp(1, 64);
    }

    pub fn rotate_session(&mut self, explicit_id: Option<String>) -> String {
        let next_id = explicit_id.unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            format!("forge-{nanos}-{:x}", std::process::id())
        });
        Arc::make_mut(&mut self.config).session_id = next_id.clone();
        next_id
    }

    pub fn clear_session(&mut self) -> usize {
        let cleared = self.messages.len().saturating_sub(1);
        self.messages.clear();
        self.messages.push(ChatMessage::system(self.system_prompt.clone()));
        self.stats = SessionStats::default();
        self.rotate_session(None);
        cleared
    }

    pub fn rewind_last_turn(&mut self) -> usize {
        let mut removed = 0usize;
        while self.messages.len() > 1 {
            let pop_role = self.messages.last().map(|m| m.role.clone());
            self.messages.pop();
            removed += 1;
            if matches!(pop_role, Some(Role::User)) {
                break;
            }
        }
        removed
    }

    pub fn compact_now(&mut self) -> (usize, usize) {
        if self.messages.len() <= 3 {
            return (0, 0);
        }
        let before_chars: usize = self
            .messages
            .iter()
            .filter_map(|m| m.content.as_ref().map(|c| c.len()))
            .sum();

        // Keep system prompt (index 0) and the last 2 messages.
        let keep_tail = 2usize.min(self.messages.len().saturating_sub(1));
        let remove_end = self.messages.len() - keep_tail;
        let removed_msgs = if remove_end > 1 {
            let count = remove_end - 1;
            self.messages.drain(1..remove_end);
            count
        } else {
            0
        };

        let after_chars: usize = self
            .messages
            .iter()
            .filter_map(|m| m.content.as_ref().map(|c| c.len()))
            .sum();

        (removed_msgs, before_chars.saturating_sub(after_chars))
    }

    pub fn context_summary(&self) -> ContextSummary {
        let mut system_messages = 0;
        let mut user_messages = 0;
        let mut assistant_messages = 0;
        let mut tool_messages = 0;
        let mut total_chars = 0;

        for m in &self.messages {
            total_chars += m.content.as_ref().map(|c| c.len()).unwrap_or(0);
            match m.role {
                Role::System => system_messages += 1,
                Role::User => user_messages += 1,
                Role::Assistant => assistant_messages += 1,
                Role::Tool => tool_messages += 1,
            }
        }

        ContextSummary {
            total_messages: self.messages.len(),
            system_messages,
            user_messages,
            assistant_messages,
            tool_messages,
            total_chars,
            budget_chars: self.config.context_char_budget,
        }
    }

    pub async fn todos_snapshot(&self) -> Vec<TodoItem> {
        self.todos.lock().await.clone()
    }

    pub async fn fetch_models(&self) -> Result<Vec<String>> {
        fetch_endpoint_models(&self.client, &self.config).await
    }

    pub async fn run_direct_tool(&self, tool_name: &str, args: Value) -> Result<String> {
        let Some(tool) = self.registry.get(tool_name) else {
            anyhow::bail!("Unknown tool '{tool_name}'");
        };
        let ctx = ToolContext {
            sandbox: Arc::clone(&self.sandbox),
            config: Arc::clone(&self.config),
            todos: Arc::clone(&self.todos),
        };
        tool.execute(args, &ctx).await
    }

    pub async fn run_direct_shell(&self, cmd: &str) -> Result<String> {
        self.run_direct_tool("bash", json!({ "command": cmd })).await
    }

    pub fn export_markdown(&self) -> String {
        let mut md = format!(
            "# ForgeCode Session Transcript\n\n- Workspace: `{}`\n- Provider: `{}`\n- Model: `{}`\n- Session: `{}`\n\n---\n\n",
            self.sandbox.root().display(),
            self.config.provider,
            self.config.model,
            self.config.session_id
        );
        for m in &self.messages {
            if matches!(m.role, Role::System) {
                continue;
            }
            let heading = match m.role {
                Role::User => "## User",
                Role::Assistant => "## Assistant",
                Role::Tool => "## Tool Output",
                Role::System => "## System",
            };
            md.push_str(heading);
            if let Some(name) = &m.name {
                md.push_str(&format!(" (`{name}`)"));
            }
            md.push_str("\n\n");
            if let Some(content) = &m.content {
                md.push_str(content);
                md.push_str("\n\n");
            }
            if let Some(calls) = &m.tool_calls {
                for c in calls {
                    md.push_str(&format!(
                        "- Tool call: `{}` `{}`\n",
                        c.function.name, c.function.arguments
                    ));
                }
                md.push('\n');
            }
        }
        md
    }

    pub async fn run_prompt(&mut self, user_prompt: &str) -> Result<()> {
        self.messages.push(ChatMessage::user(user_prompt));
        let definitions = self.registry.definitions();

        for turn in 1..=self.config.max_turns {
            self.compact_context_if_needed();

            let (tx, mut rx) = mpsc::unbounded_channel();
            let printer = tokio::spawn(async move {
                let mut stdout = io::stdout();
                while let Some(ev) = rx.recv().await {
                    match ev {
                        StreamEvent::ReasoningDelta(d) => {
                            let _ = write!(stdout, "\x1b[2m{d}\x1b[0m");
                            let _ = stdout.flush();
                        }
                        StreamEvent::TextDelta(d) => {
                            let _ = write!(stdout, "{d}");
                            let _ = stdout.flush();
                        }
                        StreamEvent::ToolCallReady(tc) => {
                            let _ = writeln!(stdout, "\n\x1b[33m[tool]\x1b[0m {} {}", tc.function.name, tc.function.arguments);
                        }
                        StreamEvent::Completed { ttft_ms, total_ms, usage, .. } => {
                            let ttft = ttft_ms.map(|v| format!("{v}ms")).unwrap_or_else(|| "-".into());
                            let tilde = if usage.is_estimated { "~" } else { "" };
                            let cache = if usage.cached_tokens > 0 {
                                format!(" cached={}", usage.cached_tokens)
                            } else {
                                String::new()
                            };
                            let _ = writeln!(
                                stdout,
                                "\n\x1b[2m[turn completed: ttft={ttft} total={total_ms}ms tokens={}{}in/{}{}out{cache}]\x1b[0m",
                                tilde, usage.prompt_tokens, tilde, usage.completion_tokens
                            );
                        }
                    }
                }
            });

            let output = stream_chat_completion(
                &self.client,
                &self.config,
                &self.messages,
                &definitions,
                tx,
            )
            .await?;
            let _ = printer.await;

            self.stats.record_turn(output.ttft_ms, output.total_ms, &output.usage);
            self.messages.push(ChatMessage::assistant(
                output.content.clone(),
                output.tool_calls.clone(),
            ));

            if output.tool_calls.is_empty() {
                break;
            }

            let results = self.execute_tool_batch(output.tool_calls).await;
            for (tc, result_text) in results {
                self.messages.push(ChatMessage::tool_result(
                    tc.id,
                    tc.function.name,
                    result_text,
                ));
            }

            if turn == self.config.max_turns {
                println!("\n[harness] Reached max_turns ({})", self.config.max_turns);
            }
        }

        Ok(())
    }

    /// Runs read-only tools concurrently via join_all and mutating tools sequentially.
    async fn execute_tool_batch(&self, calls: Vec<ToolCall>) -> Vec<(ToolCall, String)> {
        let ctx = ToolContext {
            sandbox: Arc::clone(&self.sandbox),
            config: Arc::clone(&self.config),
            todos: Arc::clone(&self.todos),
        };

        let all_read_only = calls.iter().all(|c| {
            self.registry
                .get(&c.function.name)
                .map(|t| t.is_read_only())
                .unwrap_or(false)
        });

        if all_read_only && calls.len() > 1 {
            let futs = calls.into_iter().map(|tc| {
                let reg = Arc::clone(&self.registry);
                let ctx_c = ctx.clone();
                let policy = self.config.permission_policy;
                async move {
                    let res = execute_single(&reg, &tc, &ctx_c, policy).await;
                    (tc, res)
                }
            });
            join_all(futs).await
        } else {
            let mut out = Vec::with_capacity(calls.len());
            for tc in calls {
                let res = execute_single(&self.registry, &tc, &ctx, self.config.permission_policy).await;
                out.push((tc, res));
            }
            out
        }
    }

    /// Trims oldest non-system turns when context approaches local model window limits.
    fn compact_context_if_needed(&mut self) {
        let total_chars: usize = self
            .messages
            .iter()
            .filter_map(|m| m.content.as_ref().map(|c| c.len()))
            .sum();

        if total_chars > self.config.context_char_budget && self.messages.len() > 6 {
            let remove_count = (self.messages.len() / 3).max(2);
            self.messages.drain(1..=remove_count.min(self.messages.len() - 2));
        }
    }
}

async fn execute_single(
    registry: &ToolRegistry,
    tc: &ToolCall,
    ctx: &ToolContext,
    policy: crate::config::PermissionPolicy,
) -> String {
    let started = Instant::now();
    let Some(tool) = registry.get(&tc.function.name) else {
        return format!("Error: unknown tool '{}'", tc.function.name);
    };

    if registry.requires_approval(&tc.function.name, policy) {
        print!("Allow '{}' with {}? [y/N]: ", tc.function.name, tc.function.arguments);
        let _ = io::stdout().flush();
        let mut line = String::new();
        if io::stdin().read_line(&mut line).is_err() || !matches!(line.trim(), "y" | "Y" | "yes") {
            return "Tool execution denied by user.".to_string();
        }
    }

    let args: Value = match serde_json::from_str(&tc.function.arguments) {
        Ok(v) => v,
        Err(e) => return format!("Error parsing tool JSON arguments: {e}"),
    };

    match tool.execute(args, ctx).await {
        Ok(output) => {
            println!("\x1b[32m[ok]\x1b[0m {} ({}ms)", tc.function.name, started.elapsed().as_millis());
            output
        }
        Err(err) => {
            println!("\x1b[31m[err]\x1b[0m {} ({}ms): {err}", tc.function.name, started.elapsed().as_millis());
            format!("Tool error: {err}")
        }
    }
}
