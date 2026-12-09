use crate::config::{ApiKeyKind, HarnessConfig, ProviderKind};
use crate::protocol::{
    AnthropicStreamChunk, ChatMessage, OllamaStreamChunk, OpenAiStreamChunk, Role, ToolCall,
    ToolDefinition, ToolFunctionCall,
};
use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use reqwest::{Client, RequestBuilder};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Default)]
pub struct TurnUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub is_estimated: bool,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    ReasoningDelta(String),
    TextDelta(String),
    ToolCallReady(ToolCall),
    Completed {
        ttft_ms: Option<u128>,
        total_ms: u128,
        tokens_approx: usize,
        usage: TurnUsage,
    },
}

#[derive(Debug, Clone)]
pub struct TurnOutput {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub ttft_ms: Option<u128>,
    pub total_ms: u128,
    pub usage: TurnUsage,
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

/// Join a base URL with an Anthropic suffix (`/messages`, `/models`),
/// tolerating bases given with or without the `/v1` prefix (Claude Code
/// style ANTHROPIC_BASE_URL values have no `/v1` suffix).
fn anthropic_url(base: &str, suffix: &str) -> String {
    let mut origin = base.trim_end_matches('/');
    // Tolerate bases given as a full endpoint (…/v1/messages or
    // …/v1/models): strip the endpoint, then re-join the wanted suffix.
    for known in ["/v1/messages", "/v1/models", "/messages", "/models"] {
        if let Some(stripped) = origin.strip_suffix(known) {
            origin = stripped;
            break;
        }
    }
    if origin.ends_with("/v1") {
        format!("{origin}{suffix}")
    } else {
        format!("{origin}/v1{suffix}")
    }
}

/// Convert the harness-internal message list into an Anthropic Messages
/// request body. System messages become the top-level `system` field,
/// assistant tool calls become `tool_use` content blocks, and consecutive
/// tool results are grouped into a single user message carrying
/// `tool_result` blocks, as the Messages API expects.
fn build_anthropic_payload(
    config: &HarnessConfig,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
) -> Value {
    let mut system_parts: Vec<String> = Vec::new();
    let mut out_messages: Vec<Value> = Vec::new();
    let mut pending_tool_results: Vec<Value> = Vec::new();

    for msg in messages {
        match &msg.role {
            Role::System => {
                if let Some(content) = &msg.content {
                    if !content.trim().is_empty() {
                        system_parts.push(content.clone());
                    }
                }
            }
            Role::Tool => {
                pending_tool_results.push(json!({
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id.clone().unwrap_or_default(),
                    "content": msg.content.clone().unwrap_or_default(),
                }));
            }
            Role::Assistant => {
                if !pending_tool_results.is_empty() {
                    out_messages.push(json!({
                        "role": "user",
                        "content": std::mem::take(&mut pending_tool_results),
                    }));
                }
                let mut blocks: Vec<Value> = Vec::new();
                if let Some(content) = &msg.content {
                    if !content.trim().is_empty() {
                        blocks.push(json!({"type": "text", "text": content}));
                    }
                }
                if let Some(calls) = &msg.tool_calls {
                    for tc in calls {
                        // Messages API requires input to be an object;
                        // unparseable or non-object arguments coerce to {}
                        // instead of rejecting the whole request.
                        let parsed: Value = serde_json::from_str(&tc.function.arguments)
                            .unwrap_or_else(|_| json!({}));
                        let input = if parsed.is_object() { parsed } else { json!({}) };
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.function.name,
                            "input": input,
                        }));
                    }
                }
                // Empty assistant turns emit no message at all; an empty
                // text block would be rejected by the API.
                if !blocks.is_empty() {
                    out_messages.push(json!({"role": "assistant", "content": blocks}));
                }
            }
            Role::User => {
                if !pending_tool_results.is_empty() {
                    out_messages.push(json!({
                        "role": "user",
                        "content": std::mem::take(&mut pending_tool_results),
                    }));
                }
                if let Some(content) = &msg.content {
                    if !content.trim().is_empty() {
                        out_messages.push(json!({
                            "role": "user",
                            "content": [{"type": "text", "text": content}],
                        }));
                    }
                }
            }
        }
    }
    if !pending_tool_results.is_empty() {
        out_messages.push(json!({
            "role": "user",
            "content": pending_tool_results,
        }));
    }
    let mut out_messages = sanitize_anthropic_messages(out_messages);
    if out_messages.is_empty() {
        out_messages.push(json!({
            "role": "user",
            "content": [{"type": "text", "text": "Continue from the retained context."}],
        }));
    }

    // No temperature: non-default sampling parameters return HTTP 400 on
    // current Claude models, and the harness default (0.2) is non-default.
    let mut payload = json!({
        "model": config.model,
        "max_tokens": config.max_tokens,
        "messages": out_messages,
        "stream": true,
    });
    if !system_parts.is_empty() {
        payload["system"] = Value::String(system_parts.join("\n\n"));
    }
    if !tools.is_empty() {
        payload["tools"] = Value::Array(
            tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.function.name,
                        "description": t.function.description,
                        "input_schema": t.function.parameters,
                    })
                })
                .collect(),
        );
    }
    payload
}

/// Make a converted message list safe to send to the Messages API after
/// compaction or other history surgery: drop leading assistant messages
/// (first message must be user), drop `tool_result` blocks whose ids do
/// not match the immediately preceding assistant `tool_use` blocks, drop
/// empty text blocks, and order tool results before any text in a user
/// message.
fn sanitize_anthropic_messages(messages: Vec<Value>) -> Vec<Value> {
    fn block_type(block: &Value) -> Option<&str> {
        block.get("type").and_then(|v| v.as_str())
    }

    let mut out: Vec<Value> = Vec::new();
    let mut valid_tool_ids: Vec<String> = Vec::new();
    for msg in messages {
        match msg.get("role").and_then(|v| v.as_str()) {
            Some("assistant") => {
                let has_user = !out.is_empty();
                valid_tool_ids = msg
                    .get("content")
                    .and_then(|v| v.as_array())
                    .map(|blocks| {
                        blocks
                            .iter()
                            .filter(|b| block_type(b) == Some("tool_use"))
                            .filter_map(|b| {
                                b.get("id").and_then(|v| v.as_str()).map(|s| s.to_string())
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if has_user {
                    out.push(msg);
                } else {
                    // Leading assistant turns are dropped, and their tool
                    // ids must not validate following tool results.
                    valid_tool_ids.clear();
                }
            }
            Some("user") => {
                let blocks = msg
                    .get("content")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let mut results: Vec<Value> = Vec::new();
                let mut rest: Vec<Value> = Vec::new();
                for block in &blocks {
                    match block_type(block) {
                        Some("tool_result") => {
                            let id = block
                                .get("tool_use_id")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default();
                            if valid_tool_ids.iter().any(|x| x == id) {
                                results.push(block.clone());
                            }
                        }
                        Some("text") => {
                            let text = block.get("text").and_then(|v| v.as_str()).unwrap_or("");
                            if !text.trim().is_empty() {
                                rest.push(block.clone());
                            }
                        }
                        _ => rest.push(block.clone()),
                    }
                }
                valid_tool_ids.clear();
                if results.is_empty() && rest.is_empty() {
                    continue;
                }
                results.extend(rest);
                let mut cleaned = msg.clone();
                cleaned["content"] = Value::Array(results);
                out.push(cleaned);
            }
            _ => {}
        }
    }
    out
}

/// Attach credentials to a request. Anthropic requests carry exactly one
/// credential header, matching Claude Code: Bearer for auth tokens,
/// x-api-key for API keys. All other providers use Bearer.
fn apply_auth(mut req: RequestBuilder, config: &HarnessConfig) -> RequestBuilder {
    if config.provider.uses_anthropic_wire() {
        req = req.header("anthropic-version", "2023-06-01");
        if let Some(key) = &config.api_key {
            if !key.is_empty() {
                req = match config.api_key_kind {
                    ApiKeyKind::Bearer => req.bearer_auth(key),
                    ApiKeyKind::XApiKey => req.header("x-api-key", key.as_str()),
                };
            }
        }
    } else if let Some(key) = &config.api_key {
        if !key.is_empty() {
            req = req.bearer_auth(key);
        }
    }
    req
}

pub async fn fetch_endpoint_models(client: &Client, config: &HarnessConfig) -> Result<Vec<String>> {
    let base = config.base_url.trim_end_matches('/');
    let url = match config.provider {
        ProviderKind::Ollama => format!("{base}/api/tags"),
        ProviderKind::Anthropic => anthropic_url(base, "/models"),
        ProviderKind::OpenaiCompat
        | ProviderKind::Kllm
        | ProviderKind::OpencodeFree
        | ProviderKind::OpencodeGo => {
            if base.ends_with("/v1") {
                format!("{base}/models")
            } else {
                format!("{base}/v1/models")
            }
        }
    };

    let mut req = apply_auth(client.get(&url).timeout(Duration::from_secs(6)), config);

    let resp = req
        .send()
        .await
        .with_context(|| format!("Failed to reach model catalog at {url}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("Model catalog returned HTTP {status}: {body}");
    }

    let payload: Value = resp.json().await.context("Invalid JSON from model catalog")?;
    let mut models = Vec::new();

    match config.provider {
        ProviderKind::Ollama => {
            if let Some(arr) = payload.get("models").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                        models.push(name.to_string());
                    }
                }
            }
        }
        ProviderKind::Anthropic => {
            if let Some(arr) = payload.get("data").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                        models.push(id.to_string());
                    }
                }
            }
        }
        ProviderKind::OpencodeFree => {
            if let Some(arr) = payload.get("data").and_then(|v| v.as_array()) {
                for item in arr {
                    let input_price = item["cost"]["text"]["input"]["price"].as_f64();
                    let output_price = item["cost"]["text"]["output"]["price"].as_f64();
                    let tools_ok = item["capabilities"]["tools"]["supported"].as_bool().unwrap_or(true);
                    if input_price == Some(0.0) && output_price == Some(0.0) && tools_ok {
                        if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                            models.push(id.to_string());
                        }
                    }
                }
            }
        }
        ProviderKind::OpencodeGo | ProviderKind::OpenaiCompat | ProviderKind::Kllm => {
            if let Some(arr) = payload.get("data").and_then(|v| v.as_array()) {
                for item in arr {
                    let tools_ok = item["capabilities"]["tools"]["supported"].as_bool().unwrap_or(true);
                    if tools_ok {
                        if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                            models.push(id.to_string());
                        }
                    }
                }
            }
        }
    }

    Ok(models)
}

pub async fn stream_chat_completion(
    client: &Client,
    config: &HarnessConfig,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    tx: mpsc::UnboundedSender<StreamEvent>,
) -> Result<TurnOutput> {
    let started = Instant::now();
    let mut first_token_ms: Option<u128> = None;

    let (url, body) = match config.provider {
        ProviderKind::Anthropic => {
            let endpoint = anthropic_url(&config.base_url, "/messages");
            let payload = build_anthropic_payload(config, messages, tools);
            (endpoint, payload)
        }
        ProviderKind::Ollama => {
            let base = config.base_url.trim_end_matches('/');
            let endpoint = format!("{base}/api/chat");
            let payload = json!({
                "model": config.model,
                "messages": messages,
                "tools": tools,
                "stream": true,
                "options": {
                    "temperature": config.temperature,
                    "num_predict": config.max_tokens
                }
            });
            (endpoint, payload)
        }
        ProviderKind::OpenaiCompat
        | ProviderKind::Kllm
        | ProviderKind::OpencodeFree
        | ProviderKind::OpencodeGo => {
            let base = config.base_url.trim_end_matches('/');
            let endpoint = if base.ends_with("/v1") {
                format!("{base}/chat/completions")
            } else {
                format!("{base}/v1/chat/completions")
            };
            let payload = json!({
                "model": config.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "parallel_tool_calls": true,
                "stream": true,
                "stream_options": { "include_usage": true },
                "temperature": config.temperature,
                "max_tokens": config.max_tokens
            });
            (endpoint, payload)
        }
    };

    let mut req = apply_auth(client.post(&url).json(&body), config);
    if matches!(config.provider, ProviderKind::OpencodeFree | ProviderKind::OpencodeGo) {
        req = req.header("x-opencode-session", &config.session_id);
    }

    let response = req
        .send()
        .await
        .with_context(|| format!("Failed to reach LLM endpoint at {url}"))?;

    if !response.status().is_success() {
        let status = response.status();
        let err_body = response.text().await.unwrap_or_default();
        bail!("LLM endpoint returned HTTP {status}: {err_body}");
    }

    let mut byte_stream = response.bytes_stream();
    let mut buffer = String::with_capacity(4096);
    let mut full_content = String::new();
    let mut partial_calls: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
    let mut finalized_ollama_calls: Vec<ToolCall> = Vec::new();
    let mut approx_tokens = 0usize;
    let mut reported_usage: Option<TurnUsage> = None;
    let mut anthropic_input_tokens: Option<u64> = None;
    let mut anthropic_cache_read_tokens: u64 = 0;
    let mut anthropic_cache_creation_tokens: u64 = 0;
    let mut anthropic_stream_error: Option<String> = None;

    while let Some(chunk_res) = byte_stream.next().await {
        let chunk = chunk_res.context("Network error while streaming from LLM")?;
        let text = String::from_utf8_lossy(&chunk);
        buffer.push_str(&text);

        while let Some(newline_pos) = buffer.find('\n') {
            let line = buffer[..newline_pos].trim().to_string();
            buffer.drain(..=newline_pos);

            if line.is_empty() {
                continue;
            }

            match config.provider {
                ProviderKind::Ollama => {
                    if let Ok(parsed) = serde_json::from_str::<OllamaStreamChunk>(&line) {
                        if parsed.done == Some(true)
                            && (parsed.prompt_eval_count.is_some() || parsed.eval_count.is_some())
                        {
                            reported_usage = Some(TurnUsage {
                                prompt_tokens: parsed.prompt_eval_count.unwrap_or(0),
                                completion_tokens: parsed.eval_count.unwrap_or(0),
                                cached_tokens: 0,
                                is_estimated: false,
                            });
                        }
                        if let Some(msg) = parsed.message {
                            if let Some(delta) = msg.content {
                                if !delta.is_empty() {
                                    if first_token_ms.is_none() {
                                        first_token_ms = Some(started.elapsed().as_millis());
                                    }
                                    approx_tokens += 1;
                                    full_content.push_str(&delta);
                                    let _ = tx.send(StreamEvent::TextDelta(delta));
                                }
                            }
                            if let Some(calls) = msg.tool_calls {
                                for (idx, call) in calls.into_iter().enumerate() {
                                    let args = match call.function.arguments {
                                        Value::String(s) => s,
                                        other => other.to_string(),
                                    };
                                    let tc = ToolCall {
                                        id: format!("ollama_call_{idx}_{}", finalized_ollama_calls.len()),
                                        kind: "function".to_string(),
                                        function: ToolFunctionCall {
                                            name: call.function.name,
                                            arguments: args,
                                        },
                                    };
                                    let _ = tx.send(StreamEvent::ToolCallReady(tc.clone()));
                                    finalized_ollama_calls.push(tc);
                                }
                            }
                        }
                    }
                }
                ProviderKind::Anthropic => {
                    let payload = match line.strip_prefix("data:") {
                        Some(rest) => rest.trim(),
                        None => continue,
                    };
                    if payload.is_empty() || payload == "[DONE]" {
                        continue;
                    }
                    if let Ok(parsed) = serde_json::from_str::<AnthropicStreamChunk>(payload) {
                        if parsed.kind == "error" {
                            anthropic_stream_error = Some(match &parsed.error {
                                Some(err) => format!(
                                    "{}: {}",
                                    err.kind,
                                    err.message.clone().unwrap_or_else(|| "unknown error".to_string())
                                ),
                                None => "unknown stream error".to_string(),
                            });
                        }
                        match parsed.kind.as_str() {
                            "message_start" => {
                                if let Some(usage) = parsed.message.and_then(|m| m.usage) {
                                    anthropic_input_tokens = usage.input_tokens;
                                    anthropic_cache_read_tokens =
                                        usage.cache_read_input_tokens.unwrap_or(0);
                                    anthropic_cache_creation_tokens =
                                        usage.cache_creation_input_tokens.unwrap_or(0);
                                }
                            }
                            "content_block_start" => {
                                if let Some(block) = parsed.content_block {
                                    let start_index = parsed.index.unwrap_or(0);
                                    match block.kind.clone().as_str() {
                                        "tool_use" => {
                                            let entry =
                                                partial_calls.entry(start_index).or_default();
                                            entry.id = block.id.unwrap_or_default();
                                            entry.name = block.name.unwrap_or_default();
                                            // Spec servers send an {} placeholder here and
                                            // stream the real input as deltas; compatible
                                            // servers may populate it directly.
                                            if let Some(input) = block.input {
                                                if input
                                                    .as_object()
                                                    .map(|o| !o.is_empty())
                                                    .unwrap_or(false)
                                                {
                                                    entry.arguments = input.to_string();
                                                }
                                            }
                                        }
                                        "text" => {
                                            if let Some(text) = block.text {
                                                if !text.is_empty() {
                                                    if first_token_ms.is_none() {
                                                        first_token_ms =
                                                            Some(started.elapsed().as_millis());
                                                    }
                                                    approx_tokens += 1;
                                                    full_content.push_str(&text);
                                                    let _ = tx.send(StreamEvent::TextDelta(text));
                                                }
                                            }
                                        }
                                        "thinking" => {
                                            if let Some(thinking) = block.thinking {
                                                if !thinking.is_empty() {
                                                    if first_token_ms.is_none() {
                                                        first_token_ms =
                                                            Some(started.elapsed().as_millis());
                                                    }
                                                    let _ =
                                                        tx.send(StreamEvent::ReasoningDelta(thinking));
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            "content_block_delta" => {
                                if let Some(delta) = parsed.delta {
                                    match delta.kind.as_str() {
                                        "text_delta" => {
                                            if let Some(text) = delta.text {
                                                if !text.is_empty() {
                                                    if first_token_ms.is_none() {
                                                        first_token_ms =
                                                            Some(started.elapsed().as_millis());
                                                    }
                                                    approx_tokens += 1;
                                                    full_content.push_str(&text);
                                                    let _ = tx.send(StreamEvent::TextDelta(text));
                                                }
                                            }
                                        }
                                        "thinking_delta" => {
                                            if let Some(thinking) = delta.thinking {
                                                if !thinking.is_empty() {
                                                    if first_token_ms.is_none() {
                                                        first_token_ms =
                                                            Some(started.elapsed().as_millis());
                                                    }
                                                    let _ =
                                                        tx.send(StreamEvent::ReasoningDelta(thinking));
                                                }
                                            }
                                        }
                                        "input_json_delta" => {
                                            if let Some(partial) = delta.partial_json {
                                                partial_calls
                                                    .entry(parsed.index.unwrap_or(0))
                                                    .or_default()
                                                    .arguments
                                                    .push_str(&partial);
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            "message_delta" => {
                                if let Some(usage) = parsed.usage {
                                    // Compatible servers may report input/cache
                                    // counters only here, not in message_start.
                                    if usage.input_tokens.is_some() {
                                        anthropic_input_tokens = usage.input_tokens;
                                    }
                                    if let Some(v) = usage.cache_read_input_tokens {
                                        anthropic_cache_read_tokens = v;
                                    }
                                    if let Some(v) = usage.cache_creation_input_tokens {
                                        anthropic_cache_creation_tokens = v;
                                    }
                                    if let (Some(output), Some(input)) =
                                        (usage.output_tokens, anthropic_input_tokens)
                                    {
                                        reported_usage = Some(TurnUsage {
                                            prompt_tokens: input
                                                + anthropic_cache_read_tokens
                                                + anthropic_cache_creation_tokens,
                                            completion_tokens: output,
                                            cached_tokens: anthropic_cache_read_tokens,
                                            is_estimated: false,
                                        });
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                ProviderKind::OpenaiCompat
                | ProviderKind::Kllm
                | ProviderKind::OpencodeFree
                | ProviderKind::OpencodeGo => {
                    let payload = match line.strip_prefix("data:") {
                        Some(rest) => rest.trim(),
                        None => continue,
                    };
                    if payload == "[DONE]" {
                        break;
                    }
                    if let Ok(parsed) = serde_json::from_str::<OpenAiStreamChunk>(payload) {
                        if let Some(usage) = parsed.usage {
                            reported_usage = Some(TurnUsage {
                                prompt_tokens: usage.prompt_tokens.unwrap_or(0),
                                completion_tokens: usage.completion_tokens.unwrap_or(0),
                                cached_tokens: usage
                                    .prompt_tokens_details
                                    .as_ref()
                                    .and_then(|d| d.cached_tokens)
                                    .unwrap_or(0),
                                is_estimated: false,
                            });
                        }
                        for choice in parsed.choices {
                            if let Some(reasoning) = choice.delta.reasoning_content {
                                if !reasoning.is_empty() {
                                    if first_token_ms.is_none() {
                                        first_token_ms = Some(started.elapsed().as_millis());
                                    }
                                    let _ = tx.send(StreamEvent::ReasoningDelta(reasoning));
                                }
                            }
                            if let Some(content) = choice.delta.content {
                                if !content.is_empty() {
                                    if first_token_ms.is_none() {
                                        first_token_ms = Some(started.elapsed().as_millis());
                                    }
                                    approx_tokens += 1;
                                    full_content.push_str(&content);
                                    let _ = tx.send(StreamEvent::TextDelta(content));
                                }
                            }
                            if let Some(deltas) = choice.delta.tool_calls {
                                for tc_delta in deltas {
                                    let idx = tc_delta.index.unwrap_or(0);
                                    let entry = partial_calls.entry(idx).or_default();
                                    if let Some(id) = tc_delta.id {
                                        if !id.is_empty() {
                                            entry.id = id;
                                        }
                                    }
                                    if let Some(func) = tc_delta.function {
                                        if let Some(name) = func.name {
                                            entry.name.push_str(&name);
                                        }
                                        if let Some(args) = func.arguments {
                                            entry.arguments.push_str(&args);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // A mid-stream provider error invalidates the whole turn: never
    // finalize or execute tool calls accumulated before the error.
    if let Some(err) = anthropic_stream_error {
        bail!("Anthropic stream error: {err}");
    }

    let mut tool_calls = finalized_ollama_calls;
    for (idx, partial) in partial_calls {
        if !partial.name.is_empty() {
            let tc = ToolCall {
                id: if partial.id.is_empty() {
                    format!("call_{idx}")
                } else {
                    partial.id
                },
                kind: "function".to_string(),
                function: ToolFunctionCall {
                    name: partial.name,
                    arguments: if partial.arguments.is_empty() {
                        "{}".to_string()
                    } else {
                        partial.arguments
                    },
                },
            };
            let _ = tx.send(StreamEvent::ToolCallReady(tc.clone()));
            tool_calls.push(tc);
        }
    }

    let total_ms = started.elapsed().as_millis();
    let usage = reported_usage.unwrap_or_else(|| {
        let prompt_chars: usize = messages
            .iter()
            .filter_map(|m| m.content.as_ref().map(|c| c.len()))
            .sum();
        let out_chars = full_content.len()
            + tool_calls
                .iter()
                .map(|c| c.function.name.len() + c.function.arguments.len())
                .sum::<usize>();
        TurnUsage {
            prompt_tokens: ((prompt_chars as f64) / 4.0).ceil() as u64,
            completion_tokens: (((out_chars as f64) / 4.0).ceil() as u64).max(approx_tokens as u64),
            cached_tokens: 0,
            is_estimated: true,
        }
    });

    let _ = tx.send(StreamEvent::Completed {
        ttft_ms: first_token_ms,
        total_ms,
        tokens_approx: approx_tokens,
        usage: usage.clone(),
    });

    Ok(TurnOutput {
        content: full_content,
        tool_calls,
        ttft_ms: first_token_ms,
        total_ms,
        usage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PermissionPolicy;
    use crate::protocol::ToolFunctionDefinition;
    use std::path::PathBuf;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn test_config(provider: ProviderKind, base_url: String) -> HarnessConfig {
        HarnessConfig {
            provider,
            base_url,
            model: "test-model".to_string(),
            api_key: Some("test-key".to_string()),
            api_key_kind: if provider == ProviderKind::Anthropic {
                ApiKeyKind::XApiKey
            } else {
                ApiKeyKind::Bearer
            },
            session_id: "test-session".to_string(),
            workspace_root: PathBuf::from("."),
            temperature: 0.2,
            max_tokens: 1024,
            max_turns: 1,
            context_char_budget: 96_000,
            command_timeout_secs: 5,
            permission_policy: PermissionPolicy::ReadAuto,
        }
    }

    fn sample_tools() -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            kind: "function",
            function: ToolFunctionDefinition {
                name: "read_file".to_string(),
                description: "Read a file".to_string(),
                parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            },
        }]
    }

    fn tool_call(id: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            kind: "function".to_string(),
            function: ToolFunctionCall {
                name: "read_file".to_string(),
                arguments: arguments.to_string(),
            },
        }
    }

    #[test]
    fn anthropic_payload_sanitizes_orphans_and_empty_blocks() {
        let config = test_config(ProviderKind::Anthropic, "https://example.invalid".to_string());
        let messages = vec![
            // Leading assistant (+ its tool call) must be dropped, which
            // also orphans the following tool result.
            ChatMessage::assistant(
                "leading".to_string(),
                vec![tool_call("toolu_lead", "{\"path\":\"x.rs\"}")],
            ),
            ChatMessage::tool_result("toolu_lead".to_string(), "read_file".to_string(), "orphan".to_string()),
            ChatMessage::user("   "),
            ChatMessage::user("real question"),
            // Whitespace text is dropped; non-object args coerce to {}.
            ChatMessage::assistant("   ".to_string(), vec![tool_call("toolu_1", "[1,2]")]),
            ChatMessage::tool_result("toolu_1".to_string(), "read_file".to_string(), "body".to_string()),
            // Empty assistant turn emits nothing.
            ChatMessage::assistant(String::new(), vec![]),
            ChatMessage::user("thanks"),
        ];

        let payload = build_anthropic_payload(&config, &messages, &[]);
        let msgs = payload["messages"].as_array().unwrap();

        assert_eq!(msgs.len(), 4, "payload: {payload}");
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"][0]["text"], "real question");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["content"].as_array().unwrap().len(), 1);
        assert_eq!(msgs[1]["content"][0]["type"], "tool_use");
        assert_eq!(msgs[1]["content"][0]["input"], json!({}));
        assert_eq!(msgs[2]["role"], "user");
        assert_eq!(msgs[2]["content"][0]["type"], "tool_result");
        assert_eq!(msgs[2]["content"][0]["tool_use_id"], "toolu_1");
        assert_eq!(msgs[3]["content"][0]["text"], "thanks");
        assert!(!payload.to_string().contains("\"text\":\"\""), "no empty text blocks allowed");
        assert!(payload.get("temperature").is_none());
    }

    #[test]
    fn anthropic_url_tolerates_v1_suffix_variants() {
        assert_eq!(
            anthropic_url("https://api.anthropic.com", "/messages"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            anthropic_url("https://api.anthropic.com/v1", "/messages"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            anthropic_url("https://api.tokenrouter.com/", "/models"),
            "https://api.tokenrouter.com/v1/models"
        );
        assert_eq!(
            anthropic_url("https://api.anthropic.com/v1/messages", "/messages"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            anthropic_url("https://api.anthropic.com/v1/messages", "/models"),
            "https://api.anthropic.com/v1/models"
        );
        assert_eq!(
            anthropic_url("https://api.anthropic.com/v1/models", "/messages"),
            "https://api.anthropic.com/v1/messages"
        );
    }

    #[test]
    fn anthropic_payload_splits_system_and_groups_tool_results() {
        let config = test_config(ProviderKind::Anthropic, "https://example.invalid".to_string());
        let messages = vec![
            ChatMessage::system("You are Forge."),
            ChatMessage::user("read a.rs and b.rs"),
            ChatMessage::assistant(
                "checking".to_string(),
                vec![
                    ToolCall {
                        id: "toolu_1".to_string(),
                        kind: "function".to_string(),
                        function: ToolFunctionCall {
                            name: "read_file".to_string(),
                            arguments: "{\"path\":\"a.rs\"}".to_string(),
                        },
                    },
                    ToolCall {
                        id: "toolu_2".to_string(),
                        kind: "function".to_string(),
                        function: ToolFunctionCall {
                            name: "read_file".to_string(),
                            arguments: "{\"path\":\"b.rs\"}".to_string(),
                        },
                    },
                ],
            ),
            ChatMessage::tool_result("toolu_1".to_string(), "read_file".to_string(), "body a".to_string()),
            ChatMessage::tool_result("toolu_2".to_string(), "read_file".to_string(), "body b".to_string()),
        ];

        let payload = build_anthropic_payload(&config, &messages, &sample_tools());

        assert_eq!(payload["system"], "You are Forge.");
        assert!(payload.get("temperature").is_none(), "temperature must be omitted for Anthropic");
        assert_eq!(payload["model"], "test-model");
        assert_eq!(payload["messages"][0]["role"], "user");
        let assistant = &payload["messages"][1]["content"];
        assert_eq!(assistant[0]["type"], "text");
        assert_eq!(assistant[1]["type"], "tool_use");
        assert_eq!(assistant[1]["id"], "toolu_1");
        assert_eq!(assistant[1]["input"]["path"], "a.rs");
        let results = &payload["messages"][2]["content"];
        assert_eq!(payload["messages"][2]["role"], "user");
        assert_eq!(results.as_array().unwrap().len(), 2);
        assert_eq!(results[0]["type"], "tool_result");
        assert_eq!(results[0]["tool_use_id"], "toolu_1");
        assert_eq!(results[1]["tool_use_id"], "toolu_2");
        assert_eq!(payload["tools"][0]["name"], "read_file");
        assert_eq!(payload["tools"][0]["input_schema"]["type"], "object");
    }

    /// Serve one canned SSE response on localhost and return the base URL
    /// plus the captured raw request for assertions.
    async fn serve_once(response_body: String) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = socket.read(&mut chunk).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf).into_owned();
                if let Some(pos) = text.find("\r\n\r\n") {
                    let mut len = 0usize;
                    for line in text[..pos].lines() {
                        let lower = line.to_ascii_lowercase();
                        if let Some(v) = lower.strip_prefix("content-length:") {
                            len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    if text.len().saturating_sub(pos + 4) >= len {
                        break;
                    }
                }
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            let _ = socket.write_all(response.as_bytes()).await;
            String::from_utf8_lossy(&buf).into_owned()
        });
        (format!("http://127.0.0.1:{port}"), handle)
    }

    #[tokio::test]
    async fn anthropic_streaming_assembles_text_tool_call_and_usage() {
        let body = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":42,\"cache_read_input_tokens\":7,\"cache_creation_input_tokens\":3,\"output_tokens\":1}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello \"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"world\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read_file\",\"input\":{}}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\": \\\"a.rs\\\"}\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":9}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        let (base_url, server) = serve_once(body.to_string()).await;
        let config = test_config(ProviderKind::Anthropic, base_url);
        let messages = vec![
            ChatMessage::system("You are Forge."),
            ChatMessage::user("say hi and read a.rs"),
        ];
        let (tx, _rx) = mpsc::unbounded_channel();
        let output = stream_chat_completion(&Client::new(), &config, &messages, &sample_tools(), tx)
            .await
            .unwrap();
        let captured = server.await.unwrap();
        let lower = captured.to_ascii_lowercase();

        assert!(captured.starts_with("POST /v1/messages"), "request line: {}", captured.lines().next().unwrap_or_default());
        assert!(lower.contains("x-api-key: test-key"), "missing x-api-key header");
        assert!(!lower.contains("authorization:"), "x-api-key mode must not send Bearer");
        assert!(captured.contains("\"system\":\"You are Forge.\""), "system split not sent");
        assert_eq!(output.content, "Hello world");
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].id, "toolu_1");
        assert_eq!(output.tool_calls[0].function.name, "read_file");
        assert!(output.tool_calls[0].function.arguments.contains("a.rs"));
        assert_eq!(output.usage.prompt_tokens, 52);
        assert_eq!(output.usage.completion_tokens, 9);
        assert_eq!(output.usage.cached_tokens, 7);
        assert!(!output.usage.is_estimated);
    }

    #[tokio::test]
    async fn anthropic_bearer_token_sent_without_x_api_key() {
        let body = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":1}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        let (base_url, server) = serve_once(body.to_string()).await;
        let mut config = test_config(ProviderKind::Anthropic, base_url);
        config.api_key_kind = ApiKeyKind::Bearer;
        let messages = vec![ChatMessage::user("hi")];
        let (tx, _rx) = mpsc::unbounded_channel();
        let output = stream_chat_completion(&Client::new(), &config, &messages, &[], tx)
            .await
            .unwrap();
        let captured = server.await.unwrap();
        let lower = captured.to_ascii_lowercase();

        assert!(lower.contains("authorization: bearer test-key"), "missing bearer header");
        assert!(!lower.contains("x-api-key:"), "bearer mode must not send x-api-key");
        assert_eq!(output.content, "ok");
    }

    #[tokio::test]
    async fn anthropic_error_event_fails_turn_without_executing_tools() {
        let body = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":1}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read_file\",\"input\":{}}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\": \\\"a.rs\\\"}\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
        );
        let (base_url, server) = serve_once(body.to_string()).await;
        let config = test_config(ProviderKind::Anthropic, base_url);
        let messages = vec![ChatMessage::user("read a.rs")];
        let (tx, _rx) = mpsc::unbounded_channel();
        let result = stream_chat_completion(&Client::new(), &config, &messages, &sample_tools(), tx).await;
        let _ = server.await;
        let err = result.expect_err("errored turn must fail instead of returning tool calls");
        assert!(format!("{err:#}").contains("overloaded_error"), "unexpected error: {err:#}");
    }

    #[tokio::test]
    async fn anthropic_delta_usage_used_when_start_has_no_input() {
        let body = concat!(
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"hi\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" there\"}}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":5,\"cache_read_input_tokens\":2,\"output_tokens\":3}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        let (base_url, server) = serve_once(body.to_string()).await;
        let config = test_config(ProviderKind::Anthropic, base_url);
        let messages = vec![ChatMessage::user("hi")];
        let (tx, _rx) = mpsc::unbounded_channel();
        let output = stream_chat_completion(&Client::new(), &config, &messages, &[], tx)
            .await
            .unwrap();
        let _ = server.await;
        // Initial text from content_block_start plus the delta.
        assert_eq!(output.content, "hi there");
        assert_eq!(output.usage.prompt_tokens, 7);
        assert_eq!(output.usage.cached_tokens, 2);
        assert_eq!(output.usage.completion_tokens, 3);
        assert!(!output.usage.is_estimated);
    }

    #[tokio::test]
    async fn kllm_openai_streaming_assembles_text_tool_call_and_usage() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hi \",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"there\",\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"file\",\"arguments\":\"{\\\"path\\\": \\\"b.rs\\\"}\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":2}}}\n\n",
            "data: [DONE]\n\n",
        );
        let (base_url, server) = serve_once(body.to_string()).await;
        let config = test_config(ProviderKind::Kllm, base_url);
        let messages = vec![ChatMessage::user("hi and read b.rs")];
        let (tx, _rx) = mpsc::unbounded_channel();
        let output = stream_chat_completion(&Client::new(), &config, &messages, &sample_tools(), tx)
            .await
            .unwrap();
        let captured = server.await.unwrap();
        let lower = captured.to_ascii_lowercase();

        assert!(captured.starts_with("POST /v1/chat/completions"), "request line: {}", captured.lines().next().unwrap_or_default());
        assert!(lower.contains("authorization: bearer test-key"), "missing bearer header");
        assert_eq!(output.content, "Hi there");
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].id, "call_1");
        assert_eq!(output.tool_calls[0].function.name, "read_file");
        assert!(output.tool_calls[0].function.arguments.contains("b.rs"));
        assert_eq!(output.usage.prompt_tokens, 11);
        assert_eq!(output.usage.completion_tokens, 5);
        assert_eq!(output.usage.cached_tokens, 2);
    }
}
