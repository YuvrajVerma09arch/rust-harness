use crate::config::{HarnessConfig, ProviderKind};
use crate::protocol::{
    ChatMessage, OllamaStreamChunk, OpenAiStreamChunk, ToolCall, ToolDefinition, ToolFunctionCall,
};
use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use reqwest::Client;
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

pub async fn fetch_endpoint_models(client: &Client, config: &HarnessConfig) -> Result<Vec<String>> {
    let base = config.base_url.trim_end_matches('/');
    let url = match config.provider {
        ProviderKind::Ollama => format!("{base}/api/tags"),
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

    let mut req = client.get(&url).timeout(Duration::from_secs(6));
    if let Some(key) = &config.api_key {
        if !key.is_empty() {
            req = req.bearer_auth(key);
        }
    }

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

    let mut req = client.post(&url).json(&body);
    if matches!(config.provider, ProviderKind::OpencodeFree | ProviderKind::OpencodeGo) {
        req = req.header("x-opencode-session", &config.session_id);
    }
    if let Some(key) = &config.api_key {
        if !key.is_empty() {
            req = req.bearer_auth(key);
        }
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
