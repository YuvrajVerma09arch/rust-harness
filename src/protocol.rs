use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolFunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(content: String, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: if content.is_empty() { None } else { Some(content) },
            tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool_result(tool_call_id: String, name: String, output: String) -> Self {
        Self {
            role: Role::Tool,
            content: Some(output),
            tool_calls: None,
            tool_call_id: Some(tool_call_id),
            name: Some(name),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: ToolFunctionDefinition,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolFunctionDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct OpenAiPromptTokensDetails {
    pub cached_tokens: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct OpenAiUsage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub prompt_tokens_details: Option<OpenAiPromptTokensDetails>,
}

/// Incremental OpenAI-compatible SSE delta structures.
#[derive(Debug, Deserialize)]
pub struct OpenAiStreamChunk {
    #[serde(default)]
    pub choices: Vec<OpenAiStreamChoice>,
    pub usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
pub struct OpenAiStreamChoice {
    pub delta: OpenAiDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct OpenAiDelta {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Option<Vec<OpenAiToolCallDelta>>,
}

#[derive(Debug, Deserialize)]
pub struct OpenAiToolCallDelta {
    pub index: Option<usize>,
    pub id: Option<String>,
    pub function: Option<OpenAiFunctionDelta>,
}

#[derive(Debug, Deserialize)]
pub struct OpenAiFunctionDelta {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// Native Ollama `/api/chat` NDJSON streaming chunk.
#[derive(Debug, Deserialize)]
pub struct OllamaStreamChunk {
    pub message: Option<OllamaStreamMessage>,
    pub done: Option<bool>,
    pub prompt_eval_count: Option<u64>,
    pub eval_count: Option<u64>,
    pub eval_duration: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub struct OllamaStreamMessage {
    pub content: Option<String>,
    pub tool_calls: Option<Vec<OllamaToolCall>>,
}

#[derive(Debug, Deserialize)]
pub struct OllamaToolCall {
    pub function: OllamaFunctionCall,
}

#[derive(Debug, Deserialize)]
pub struct OllamaFunctionCall {
    pub name: String,
    pub arguments: Value,
}

/// Anthropic Messages streaming usage counters. `cache_read_input_tokens`
/// is reported separately from `input_tokens`, mirroring the API.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AnthropicUsage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    #[serde(default)]
    pub cache_read_input_tokens: Option<u64>,
    #[serde(default)]
    pub cache_creation_input_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessageStart {
    pub usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicContentBlock {
    #[serde(rename = "type", default)]
    pub kind: String,
    pub id: Option<String>,
    pub name: Option<String>,
    /// Present on text blocks that arrive whole in `content_block_start`.
    pub text: Option<String>,
    /// Present on thinking blocks that arrive whole.
    pub thinking: Option<String>,
    /// Tool input object; `{}` placeholder on spec-shaped servers, but
    /// some compatible servers populate it in the start event.
    pub input: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicError {
    #[serde(rename = "type", default)]
    pub kind: String,
    pub message: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicDelta {
    #[serde(rename = "type", default)]
    pub kind: String,
    pub text: Option<String>,
    pub thinking: Option<String>,
    pub partial_json: Option<String>,
}

/// One Anthropic Messages SSE event payload (the JSON after `data:`).
/// Covers `message_start`, `content_block_start`, `content_block_delta`,
/// and `message_delta`; unknown event types simply carry no fields.
#[derive(Debug, Deserialize)]
pub struct AnthropicStreamChunk {
    #[serde(rename = "type", default)]
    pub kind: String,
    pub index: Option<usize>,
    pub message: Option<AnthropicMessageStart>,
    pub content_block: Option<AnthropicContentBlock>,
    pub delta: Option<AnthropicDelta>,
    pub usage: Option<AnthropicUsage>,
    pub error: Option<AnthropicError>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_anthropic_message_start_usage() {
        let chunk: AnthropicStreamChunk = serde_json::from_str(
            r#"{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"usage":{"input_tokens":42,"cache_read_input_tokens":7,"cache_creation_input_tokens":3,"output_tokens":1}}}"#,
        )
        .unwrap();
        assert_eq!(chunk.kind, "message_start");
        let usage = chunk.message.unwrap().usage.unwrap();
        assert_eq!(usage.input_tokens, Some(42));
        assert_eq!(usage.cache_read_input_tokens, Some(7));
        assert_eq!(usage.cache_creation_input_tokens, Some(3));
    }

    #[test]
    fn parses_anthropic_tool_use_block_and_json_delta() {
        let start: AnthropicStreamChunk = serde_json::from_str(
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"read_file","input":{}}}"#,
        )
        .unwrap();
        assert_eq!(start.index, Some(1));
        let block = start.content_block.unwrap();
        assert_eq!(block.kind, "tool_use");
        assert_eq!(block.id.as_deref(), Some("toolu_1"));
        assert_eq!(block.name.as_deref(), Some("read_file"));

        let delta: AnthropicStreamChunk = serde_json::from_str(
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\": \"a.rs\"}"}}"#,
        )
        .unwrap();
        assert_eq!(delta.delta.unwrap().partial_json.as_deref(), Some("{\"path\": \"a.rs\"}"));
    }

    #[test]
    fn parses_anthropic_error_event() {
        let chunk: AnthropicStreamChunk = serde_json::from_str(
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        )
        .unwrap();
        assert_eq!(chunk.kind, "error");
        let err = chunk.error.unwrap();
        assert_eq!(err.kind, "overloaded_error");
        assert_eq!(err.message.as_deref(), Some("Overloaded"));
    }

    #[test]
    fn parses_anthropic_message_delta_usage() {
        let chunk: AnthropicStreamChunk = serde_json::from_str(
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}"#,
        )
        .unwrap();
        assert_eq!(chunk.kind, "message_delta");
        assert_eq!(chunk.usage.unwrap().output_tokens, Some(9));
    }
}
