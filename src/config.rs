use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    Ollama,
    OpenaiCompat,
    OpencodeFree,
    OpencodeGo,
}

impl ProviderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ProviderKind::Ollama => "ollama",
            ProviderKind::OpenaiCompat => "openai-compat",
            ProviderKind::OpencodeFree => "opencode-free",
            ProviderKind::OpencodeGo => "opencode-go",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            ProviderKind::Ollama => "Ollama (Local)",
            ProviderKind::OpenaiCompat => "OpenAI-Compatible",
            ProviderKind::OpencodeFree => "OpenCode Free (Zen)",
            ProviderKind::OpencodeGo => "OpenCode Go Plan",
        }
    }
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProviderKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ollama" | "local" => Ok(ProviderKind::Ollama),
            "openai" | "openai-compat" | "llamacpp" | "llama.cpp" | "lmstudio" | "vllm" => {
                Ok(ProviderKind::OpenaiCompat)
            }
            "opencode-free" | "zen" | "free" => Ok(ProviderKind::OpencodeFree),
            "opencode-go" | "go" | "opencode" => Ok(ProviderKind::OpencodeGo),
            other => Err(format!(
                "Unknown provider '{other}'. Expected one of: ollama, openai-compat, opencode-free, opencode-go"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PermissionPolicy {
    /// Prompt before any write or bash execution; auto-approve read-only tools.
    ReadAuto,
    /// Prompt before every tool invocation including reads.
    StrictAsk,
    /// Auto-approve all workspace-jailed tools (for isolated CI/sandboxes).
    FullSandbox,
}

impl PermissionPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            PermissionPolicy::ReadAuto => "read-auto",
            PermissionPolicy::StrictAsk => "strict-ask",
            PermissionPolicy::FullSandbox => "full-sandbox",
        }
    }
}

impl fmt::Display for PermissionPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PermissionPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "read-auto" | "auto" => Ok(PermissionPolicy::ReadAuto),
            "strict-ask" | "ask" | "strict" => Ok(PermissionPolicy::StrictAsk),
            "full-sandbox" | "sandbox" | "yolo" => Ok(PermissionPolicy::FullSandbox),
            other => Err(format!(
                "Unknown policy '{other}'. Expected one of: read-auto, strict-ask, full-sandbox"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HarnessConfig {
    pub provider: ProviderKind,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub session_id: String,
    pub workspace_root: PathBuf,
    pub temperature: f32,
    pub max_tokens: u32,
    pub max_turns: usize,
    pub context_char_budget: usize,
    pub command_timeout_secs: u64,
    pub permission_policy: PermissionPolicy,
}

impl HarnessConfig {
    pub fn default_base_url(provider: ProviderKind) -> &'static str {
        match provider {
            ProviderKind::Ollama => "http://127.0.0.1:11434",
            ProviderKind::OpenaiCompat => "http://127.0.0.1:8080/v1",
            ProviderKind::OpencodeFree => "https://opencode.ai/zen/v1",
            ProviderKind::OpencodeGo => "https://opencode.ai/zen/go/v1",
        }
    }

    pub fn default_model(provider: ProviderKind) -> &'static str {
        match provider {
            ProviderKind::Ollama => "qwen2.5-coder:7b",
            ProviderKind::OpenaiCompat => "local",
            ProviderKind::OpencodeFree => "nemotron-3.5-lightning-free",
            ProviderKind::OpencodeGo => "glm-5.3-flash",
        }
    }

    pub fn recommended_models(provider: ProviderKind) -> &'static [&'static str] {
        match provider {
            ProviderKind::OpencodeGo => &[
                "glm-5.3-flash",
                "deepseek-v4.1-flash",
                "kimi-k2.7-code",
                "minimax-m3.1-flash",
                "mimo-v2.6-flash",
                "qwen3.8-flash",
            ],
            ProviderKind::OpencodeFree => &[
                "nemotron-3.5-lightning-free",
                "minimax-m3.1-flash-free",
                "mimo-v2.6-flash-free",
                "big-pickle",
                "beam-free",
                "flint-40b-free",
            ],
            ProviderKind::Ollama => &[
                "qwen2.5-coder:3b-instruct-q4_K_M",
                "qwen2.5-coder:7b-instruct-q4_K_M",
                "qwen2.5-coder:14b",
                "llama3.2:3b",
            ],
            ProviderKind::OpenaiCompat => &["local-gguf", "qwen2.5-coder-7b-instruct"],
        }
    }

    pub fn env_api_key_for(provider: ProviderKind) -> Option<String> {
        match provider {
            ProviderKind::OpencodeFree | ProviderKind::OpencodeGo => {
                std::env::var("OPENCODE_API_KEY")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            }
            _ => std::env::var("LOCAL_LLM_API_KEY")
                .ok()
                .filter(|s| !s.trim().is_empty()),
        }
    }
}
