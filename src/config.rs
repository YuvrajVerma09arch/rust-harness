use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    Ollama,
    OpenaiCompat,
    Kllm,
    Anthropic,
    OpencodeFree,
    OpencodeGo,
}

impl ProviderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ProviderKind::Ollama => "ollama",
            ProviderKind::OpenaiCompat => "openai-compat",
            ProviderKind::Kllm => "kllm",
            ProviderKind::Anthropic => "anthropic",
            ProviderKind::OpencodeFree => "opencode-free",
            ProviderKind::OpencodeGo => "opencode-go",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            ProviderKind::Ollama => "Ollama (Local)",
            ProviderKind::OpenaiCompat => "OpenAI-Compatible",
            ProviderKind::Kllm => "kllm (Kaggle llama.cpp)",
            ProviderKind::Anthropic => "Anthropic Messages (Claude Code)",
            ProviderKind::OpencodeFree => "OpenCode Free (Zen)",
            ProviderKind::OpencodeGo => "OpenCode Go Plan",
        }
    }

    /// True for providers spoken to over the OpenAI chat-completions wire
    /// format (`POST /v1/chat/completions` plus `GET /v1/models`). kllm
    /// serves exactly that format via llama-server on Kaggle.
    pub fn uses_openai_wire(self) -> bool {
        matches!(
            self,
            ProviderKind::OpenaiCompat
                | ProviderKind::Kllm
                | ProviderKind::OpencodeFree
                | ProviderKind::OpencodeGo
        )
    }

    /// True for providers spoken to over the Anthropic Messages API
    /// (`POST /v1/messages`). This is the wire Claude Code itself uses,
    /// including through proxies configured with ANTHROPIC_BASE_URL.
    pub fn uses_anthropic_wire(self) -> bool {
        matches!(self, ProviderKind::Anthropic)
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
            "kllm" | "kaggle-llm" | "kaggle" => Ok(ProviderKind::Kllm),
            "anthropic" | "claude" | "claude-code" | "tokenrouter" => {
                Ok(ProviderKind::Anthropic)
            }
            "opencode-free" | "zen" | "free" => Ok(ProviderKind::OpencodeFree),
            "opencode-go" | "go" | "opencode" => Ok(ProviderKind::OpencodeGo),
            other => Err(format!(
                "Unknown provider '{other}'. Expected one of: anthropic, ollama, openai-compat, kllm, opencode-free, opencode-go"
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
            // kllm publishes a fresh ngrok URL on every deploy, so the
            // default is plain llama-server on localhost; real deploys
            // pass the URL via --base-url or KLLM_BASE_URL.
            ProviderKind::Kllm => "http://127.0.0.1:8080/v1",
            ProviderKind::Anthropic => "https://api.anthropic.com",
            ProviderKind::OpencodeFree => "https://opencode.ai/zen/v1",
            ProviderKind::OpencodeGo => "https://opencode.ai/zen/go/v1",
        }
    }

    pub fn default_model(provider: ProviderKind) -> &'static str {
        match provider {
            ProviderKind::Ollama => "qwen2.5-coder:7b",
            ProviderKind::OpenaiCompat => "local",
            ProviderKind::Kllm => "local",
            ProviderKind::Anthropic => "claude-sonnet-4-5",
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
            // kllm advertises the exact served model id (see `kllm status`
            // or /models); "local" is only a starting placeholder.
            ProviderKind::Kllm => &["local"],
            ProviderKind::Anthropic => &[
                "claude-sonnet-4-5",
                "claude-opus-4-5",
                "claude-haiku-4-5-20251001",
            ],
        }
    }

    fn env_nonempty(name: &str) -> Option<String> {
        std::env::var(name).ok().filter(|s| !s.trim().is_empty())
    }

    pub fn env_api_key_for(provider: ProviderKind) -> Option<String> {
        match provider {
            ProviderKind::OpencodeFree | ProviderKind::OpencodeGo => {
                Self::env_nonempty("OPENCODE_API_KEY")
            }
            ProviderKind::Kllm => {
                Self::env_nonempty("KLLM_API_KEY").or_else(|| Self::env_nonempty("LOCAL_LLM_API_KEY"))
            }
            // Same variables Claude Code reads: ANTHROPIC_API_KEY for the
            // real Anthropic API, ANTHROPIC_AUTH_TOKEN for Bearer proxies
            // such as TokenRouter configured via ANTHROPIC_BASE_URL.
            ProviderKind::Anthropic => Self::env_nonempty("ANTHROPIC_API_KEY")
                .or_else(|| Self::env_nonempty("ANTHROPIC_AUTH_TOKEN")),
            ProviderKind::OpenaiCompat => {
                Self::env_nonempty("LOCAL_LLM_API_KEY").or_else(|| Self::env_nonempty("OPENAI_API_KEY"))
            }
            _ => Self::env_nonempty("LOCAL_LLM_API_KEY"),
        }
    }

    /// Provider-specific base URL from the environment, if configured.
    /// For kllm this is the ngrok URL printed by `kllm up` / `kllm status`.
    pub fn env_base_url_for(provider: ProviderKind) -> Option<String> {
        match provider {
            ProviderKind::Kllm => Self::env_nonempty("KLLM_BASE_URL"),
            ProviderKind::Anthropic => Self::env_nonempty("ANTHROPIC_BASE_URL"),
            _ => None,
        }
    }

    /// Provider-specific model id from the environment, if configured.
    pub fn env_model_for(provider: ProviderKind) -> Option<String> {
        match provider {
            ProviderKind::Kllm => Self::env_nonempty("KLLM_MODEL"),
            ProviderKind::Anthropic => Self::env_nonempty("ANTHROPIC_MODEL"),
            _ => None,
        }
    }

    /// Explicit CLI value wins, then the provider env var, then the default.
    pub fn resolve_base_url(provider: ProviderKind, explicit: Option<String>) -> String {
        explicit
            .filter(|s| !s.trim().is_empty())
            .or_else(|| Self::env_base_url_for(provider))
            .unwrap_or_else(|| Self::default_base_url(provider).to_string())
    }

    /// Explicit CLI value wins, then the provider env var, then the default.
    pub fn resolve_model(provider: ProviderKind, explicit: Option<String>) -> String {
        explicit
            .filter(|s| !s.trim().is_empty())
            .or_else(|| Self::env_model_for(provider))
            .unwrap_or_else(|| Self::default_model(provider).to_string())
    }

    /// Env var name(s) that supply the API key for status display.
    pub fn api_key_env_label(provider: ProviderKind) -> &'static str {
        match provider {
            ProviderKind::OpencodeFree | ProviderKind::OpencodeGo => "OPENCODE_API_KEY",
            ProviderKind::Kllm => "KLLM_API_KEY",
            ProviderKind::Anthropic => "ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN",
            ProviderKind::OpenaiCompat => "LOCAL_LLM_API_KEY / OPENAI_API_KEY",
            _ => "LOCAL_LLM_API_KEY (optional)",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn kllm_aliases_parse_to_kllm() {
        assert_eq!(ProviderKind::from_str("kllm").unwrap(), ProviderKind::Kllm);
        assert_eq!(ProviderKind::from_str("kaggle-llm").unwrap(), ProviderKind::Kllm);
        assert_eq!(ProviderKind::from_str("KLLM").unwrap(), ProviderKind::Kllm);
    }

    #[test]
    fn kllm_uses_openai_wire_with_local_defaults() {
        assert!(ProviderKind::Kllm.uses_openai_wire());
        assert_eq!(ProviderKind::Kllm.as_str(), "kllm");
        assert_eq!(
            HarnessConfig::default_base_url(ProviderKind::Kllm),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(HarnessConfig::default_model(ProviderKind::Kllm), "local");
    }

    #[test]
    fn resolve_prefers_explicit_values_over_defaults() {
        assert_eq!(
            HarnessConfig::resolve_base_url(
                ProviderKind::Kllm,
                Some("https://example.ngrok-free.app/v1".to_string())
            ),
            "https://example.ngrok-free.app/v1"
        );
        assert_eq!(
            HarnessConfig::resolve_model(ProviderKind::Ollama, None),
            HarnessConfig::default_model(ProviderKind::Ollama)
        );
        assert_eq!(
            HarnessConfig::resolve_base_url(ProviderKind::Ollama, None),
            HarnessConfig::default_base_url(ProviderKind::Ollama)
        );
    }

    #[test]
    fn anthropic_aliases_parse_to_anthropic() {
        for alias in ["anthropic", "claude", "claude-code", "tokenrouter"] {
            assert_eq!(
                ProviderKind::from_str(alias).unwrap(),
                ProviderKind::Anthropic,
                "alias {alias}"
            );
        }
    }

    #[test]
    fn anthropic_uses_messages_wire_with_api_defaults() {
        assert!(ProviderKind::Anthropic.uses_anthropic_wire());
        assert!(!ProviderKind::Anthropic.uses_openai_wire());
        assert_eq!(ProviderKind::Anthropic.as_str(), "anthropic");
        assert_eq!(
            HarnessConfig::default_base_url(ProviderKind::Anthropic),
            "https://api.anthropic.com"
        );
        assert_eq!(
            HarnessConfig::default_model(ProviderKind::Anthropic),
            "claude-sonnet-4-5"
        );
        assert_eq!(
            HarnessConfig::api_key_env_label(ProviderKind::Anthropic),
            "ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN"
        );
        // Explicit values must win even when ANTHROPIC_* env vars are set
        // (as they are on machines where Claude Code is configured).
        assert_eq!(
            HarnessConfig::resolve_base_url(
                ProviderKind::Anthropic,
                Some("https://example.invalid".to_string())
            ),
            "https://example.invalid"
        );
    }

    #[test]
    fn kllm_status_label_names_its_env_key() {
        assert_eq!(HarnessConfig::api_key_env_label(ProviderKind::Kllm), "KLLM_API_KEY");
    }
}
