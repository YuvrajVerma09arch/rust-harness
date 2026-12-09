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

/// Which HTTP header carries the resolved credential. Anthropic follows
/// Claude Code: an auth token is sent only as `Authorization: Bearer`,
/// an API key only as `x-api-key`. All other providers use Bearer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ApiKeyKind {
    #[default]
    Bearer,
    XApiKey,
}

#[derive(Debug, Clone)]
pub struct HarnessConfig {
    pub provider: ProviderKind,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub api_key_kind: ApiKeyKind,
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

    fn env_value(getter: &dyn Fn(&str) -> Option<String>, name: &str) -> Option<String> {
        getter(name)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    /// Resolve the provider credential and which header carries it.
    /// Lookup-based so precedence can be unit-tested without mutating
    /// the process environment (which is shared across parallel tests).
    pub fn env_credential_for_with(
        provider: ProviderKind,
        getter: &dyn Fn(&str) -> Option<String>,
    ) -> Option<(String, ApiKeyKind)> {
        let get = |name: &str| Self::env_value(getter, name);
        match provider {
            ProviderKind::OpencodeFree | ProviderKind::OpencodeGo => {
                get("OPENCODE_API_KEY").map(|k| (k, ApiKeyKind::Bearer))
            }
            ProviderKind::Kllm => get("KLLM_API_KEY")
                .or_else(|| get("LOCAL_LLM_API_KEY"))
                .map(|k| (k, ApiKeyKind::Bearer)),
            // Claude Code precedence: ANTHROPIC_AUTH_TOKEN (Bearer,
            // gateway/proxy credentials) wins over ANTHROPIC_API_KEY
            // (x-api-key, direct Anthropic API keys). Only the winning
            // credential is sent, in only its own header.
            ProviderKind::Anthropic => get("ANTHROPIC_AUTH_TOKEN")
                .map(|k| (k, ApiKeyKind::Bearer))
                .or_else(|| get("ANTHROPIC_API_KEY").map(|k| (k, ApiKeyKind::XApiKey))),
            _ => get("LOCAL_LLM_API_KEY").map(|k| (k, ApiKeyKind::Bearer)),
        }
    }

    pub fn env_credential_for(provider: ProviderKind) -> Option<(String, ApiKeyKind)> {
        Self::env_credential_for_with(provider, &|n| std::env::var(n).ok())
    }

    pub fn env_api_key_for(provider: ProviderKind) -> Option<String> {
        Self::env_credential_for(provider).map(|(key, _)| key)
    }

    /// Provider-specific base URL from the environment, if configured.
    /// For kllm this is the ngrok URL printed by `kllm up` / `kllm status`.
    pub fn env_base_url_for(provider: ProviderKind) -> Option<String> {
        Self::env_base_url_for_with(provider, &|n| std::env::var(n).ok())
    }

    pub fn env_base_url_for_with(
        provider: ProviderKind,
        getter: &dyn Fn(&str) -> Option<String>,
    ) -> Option<String> {
        match provider {
            ProviderKind::Kllm => Self::env_value(getter, "KLLM_BASE_URL"),
            ProviderKind::Anthropic => Self::env_value(getter, "ANTHROPIC_BASE_URL"),
            _ => None,
        }
    }

    /// Provider-specific model id from the environment, if configured.
    pub fn env_model_for(provider: ProviderKind) -> Option<String> {
        Self::env_model_for_with(provider, &|n| std::env::var(n).ok())
    }

    pub fn env_model_for_with(
        provider: ProviderKind,
        getter: &dyn Fn(&str) -> Option<String>,
    ) -> Option<String> {
        match provider {
            ProviderKind::Kllm => Self::env_value(getter, "KLLM_MODEL"),
            ProviderKind::Anthropic => Self::env_value(getter, "ANTHROPIC_MODEL"),
            _ => None,
        }
    }

    /// Explicit CLI value wins, then the provider env var, then the default.
    pub fn resolve_base_url(provider: ProviderKind, explicit: Option<String>) -> String {
        Self::resolve_base_url_with(provider, explicit, &|n| std::env::var(n).ok())
    }

    pub fn resolve_base_url_with(
        provider: ProviderKind,
        explicit: Option<String>,
        getter: &dyn Fn(&str) -> Option<String>,
    ) -> String {
        explicit
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| Self::env_base_url_for_with(provider, getter))
            .unwrap_or_else(|| Self::default_base_url(provider).to_string())
    }

    /// Explicit CLI value wins, then the provider env var, then the default.
    pub fn resolve_model(provider: ProviderKind, explicit: Option<String>) -> String {
        Self::resolve_model_with(provider, explicit, &|n| std::env::var(n).ok())
    }

    pub fn resolve_model_with(
        provider: ProviderKind,
        explicit: Option<String>,
        getter: &dyn Fn(&str) -> Option<String>,
    ) -> String {
        explicit
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| Self::env_model_for_with(provider, getter))
            .unwrap_or_else(|| Self::default_model(provider).to_string())
    }

    /// Env var name(s) that supply the API key for status display.
    pub fn api_key_env_label(provider: ProviderKind) -> &'static str {
        match provider {
            ProviderKind::OpencodeFree | ProviderKind::OpencodeGo => "OPENCODE_API_KEY",
            ProviderKind::Kllm => "KLLM_API_KEY",
            ProviderKind::Anthropic => "ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN",
            ProviderKind::OpenaiCompat => "LOCAL_LLM_API_KEY",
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

    fn fake_env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |name| map.get(name).cloned()
    }

    #[test]
    fn anthropic_auth_token_wins_over_api_key_as_bearer() {
        // Claude Code precedence: AUTH_TOKEN (Bearer) before API_KEY.
        let env = fake_env(&[
            ("ANTHROPIC_AUTH_TOKEN", "gateway-token"),
            ("ANTHROPIC_API_KEY", "direct-key"),
        ]);
        assert_eq!(
            HarnessConfig::env_credential_for_with(ProviderKind::Anthropic, &env),
            Some(("gateway-token".to_string(), ApiKeyKind::Bearer))
        );
    }

    #[test]
    fn anthropic_api_key_used_as_x_api_key_without_token() {
        let env = fake_env(&[("ANTHROPIC_API_KEY", "direct-key")]);
        assert_eq!(
            HarnessConfig::env_credential_for_with(ProviderKind::Anthropic, &env),
            Some(("direct-key".to_string(), ApiKeyKind::XApiKey))
        );
    }

    #[test]
    fn kllm_key_preferred_over_local_fallback() {
        let env = fake_env(&[
            ("KLLM_API_KEY", "kllm-key"),
            ("LOCAL_LLM_API_KEY", "local-key"),
        ]);
        assert_eq!(
            HarnessConfig::env_credential_for_with(ProviderKind::Kllm, &env),
            Some(("kllm-key".to_string(), ApiKeyKind::Bearer))
        );
        let fallback_only = fake_env(&[("LOCAL_LLM_API_KEY", "local-key")]);
        assert_eq!(
            HarnessConfig::env_credential_for_with(ProviderKind::Kllm, &fallback_only),
            Some(("local-key".to_string(), ApiKeyKind::Bearer))
        );
    }

    #[test]
    fn openai_compat_ignores_openai_api_key_env() {
        // Only LOCAL_LLM_API_KEY feeds openai-compat; an unrelated
        // OPENAI_API_KEY exported for other tools must not be sent.
        let env = fake_env(&[("OPENAI_API_KEY", "sk-unrelated")]);
        assert_eq!(
            HarnessConfig::env_credential_for_with(ProviderKind::OpenaiCompat, &env),
            None
        );
    }

    #[test]
    fn env_values_are_trimmed_and_blanks_skipped() {
        let env = fake_env(&[
            ("ANTHROPIC_BASE_URL", "  https://example.com  "),
            ("ANTHROPIC_MODEL", "   "),
            ("KLLM_API_KEY", "  kllm-key  "),
        ]);
        assert_eq!(
            HarnessConfig::env_base_url_for_with(ProviderKind::Anthropic, &env),
            Some("https://example.com".to_string())
        );
        // Blank model falls through to the default instead of "".
        assert_eq!(
            HarnessConfig::resolve_model_with(ProviderKind::Anthropic, None, &env),
            HarnessConfig::default_model(ProviderKind::Anthropic)
        );
        assert_eq!(
            HarnessConfig::env_credential_for_with(ProviderKind::Kllm, &env),
            Some(("kllm-key".to_string(), ApiKeyKind::Bearer))
        );
    }

    #[test]
    fn env_base_url_and_model_resolve_per_provider() {
        let env = fake_env(&[
            ("ANTHROPIC_BASE_URL", "https://api.tokenrouter.com"),
            ("ANTHROPIC_MODEL", "deepseek/deepseek-v4.1-flash-1017-free"),
            ("KLLM_BASE_URL", "https://example.ngrok-free.app/v1"),
            ("KLLM_MODEL", "qwen3.8-27b-heretic-q4_k_m"),
        ]);
        assert_eq!(
            HarnessConfig::resolve_base_url_with(ProviderKind::Anthropic, None, &env),
            "https://api.tokenrouter.com"
        );
        assert_eq!(
            HarnessConfig::resolve_model_with(ProviderKind::Anthropic, None, &env),
            "deepseek/deepseek-v4.1-flash-1017-free"
        );
        assert_eq!(
            HarnessConfig::resolve_base_url_with(ProviderKind::Kllm, None, &env),
            "https://example.ngrok-free.app/v1"
        );
        assert_eq!(
            HarnessConfig::resolve_model_with(ProviderKind::Kllm, None, &env),
            "qwen3.8-27b-heretic-q4_k_m"
        );
        // Explicit values beat the environment.
        assert_eq!(
            HarnessConfig::resolve_model_with(
                ProviderKind::Anthropic,
                Some("explicit-model".to_string()),
                &env
            ),
            "explicit-model"
        );
    }
}
