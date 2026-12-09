# ForgeCode (Rust Local Coding Harness)

An ultra-low-latency coding agent harness written in Rust, modeled after OpenCode and Claude Code's tool-calling loop, designed for your **local LLMs** (Ollama, `llama.cpp`, LM Studio, vLLM), **hosted models** (kllm on Kaggle, OpenCode Free / Go), and the **Anthropic Messages API** (including Claude Code-style gateway configuration).

## Architecture

- **Interactive TUI & Slash Commands (`src/main.rs`, `src/commands.rs`)**: `crossterm` interactive terminal prompt with live `/` command autocomplete (`Tab` to complete, `Up`/`Down` to navigate suggestions or command history) plus standard OpenCode / Claude Code slash commands.
- **Zero-Copy Async Streaming (`src/stream.rs`)**: Streams raw HTTP byte chunks from `reqwest` directly through incremental decoders for OpenAI-compatible SSE, Anthropic Messages SSE, and Ollama NDJSON. Tracks Time-To-First-Token (TTFT), throughput (`tok/s`), and upstream `usage` + `cached_tokens` in real time while assembling fragmented JSON tool-call deltas.
- **Strict Workspace Sandbox (`src/sandbox.rs`)**: Canonicalizes every requested path and asserts `starts_with(&workspace_root)` to block `../` traversal, symlink escapes, and sensitive secret files (`.env`, `.git/config`, private keys).
- **Parallel Read-Only Tool Execution (`src/agent.rs`)**: Read-only tools (`read_file`, `glob`, `grep`, `list_dir`, `git_status`, `git_diff`, `ast_symbols`) run concurrently via `futures_util::future::join_all`, while mutating tools (`write_file`, `edit_file`, `multi_edit`, `bash`) enforce workspace permission checks.
- **OpenCode-Compatible Tool Suite (`src/tools/`)**:
  - `read_file` — Line-numbered slice reads (`offset`, `limit`)
  - `write_file` — Atomic file creation/overwrite inside workspace
  - `edit_file` — Exact string replacement with `similar` unified diff output
  - `multi_edit` — Sequential atomic multi-hunk edits in one file
  - `glob` — `.gitignore`-aware fast file matching via `ignore::WalkBuilder`
  - `grep` — Parallel regex search with line/column coordinates
  - `list_dir` — Structured directory listing with sizes and file types
  - `bash` — Workspace-jailed subprocess execution with output truncation & timeout
  - `git_status` / `git_diff` — Fast repo state & diff inspection
  - `ast_symbols` — Lightweight structural symbol outline (Rust, TS/JS, Python, Go)
  - `todo_write` — Persistent step tracking for multi-file refactors

## TUI Slash Commands

| Command | Aliases | Purpose |
| --- | --- | --- |
| `/help` | `/?`, `/commands` | List all slash commands & TUI keybindings |
| `/model [id]` | `/m` | Switch model immediately or open interactive preset + live model picker |
| `/models` | — | Query live models from active endpoint (`/api/tags` or `/models`) |
| `/provider <name> [url]` | `/p` | Switch between `anthropic`, `ollama`, `openai-compat`, `kllm`, `opencode-free`, `opencode-go` |
| `/policy [mode]` | — | Switch tool policy (`read-auto`, `strict-ask`, `full-sandbox`) |
| `/cost` | `/usage` | Show prompt/completion/cached tokens, cache hit %, TTFT, and `tok/s` |
| `/status` | — | Show workspace, provider, endpoint, model, API key status, and session ID |
| `/context` | — | Inspect message breakdown and context budget usage `%` |
| `/compact` | — | Trim older conversation messages immediately to free context |
| `/clear` | `/new`, `/reset` | Clear conversation history and rotate `x-opencode-session` ID |
| `/undo` | `/rewind` | Rewind the last user + assistant turn pair |
| `/tools` | — | List all 12 registered workspace tools and permissions |
| `/todos` | — | Show current `todo_write` task checklist |
| `/diff` | `/git` | Run `git status` and `git diff` directly inside workspace |
| `/init [--write]` | — | Inspect repo manifests and optionally write `AGENTS.md` |
| `/temp <0.0..1.0>` | — | Tune sampling temperature mid-session (not sent to Anthropic; current Claude models reject it) |
| `/turns <1..64>` | — | Tune maximum tool-loop turns per prompt |
| `/session [new\|id]` | — | Inspect or rotate sticky `x-opencode-session` prompt-cache ID |
| `/export [file.md]` | — | Export session transcript as Markdown inside workspace |
| `/shell <cmd>` | `/sh`, `/!`, `!<cmd>` | Run a sandboxed shell command directly without calling the LLM |
| `/exit` | `/quit`, `/q` | Exit the TUI harness |

## Providers

Every provider is selected with `--provider <name>` (or `/provider <name>` in the TUI). Explicit `--base-url` / `--model` flags always win; otherwise provider-specific environment variables are consulted before the built-in defaults.

| Provider | Wire format | Default endpoint | Environment variables |
| --- | --- | --- | --- |
| `anthropic` | Anthropic Messages (`/v1/messages`) | `https://api.anthropic.com` | `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` (Bearer, wins) or `ANTHROPIC_API_KEY` (x-api-key), `ANTHROPIC_MODEL` |
| `ollama` | Ollama NDJSON (`/api/chat`) | `http://127.0.0.1:11434` | — |
| `openai-compat` | OpenAI (`/v1/chat/completions`) | `http://127.0.0.1:8080/v1` | `LOCAL_LLM_API_KEY` |
| `kllm` | OpenAI (`/v1/chat/completions`) | `http://127.0.0.1:8080/v1` | `KLLM_API_KEY` (fallback `LOCAL_LLM_API_KEY`), `KLLM_BASE_URL`, `KLLM_MODEL` |
| `opencode-free` | OpenAI (`/v1/chat/completions`) | `https://opencode.ai/zen/v1` | `OPENCODE_API_KEY` |
| `opencode-go` | OpenAI (`/v1/chat/completions`) | `https://opencode.ai/zen/go/v1` | `OPENCODE_API_KEY` |

For the Anthropic and OpenAI-compatible providers, base URLs are accepted with or without a trailing `/v1`; an Anthropic base URL may also be given as the full `/v1/messages` (or `/v1/models`) endpoint. Ollama expects the host root (`http://127.0.0.1:11434`).

### Claude Code global configuration

If Claude Code is already configured globally through `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` (or `ANTHROPIC_API_KEY`), and `ANTHROPIC_MODEL` in your shell environment, ForgeCode reuses that setup with no new keys to copy (API-key/Bearer gateway setups; Bedrock/Vertex-style cloud signing is not supported):

```bash
# Picks up ANTHROPIC_BASE_URL / token / ANTHROPIC_MODEL automatically
./target/release/forge --provider anthropic

# Override on top of the Claude Code env when needed
./target/release/forge --provider anthropic --base-url https://api.tokenrouter.com --model anthropic/claude-sonnet-5
```

This also works mid-session with `/provider anthropic`, and `/models` lists the configured endpoint's catalog. Credential precedence matches Claude Code: `ANTHROPIC_AUTH_TOKEN` is sent only as `Authorization: Bearer` and wins over `ANTHROPIC_API_KEY`, which is sent only as `x-api-key`; requests also carry `anthropic-version`. Use a direct Anthropic API key for `api.anthropic.com`, or an auth token for Bearer-token proxies (the TokenRouter style).

### Hosted model from kllm (`/Users/yuvraj/kllm`)

kllm serves any GGUF model on Kaggle GPUs through llama-server behind an ngrok HTTPS URL, speaking both the OpenAI and Anthropic APIs. It works with the `kllm` provider out of the box:

```bash
# 1. Deploy a model (the server keeps running after kllm exits)
kllm up

# 2. Copy the Base URL, API key, and model name printed by kllm status
kllm status

# 3. Point ForgeCode at it (OpenAI wire)
export KLLM_API_KEY="kllm-..."
./target/release/forge --provider kllm --base-url https://xxxx.ngrok-free.app/v1 --model <model-from-kllm-status>

# …or set the env vars once and just select the provider
export KLLM_BASE_URL="https://xxxx.ngrok-free.app/v1"
export KLLM_MODEL="<model-from-kllm-status>"
./target/release/forge --provider kllm

# The same deployment also works over the Anthropic wire (kllm base URL
# without /v1). The kllm key must be passed explicitly as the Anthropic
# token for this command only; never point your global Anthropic
# credential at the kllm endpoint:
: "${KLLM_API_KEY:?set KLLM_API_KEY from the kllm status output first}"
ANTHROPIC_API_KEY= ANTHROPIC_AUTH_TOKEN="$KLLM_API_KEY" ./target/release/forge --provider anthropic --base-url https://xxxx.ngrok-free.app --model <model-from-kllm-status>
```

The model must be an instruct GGUF whose chat template supports tool calling. The server must be running (`kllm up`) while ForgeCode uses it; after `kllm down` the URL stops answering.

## Quick Start

```bash
cd rust-harness
cargo build --release

# Run against OpenCode Go plan (with sticky x-opencode-session prompt-cache routing)
export OPENCODE_API_KEY="your-go-plan-key"
./target/release/forge --provider opencode-go --model glm-5.3-flash --workspace /path/to/repo

# Run against OpenCode Zen Free models
./target/release/forge --provider opencode-free --model nemotron-3.5-lightning-free --workspace /path/to/repo

# Reuse the global Claude Code configuration (ANTHROPIC_* env vars)
./target/release/forge --provider anthropic

# Run against a model hosted with kllm (after `kllm up` + `kllm status`)
KLLM_API_KEY="kllm-..." ./target/release/forge --provider kllm --base-url https://xxxx.ngrok-free.app/v1 --model <model>

# Run against local Ollama (qwen2.5-coder, deepseek-coder-v2, etc.)
./target/release/forge --provider ollama --model qwen2.5-coder:14b --workspace /path/to/repo

# Run against llama.cpp server (OpenAI-compatible streaming)
./target/release/forge --provider openai-compat --base-url http://127.0.0.1:8080/v1 --model local --workspace /path/to/repo

# Single-shot non-interactive prompt
./target/release/forge -p "Find all HTTP handlers and summarize rate limiting"
```
