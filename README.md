# ForgeCode (Rust Local Coding Harness)

A zero-cloud, ultra-low-latency coding agent harness written in Rust, modeled after OpenCode and Claude Code's tool-calling loop, designed exclusively for your **local LLMs** (Ollama, `llama.cpp`, LM Studio, vLLM) and **OpenCode Free / Go** models.

## Architecture

- **Interactive TUI & Slash Commands (`src/main.rs`, `src/commands.rs`)**: `crossterm` interactive terminal prompt with live `/` command autocomplete (`Tab` to complete, `Up`/`Down` to navigate suggestions or command history) plus standard OpenCode / Claude Code slash commands.
- **Zero-Copy Async Streaming (`src/stream.rs`)**: Streams raw HTTP byte chunks from `reqwest` directly through an incremental SSE (`data: {...}\n\n`) and Ollama NDJSON decoder. Tracks Time-To-First-Token (TTFT), throughput (`tok/s`), and upstream `usage` + `cached_tokens` in real time while assembling fragmented JSON tool-call deltas.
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
| `/provider <name> [url]` | `/p` | Switch between `opencode-go`, `opencode-free`, `ollama`, `openai-compat` |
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
| `/temp <0.0..1.0>` | — | Tune sampling temperature mid-session |
| `/turns <1..64>` | — | Tune maximum tool-loop turns per prompt |
| `/session [new\|id]` | — | Inspect or rotate sticky `x-opencode-session` prompt-cache ID |
| `/export [file.md]` | — | Export session transcript as Markdown inside workspace |
| `/shell <cmd>` | `/sh`, `/!`, `!<cmd>` | Run a sandboxed shell command directly without calling the LLM |
| `/exit` | `/quit`, `/q` | Exit the TUI harness |

## Quick Start

```bash
cd rust-harness
cargo build --release

# Run against OpenCode Go plan (with sticky x-opencode-session prompt-cache routing)
export OPENCODE_API_KEY="your-go-plan-key"
./target/release/forge --provider opencode-go --model glm-5.3-flash --workspace /path/to/repo

# Run against OpenCode Zen Free models
./target/release/forge --provider opencode-free --model nemotron-3.5-lightning-free --workspace /path/to/repo

# Run against local Ollama (qwen2.5-coder, deepseek-coder-v2, etc.)
./target/release/forge --provider ollama --model qwen2.5-coder:14b --workspace /path/to/repo

# Run against llama.cpp server (OpenAI-compatible streaming)
./target/release/forge --provider openai-compat --base-url http://127.0.0.1:8080/v1 --model local --workspace /path/to/repo

# Single-shot non-interactive prompt
./target/release/forge -p "Find all HTTP handlers and summarize rate limiting"
```
