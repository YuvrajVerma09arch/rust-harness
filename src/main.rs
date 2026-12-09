mod agent;
mod commands;
mod config;
mod protocol;
mod sandbox;
mod stream;
mod tools;

use agent::AgentHarness;
use anyhow::Result;
use clap::{Parser, ValueEnum};
use commands::{handle_slash_command, matching_commands, parse_input, CommandOutcome, ParsedInput};
use config::{ApiKeyKind, HarnessConfig, PermissionPolicy, ProviderKind};
use crossterm::cursor::MoveToColumn;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, Clear, ClearType};
use sandbox::WorkspaceSandbox;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, ValueEnum)]
enum CliProvider {
    Ollama,
    OpenaiCompat,
    Kllm,
    Anthropic,
    OpencodeFree,
    OpencodeGo,
}

#[derive(Debug, Clone, ValueEnum)]
enum CliPolicy {
    ReadAuto,
    StrictAsk,
    FullSandbox,
}

#[derive(Parser, Debug)]
#[command(name = "forge", version, about = "Fast local-codebase coding harness in Rust for local LLMs, Anthropic, and OpenCode Free/Go")]
struct Args {
    /// Model backend provider (anthropic, ollama, openai-compat, kllm, opencode-free, opencode-go)
    #[arg(long, value_enum, default_value = "ollama")]
    provider: CliProvider,

    /// Base URL for local LLM or OpenCode endpoint
    #[arg(long)]
    base_url: Option<String>,

    /// Model identifier (defaults per provider, e.g. glm-5.3-flash or nemotron-3.5-lightning-free)
    #[arg(long)]
    model: Option<String>,

    /// Local codebase root directory (strict sandbox boundary)
    #[arg(long, default_value = ".")]
    workspace: PathBuf,

    /// Single-shot prompt (if omitted, starts interactive streaming TUI)
    #[arg(short, long)]
    prompt: Option<String>,

    /// Permission policy for local tool calls
    #[arg(long, value_enum, default_value = "read-auto")]
    policy: CliPolicy,

    /// Sampling temperature
    #[arg(long, default_value_t = 0.2)]
    temperature: f32,

    /// Maximum model turns per prompt
    #[arg(long, default_value_t = 12)]
    max_turns: usize,
}

struct RawModeGuard;

impl RawModeGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        Ok(Self)
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
    }
}

fn generate_session_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("forge-{nanos}-{:x}", std::process::id())
}

fn print_banner(harness: &AgentHarness) {
    let cfg = harness.config();
    println!(
        "\x1b[1;33mForgeCode TUI\x1b[0m | workspace={} | provider={} | model={} | policy={}",
        harness.sandbox().root().display(),
        cfg.provider,
        cfg.model,
        cfg.permission_policy
    );
    println!(
        "\x1b[2mType a prompt or slash command (/help, /model, /provider, /cost, /status, /diff, /clear, /exit). Press Tab to autocomplete.\x1b[0m"
    );
}

fn render_tui_prompt(
    stdout: &mut io::Stdout,
    prompt_label: &str,
    buf: &str,
    cursor_chars: usize,
    suggestions: &[&'static commands::SlashCommandSpec],
    selected_idx: usize,
    prev_menu_lines: &mut u16,
) -> io::Result<()> {
    // Clear previously drawn autocomplete lines below the prompt.
    if *prev_menu_lines > 0 {
        for _ in 0..*prev_menu_lines {
            write!(stdout, "\r\n")?;
            execute!(stdout, Clear(ClearType::CurrentLine))?;
        }
        write!(stdout, "\x1b[{}A", *prev_menu_lines)?;
    }

    execute!(stdout, MoveToColumn(0), Clear(ClearType::CurrentLine))?;
    write!(stdout, "\x1b[1;33m{prompt_label}\x1b[0m {buf}")?;

    let mut drawn_lines = 0u16;
    let visible = suggestions.iter().take(6).collect::<Vec<_>>();
    if !visible.is_empty() {
        for (i, spec) in visible.iter().enumerate() {
            write!(stdout, "\r\n")?;
            execute!(stdout, Clear(ClearType::CurrentLine))?;
            if i == selected_idx {
                write!(
                    stdout,
                    "  \x1b[30;43m {:<12} \x1b[0m \x1b[37m{}\x1b[0m",
                    spec.name, spec.description
                )?;
            } else {
                write!(
                    stdout,
                    "  \x1b[33m{:<14}\x1b[0m \x1b[2m{}\x1b[0m",
                    spec.name, spec.description
                )?;
            }
            drawn_lines += 1;
        }
        write!(stdout, "\x1b[{drawn_lines}A")?;
    }

    *prev_menu_lines = drawn_lines;
    let target_col = (prompt_label.len() + 1 + cursor_chars) as u16;
    execute!(stdout, MoveToColumn(target_col))?;
    stdout.flush()
}

fn clear_tui_menu(stdout: &mut io::Stdout, prev_menu_lines: &mut u16) -> io::Result<()> {
    if *prev_menu_lines > 0 {
        for _ in 0..*prev_menu_lines {
            write!(stdout, "\r\n")?;
            execute!(stdout, Clear(ClearType::CurrentLine))?;
        }
        write!(stdout, "\x1b[{}A\r\n", *prev_menu_lines)?;
        *prev_menu_lines = 0;
    } else {
        write!(stdout, "\r\n")?;
    }
    stdout.flush()
}

fn read_tui_line(prompt_label: &str, history: &[String]) -> io::Result<Option<String>> {
    let mut stdout = io::stdout();
    let _raw = RawModeGuard::enter()?;

    let mut buf = String::new();
    let mut cursor_chars = 0usize;
    let mut history_pos: Option<usize> = None;
    let mut menu_selected = 0usize;
    let mut show_menu = true;
    let mut prev_menu_lines = 0u16;

    loop {
        let suggestions = if show_menu && buf.starts_with('/') && !buf.contains(' ') {
            matching_commands(&buf)
        } else {
            Vec::new()
        };
        if !suggestions.is_empty() && menu_selected >= suggestions.len().min(6) {
            menu_selected = 0;
        }

        render_tui_prompt(
            &mut stdout,
            prompt_label,
            &buf,
            cursor_chars,
            &suggestions,
            menu_selected,
            &mut prev_menu_lines,
        )?;

        if let Event::Key(KeyEvent { code, modifiers, .. }) = event::read()? {
            match (code, modifiers) {
                (KeyCode::Char('c'), m) if m.contains(KeyModifiers::CONTROL) => {
                    clear_tui_menu(&mut stdout, &mut prev_menu_lines)?;
                    return Ok(Some(String::new()));
                }
                (KeyCode::Char('d'), m) if m.contains(KeyModifiers::CONTROL) && buf.is_empty() => {
                    clear_tui_menu(&mut stdout, &mut prev_menu_lines)?;
                    return Ok(None);
                }
                (KeyCode::Enter, _) => {
                    // If user typed a partial slash command with menu active and did not type space,
                    // accept exact match or execute directly.
                    clear_tui_menu(&mut stdout, &mut prev_menu_lines)?;
                    return Ok(Some(buf));
                }
                (KeyCode::Tab, _) => {
                    if let Some(spec) = suggestions.get(menu_selected) {
                        buf = format!("{} ", spec.name);
                        cursor_chars = buf.chars().count();
                    }
                }
                (KeyCode::Esc, _) => {
                    show_menu = false;
                }
                (KeyCode::Up, _) => {
                    if !suggestions.is_empty() {
                        let visible_len = suggestions.len().min(6);
                        menu_selected = if menu_selected == 0 {
                            visible_len - 1
                        } else {
                            menu_selected - 1
                        };
                    } else if !history.is_empty() {
                        let next_idx = match history_pos {
                            None => history.len() - 1,
                            Some(0) => 0,
                            Some(i) => i - 1,
                        };
                        history_pos = Some(next_idx);
                        buf = history[next_idx].clone();
                        cursor_chars = buf.chars().count();
                        show_menu = true;
                    }
                }
                (KeyCode::Down, _) => {
                    if !suggestions.is_empty() {
                        let visible_len = suggestions.len().min(6);
                        menu_selected = (menu_selected + 1) % visible_len;
                    } else if let Some(idx) = history_pos {
                        if idx + 1 < history.len() {
                            history_pos = Some(idx + 1);
                            buf = history[idx + 1].clone();
                        } else {
                            history_pos = None;
                            buf.clear();
                        }
                        cursor_chars = buf.chars().count();
                    }
                }
                (KeyCode::Left, _) => {
                    cursor_chars = cursor_chars.saturating_sub(1);
                }
                (KeyCode::Right, _) => {
                    let len = buf.chars().count();
                    if cursor_chars < len {
                        cursor_chars += 1;
                    }
                }
                (KeyCode::Backspace, _) => {
                    if cursor_chars > 0 {
                        let byte_idx = buf
                            .char_indices()
                            .nth(cursor_chars - 1)
                            .map(|(i, _)| i)
                            .unwrap_or(buf.len());
                        buf.remove(byte_idx);
                        cursor_chars -= 1;
                        show_menu = true;
                        menu_selected = 0;
                    }
                }
                (KeyCode::Char(ch), _) => {
                    let byte_idx = buf
                        .char_indices()
                        .nth(cursor_chars)
                        .map(|(i, _)| i)
                        .unwrap_or(buf.len());
                    buf.insert(byte_idx, ch);
                    cursor_chars += 1;
                    show_menu = true;
                    menu_selected = 0;
                }
                _ => {}
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let provider = match args.provider {
        CliProvider::Ollama => ProviderKind::Ollama,
        CliProvider::OpenaiCompat => ProviderKind::OpenaiCompat,
        CliProvider::Kllm => ProviderKind::Kllm,
        CliProvider::Anthropic => ProviderKind::Anthropic,
        CliProvider::OpencodeFree => ProviderKind::OpencodeFree,
        CliProvider::OpencodeGo => ProviderKind::OpencodeGo,
    };
    let permission_policy = match args.policy {
        CliPolicy::ReadAuto => PermissionPolicy::ReadAuto,
        CliPolicy::StrictAsk => PermissionPolicy::StrictAsk,
        CliPolicy::FullSandbox => PermissionPolicy::FullSandbox,
    };

    let base_url = HarnessConfig::resolve_base_url(provider, args.base_url);
    let model = HarnessConfig::resolve_model(provider, args.model);
    let (api_key, api_key_kind) = HarnessConfig::env_credential_for(provider)
        .map(|(key, kind)| (Some(key), kind))
        .unwrap_or((None, ApiKeyKind::Bearer));

    let sandbox = WorkspaceSandbox::new(&args.workspace)?;
    let config = HarnessConfig {
        provider,
        base_url,
        model,
        api_key,
        api_key_kind,
        session_id: generate_session_id(),
        workspace_root: sandbox.root().to_path_buf(),
        temperature: args.temperature,
        max_tokens: 4096,
        max_turns: args.max_turns,
        context_char_budget: 96_000,
        command_timeout_secs: 20,
        permission_policy,
    };

    let mut harness = AgentHarness::new(config, sandbox);
    print_banner(&harness);

    if let Some(prompt) = args.prompt {
        match parse_input(&prompt) {
            ParsedInput::Slash { command, args } => {
                handle_slash_command(&mut harness, &command, &args, false).await?;
            }
            ParsedInput::ShellShortcut(cmd) => {
                let out = harness.run_direct_shell(&cmd).await?;
                println!("{out}");
            }
            ParsedInput::Prompt(p) => {
                harness.run_prompt(&p).await?;
            }
        }
        return Ok(());
    }

    let is_tty = io::stdin().is_terminal() && io::stdout().is_terminal();
    let mut history: Vec<String> = Vec::new();
    let stdin = io::stdin();
    let mut piped_lines = stdin.lock().lines();

    loop {
        let prompt_label = format!("\nforge [{}]>", harness.config().model);
        let raw_line = if is_tty {
            println!();
            match read_tui_line(&format!("forge [{}]>", harness.config().model), &history)? {
                Some(line) => line,
                None => break,
            }
        } else {
            print!("{prompt_label} ");
            io::stdout().flush()?;
            match piped_lines.next() {
                Some(Ok(line)) => line,
                _ => break,
            }
        };

        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if history.last().map(|s| s.as_str()) != Some(trimmed) {
            history.push(trimmed.to_string());
        }

        match parse_input(trimmed) {
            ParsedInput::Slash { command, args } => {
                match handle_slash_command(&mut harness, &command, &args, is_tty).await {
                    Ok(CommandOutcome::Exit) => break,
                    Ok(CommandOutcome::Handled) => {}
                    Err(err) => eprintln!("Command error: {err:#}"),
                }
            }
            ParsedInput::ShellShortcut(cmd) => {
                if let Err(err) = handle_slash_command(&mut harness, "/shell", &cmd, is_tty).await {
                    eprintln!("Shell error: {err:#}");
                }
            }
            ParsedInput::Prompt(p) => {
                if matches!(p.as_str(), "exit" | "quit") {
                    break;
                }
                if let Err(err) = harness.run_prompt(&p).await {
                    eprintln!("Harness error: {err:#}");
                }
            }
        }
    }

    Ok(())
}
