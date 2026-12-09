use anyhow::{bail, Context, Result};
use std::path::{Component, Path, PathBuf};

/// Blocks read/write access to secret/credential files even inside the workspace.
const BLOCKED_FILENAMES: &[&str] = &[
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    "id_rsa",
    "id_ed25519",
];

#[derive(Debug, Clone)]
pub struct WorkspaceSandbox {
    root: PathBuf,
}

impl WorkspaceSandbox {
    pub fn new(workspace_root: impl AsRef<Path>) -> Result<Self> {
        let canonical = workspace_root
            .as_ref()
            .canonicalize()
            .with_context(|| format!("Workspace root not found: {}", workspace_root.as_ref().display()))?;

        if !canonical.is_dir() {
            bail!("Workspace root must be a directory: {}", canonical.display());
        }

        Ok(Self { root: canonical })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolves a user/model-provided path and guarantees it cannot escape `self.root`.
    /// Works both for existing files (full symlink canonicalization) and new files
    /// (canonicalizing the nearest existing ancestor directory).
    pub fn resolve_existing(&self, rel_or_abs: &str) -> Result<PathBuf> {
        let candidate = self.normalize_input(rel_or_abs)?;
        let canonical = candidate
            .canonicalize()
            .with_context(|| format!("Path does not exist: {}", rel_or_abs))?;

        self.assert_within_root(&canonical)?;
        self.assert_not_sensitive(&canonical)?;
        Ok(canonical)
    }

    pub fn resolve_for_write(&self, rel_or_abs: &str) -> Result<PathBuf> {
        let candidate = self.normalize_input(rel_or_abs)?;
        self.assert_not_sensitive(&candidate)?;

        // Walk up to nearest existing ancestor to resolve symlinks safely.
        let mut ancestor = candidate.as_path();
        let mut tail_parts: Vec<&std::ffi::OsStr> = Vec::new();
        while !ancestor.exists() {
            if let Some(name) = ancestor.file_name() {
                tail_parts.push(name);
            }
            ancestor = ancestor
                .parent()
                .context("Cannot resolve parent directory outside filesystem root")?;
        }

        let mut resolved = ancestor.canonicalize()?;
        self.assert_within_root(&resolved)?;

        for part in tail_parts.into_iter().rev() {
            resolved.push(part);
        }
        self.assert_within_root(&resolved)?;
        Ok(resolved)
    }

    pub fn relative_display(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/")
    }

    fn normalize_input(&self, input: &str) -> Result<PathBuf> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Ok(self.root.clone());
        }

        let raw = Path::new(trimmed);
        let joined = if raw.is_absolute() {
            raw.to_path_buf()
        } else {
            self.root.join(raw)
        };

        // Lexically normalize `.` and `..` before hitting the filesystem.
        let mut out = PathBuf::new();
        for comp in joined.components() {
            match comp {
                Component::ParentDir => {
                    if !out.pop() {
                        bail!("Path traversal outside root rejected: {}", input);
                    }
                }
                Component::CurDir => {}
                other => out.push(other.as_os_str()),
            }
        }
        Ok(out)
    }

    fn assert_within_root(&self, canonical: &Path) -> Result<()> {
        if !canonical.starts_with(&self.root) {
            bail!(
                "Sandbox violation: '{}' escapes workspace '{}'",
                canonical.display(),
                self.root.display()
            );
        }
        Ok(())
    }

    fn assert_not_sensitive(&self, path: &Path) -> Result<()> {
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if BLOCKED_FILENAMES.contains(&name) || name.ends_with(".pem") || name.ends_with(".key") {
                bail!("Access to sensitive file '{}' is blocked by harness policy", name);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn blocks_parent_traversal() {
        let cwd = env::current_dir().unwrap();
        let sandbox = WorkspaceSandbox::new(&cwd).unwrap();
        let res = sandbox.resolve_for_write("../../etc/passwd");
        assert!(res.is_err());
    }

    #[test]
    fn blocks_dotenv_reads() {
        let cwd = env::current_dir().unwrap();
        let sandbox = WorkspaceSandbox::new(&cwd).unwrap();
        let res = sandbox.resolve_for_write(".env");
        assert!(res.is_err());
    }
}
