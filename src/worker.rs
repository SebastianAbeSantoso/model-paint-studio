use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Continuation {
    pub text: String,
    pub tokens: Vec<u32>,
    #[serde(default)]
    pub pieces: Vec<String>,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Pair {
    pub before: Continuation,
    pub after: Continuation,
}
pub type Pairs = [Pair; 2];

pub struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    log: fs::File,
    _scripts: tempfile::TempDir,
}
impl Worker {
    pub fn start() -> Result<Self, String> {
        Self::launch().map_err(|e| format!("Model runtime: {e}"))
    }
    fn launch() -> std::io::Result<Self> {
        let exe = env::current_exe()?;
        let dir = exe.parent().unwrap_or(Path::new("."));
        let cwd = env::current_dir()?;
        let mut roots = vec![dir.to_path_buf(), cwd.clone()];
        roots.extend(
            dir.ancestors()
                .filter(|p| p.join("Cargo.toml").is_file())
                .map(Path::to_owned),
        );
        let checkpoint = env::var_os("MODEL_PAINT_CHECKPOINT")
            .map(PathBuf::from)
            .or_else(|| {
                roots
                    .iter()
                    .map(|p| p.join("checkpoint"))
                    .find(|p| p.join("model.safetensors").is_file())
            })
            .unwrap_or_else(|| env::temp_dir().join("res-brush-gemma-1f5a65c"));
        if !checkpoint.join("model.safetensors").is_file() {
            return Err(std::io::Error::other(
                "Set MODEL_PAINT_CHECKPOINT to the pinned model directory.",
            ));
        }
        let venv = if cfg!(windows) {
            ".venv/Scripts/python.exe"
        } else {
            ".venv/bin/python"
        };
        let python = env::var_os("MODEL_PAINT_PYTHON")
            .map(PathBuf::from)
            .or_else(|| roots.iter().map(|p| p.join(venv)).find(|p| p.is_file()))
            .or_else(|| {
                dir.ancestors()
                    .map(|p| p.join("Instruments").join(venv))
                    .find(|p| p.is_file())
            })
            .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "python" } else { "python3" }));
        let scripts = tempfile::tempdir()?;
        fs::write(
            scripts.path().join("inference.py"),
            include_str!("../worker/inference.py"),
        )?;
        let entry = scripts.path().join("preview.py");
        fs::write(&entry, include_str!("../worker/preview.py"))?;
        let log = tempfile::tempfile()?;
        let mut cmd = Command::new(python);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut child = cmd
            .arg("-u")
            .arg(entry)
            .arg(checkpoint)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(log.try_clone()?))
            .spawn()?;
        Ok(Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            log,
            _scripts: scripts,
        })
    }
    pub fn compare(&mut self, prompts: &[String; 2], mask: &[u8]) -> Result<Pairs, String> {
        let request = serde_json::json!({"prompts":prompts,"mask":mask});
        writeln!(self.input, "{request}")
            .and_then(|_| self.input.flush())
            .map_err(|e| e.to_string())?;
        let mut line = String::new();
        if self
            .output
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            let mut diagnostic = String::new();
            let _ = self
                .log
                .seek(SeekFrom::Start(0))
                .and_then(|_| self.log.read_to_string(&mut diagnostic));
            return Err(format!(
                "Worker exited. {}",
                diagnostic
                    .lines()
                    .last()
                    .unwrap_or("Check MODEL_PAINT_PYTHON.")
            ));
        }
        let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if let Some(err) = v["error"].as_str() {
            return Err(err.into());
        }
        serde_json::from_value(v["pairs"].clone()).map_err(|e| e.to_string())
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
