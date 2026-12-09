use crate::moe;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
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
    moe_source: Option<moe::Document>,
}
impl Worker {
    pub fn start() -> Result<Self, String> {
        let (python, roots) = Self::runtime().map_err(runtime_error)?;
        let checkpoint = env::var_os("MODEL_PAINT_CHECKPOINT")
            .map(PathBuf::from)
            .or_else(|| {
                roots
                    .iter()
                    .map(|p| p.join("checkpoint"))
                    .find(|p| p.join("model.safetensors").is_file())
            })
            .filter(|p| p.join("model.safetensors").is_file())
            .ok_or("Set MODEL_PAINT_CHECKPOINT to the pinned model directory.")?;
        let scripts = tempfile::tempdir().map_err(runtime_error)?;
        fs::write(
            scripts.path().join("inference.py"),
            include_str!("../worker/inference.py"),
        )
        .map_err(runtime_error)?;
        let entry = scripts.path().join("preview.py");
        fs::write(&entry, include_str!("../worker/preview.py")).map_err(runtime_error)?;
        Self::launch(python, scripts, entry, &checkpoint).map_err(runtime_error)
    }

    pub fn start_moe(document: &moe::Document) -> Result<Self, String> {
        let (python, _) = Self::runtime().map_err(runtime_error)?;
        let scripts = tempfile::tempdir().map_err(runtime_error)?;
        let entry = scripts.path().join("moe.py");
        let packed = scripts.path().join("model.paintmodel");
        document.save(&packed)?;
        fs::write(&entry, include_str!("../worker/moe.py")).map_err(runtime_error)?;
        let mut worker = Self::launch(python, scripts, entry, &packed).map_err(runtime_error)?;
        worker.moe_source = Some(document.clone());
        Ok(worker)
    }

    fn runtime() -> std::io::Result<(PathBuf, Vec<PathBuf>)> {
        let exe = env::current_exe()?;
        let dir = exe.parent().unwrap_or(Path::new("."));
        let cwd = env::current_dir()?;
        let mut roots = vec![dir.to_path_buf(), cwd.clone()];
        roots.extend(
            dir.ancestors()
                .filter(|p| p.join("Cargo.toml").is_file())
                .map(Path::to_owned),
        );
        let venv = if cfg!(windows) {
            ".venv/Scripts/python.exe"
        } else {
            ".venv/bin/python"
        };
        let python = env::var_os("MODEL_PAINT_PYTHON")
            .map(PathBuf::from)
            .or_else(|| roots.iter().map(|p| p.join(venv)).find(|p| p.is_file()))
            .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "python" } else { "python3" }));
        Ok((python, roots))
    }

    fn launch(
        python: PathBuf,
        scripts: tempfile::TempDir,
        entry: PathBuf,
        argument: &Path,
    ) -> std::io::Result<Self> {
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
            .arg(argument)
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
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
            moe_source: None,
        })
    }
    pub fn compare(&mut self, prompts: &[String; 2], mask: &[u8]) -> Result<Pairs, String> {
        let request = serde_json::json!({"prompts":prompts,"mask":mask});
        self.query(request, "pairs")
    }

    pub fn run_moe(
        &mut self,
        document: &moe::Document,
        prompt: &str,
        steps: usize,
    ) -> Result<Continuation, String> {
        if !self
            .moe_source
            .as_ref()
            .is_some_and(|source| source.shares_model(document))
        {
            return Err("Start a Tiny Gemma worker for this document.".into());
        }
        if !(1..=64).contains(&steps) {
            return Err("Choose 1–64 generation steps.".into());
        }
        if prompt.is_empty() || prompt.chars().count() > 400 {
            return Err("Enter a prompt of 1–400 characters.".into());
        }
        self.query(
            serde_json::json!({
                "prompt": prompt, "steps": steps, "gains": document.native_gains(),
            }),
            "continuation",
        )
    }

    fn query<T: DeserializeOwned>(
        &mut self,
        request: serde_json::Value,
        field: &str,
    ) -> Result<T, String> {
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
        let mut v: serde_json::Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if let Some(err) = v["error"].as_str() {
            return Err(err.into());
        }
        serde_json::from_value(v[field].take()).map_err(|e| e.to_string())
    }
}

fn runtime_error(error: std::io::Error) -> String {
    format!("Model runtime · {error}")
}
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
