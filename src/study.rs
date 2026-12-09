use crate::neural::{ALPHABET, Document, Role};
use serde::Serialize;
use std::{
    fs::File,
    io::{self, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub type Cell = (usize, usize);
const PROTOCOL: &str = "five-layer-canvas-table/1";
const TRIALS: usize = 4;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum View {
    #[default]
    Canvas,
    Table,
}

impl View {
    pub fn label(self) -> &'static str {
        match self {
            Self::Canvas => "Canvas",
            Self::Table => "Labeled table",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    RouteB,
    PredictI,
}

impl Task {
    pub fn title(self) -> &'static str {
        match self {
            Self::RouteB => "Route b to expert A",
            Self::PredictI => "Predict i after a in expert B",
        }
    }

    pub fn instructions(self) -> &'static str {
        match self {
            Self::RouteB => {
                "When the previous symbol is b, route to expert A and repeat the last symbol. Keep routing and the next symbol unchanged for every other context."
            }
            Self::PredictI => {
                "When expert B is selected and the last symbol is a, predict i. Keep routing unchanged everywhere and keep all other next symbols unchanged."
            }
        }
    }

    pub fn prompt(self) -> &'static str {
        "ba"
    }

    pub fn score(self, document: &Document) -> Score {
        let baseline = Document::example();
        let mut score = Score::default();
        for previous in ALPHABET.chars() {
            for last in ALPHABET.chars() {
                let prompt = format!("{previous}{last}");
                let before = baseline.run(&prompt, 1).expect("valid study prompt").first;
                let after = document.run(&prompt, 1).expect("valid study prompt").first;
                let expected = match self {
                    Self::RouteB if previous == 'b' => Some(('A', last)),
                    Self::PredictI if before.expert == 'B' && last == 'a' => Some(('B', 'i')),
                    _ => None,
                };
                let actual = (after.expert, after.next);
                if let Some(expected) = expected {
                    score.target_total += 1;
                    score.target_matches += usize::from(actual == expected);
                } else {
                    score.control_total += 1;
                    score.control_matches += usize::from(actual == (before.expert, before.next));
                }
            }
        }
        score
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct Score {
    pub target_matches: usize,
    pub target_total: usize,
    pub control_matches: usize,
    pub control_total: usize,
}

impl Score {
    pub fn passed(self) -> bool {
        self.target_matches == self.target_total && self.control_matches == self.control_total
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct Trial {
    pub number: usize,
    pub task: Task,
    pub view: View,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    #[default]
    A,
    B,
    C,
    D,
}

impl Order {
    pub const ALL: [Self; 4] = [Self::A, Self::B, Self::C, Self::D];

    pub fn label(self) -> &'static str {
        match self {
            Self::A => "A · Canvas first, routing first",
            Self::B => "B · Table first, routing first",
            Self::C => "C · Canvas first, prediction first",
            Self::D => "D · Table first, prediction first",
        }
    }

    pub fn trials(self) -> [Trial; TRIALS] {
        let views = match self {
            Self::A | Self::C => [View::Canvas, View::Table],
            Self::B | Self::D => [View::Table, View::Canvas],
        };
        let tasks = match self {
            Self::A | Self::B => [Task::RouteB, Task::PredictI],
            Self::C | Self::D => [Task::PredictI, Task::RouteB],
        };
        std::array::from_fn(|i| Trial {
            number: i + 1,
            task: tasks[i % 2],
            view: views[i / 2],
        })
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum Interaction {
    SetPixels {
        layer: Role,
        from: Cell,
        to: Cell,
        pixel: u8,
        changed_cells: usize,
    },
    LayerSelected {
        layer: Role,
    },
    LayerEnabled {
        layer: Role,
        enabled: bool,
    },
    WeightScale {
        layer: Role,
        value: u8,
        new_undo_entry: bool,
    },
    Undo,
    Redo,
    Run {
        valid: bool,
        steps: usize,
    },
}

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Event<'a> {
    SessionStarted {
        order: Order,
        started_unix_ms: u128,
        app_version: &'static str,
    },
    TrialStarted {
        trial: Trial,
    },
    Interaction {
        trial: Trial,
        trial_ms: u128,
        #[serde(flatten)]
        interaction: &'a Interaction,
    },
    TrialSubmitted {
        trial: Trial,
        trial_ms: u128,
        score: Score,
        passed: bool,
        session_complete: bool,
    },
    SessionAborted {
        trial: Option<Trial>,
        trial_ms: Option<u128>,
        completed_trials: usize,
    },
}

#[derive(Serialize)]
struct Record<'a> {
    schema: &'static str,
    session_id: &'a str,
    sequence: u64,
    elapsed_ms: u128,
    #[serde(flatten)]
    event: Event<'a>,
}

pub struct Session {
    path: PathBuf,
    file: File,
    id: String,
    started: Instant,
    sequence: u64,
    trials: [Trial; TRIALS],
    completed: usize,
    active_since: Option<Instant>,
}

impl Session {
    pub fn start(directory: &Path, order: Order) -> io::Result<Self> {
        let started_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(io::Error::other)?
            .as_millis();
        let temporary = tempfile::Builder::new()
            .prefix("model-paint-study-")
            .suffix(".jsonl")
            .rand_bytes(12)
            .tempfile_in(directory)?;
        let path = temporary.path().to_owned();
        let id = path
            .file_stem()
            .and_then(|name| name.to_str())
            .expect("generated ASCII filename")
            .to_owned();
        let mut session = Self {
            path,
            file: temporary.reopen()?,
            id,
            started: Instant::now(),
            sequence: 0,
            trials: order.trials(),
            completed: 0,
            active_since: None,
        };
        session.append(Event::SessionStarted {
            order,
            started_unix_ms,
            app_version: env!("CARGO_PKG_VERSION"),
        })?;
        temporary.keep().map_err(|error| error.error)?;
        Ok(session)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn next_trial(&self) -> Option<Trial> {
        self.trials.get(self.completed).copied()
    }

    pub fn active_trial(&self) -> Option<Trial> {
        self.active_since.and_then(|_| self.next_trial())
    }

    pub fn begin_trial(&mut self) -> io::Result<Trial> {
        let trial = self
            .next_trial()
            .filter(|_| self.active_since.is_none())
            .ok_or_else(|| io::Error::other("No trial is ready to start."))?;
        self.append(Event::TrialStarted { trial })?;
        self.active_since = Some(Instant::now());
        Ok(trial)
    }

    pub fn interaction(&mut self, interaction: &Interaction) -> io::Result<()> {
        let (trial, trial_ms) = self.active()?;
        self.append(Event::Interaction {
            trial,
            trial_ms,
            interaction,
        })
    }

    pub fn submit(&mut self, document: &Document) -> io::Result<Score> {
        let (trial, trial_ms) = self.active()?;
        let score = trial.task.score(document);
        self.append(Event::TrialSubmitted {
            trial,
            trial_ms,
            score,
            passed: score.passed(),
            session_complete: self.completed + 1 == self.trials.len(),
        })?;
        self.completed += 1;
        self.active_since = None;
        Ok(score)
    }

    pub fn abort(&mut self) -> io::Result<()> {
        if self.next_trial().is_some() {
            self.append(Event::SessionAborted {
                trial: self.active_trial(),
                trial_ms: self.active_since.map(|start| start.elapsed().as_millis()),
                completed_trials: self.completed,
            })?;
            self.completed = self.trials.len();
            self.active_since = None;
        }
        Ok(())
    }

    fn active(&self) -> io::Result<(Trial, u128)> {
        let trial = self
            .active_trial()
            .ok_or_else(|| io::Error::other("No active trial."))?;
        Ok((
            trial,
            self.active_since
                .expect("active trial")
                .elapsed()
                .as_millis(),
        ))
    }

    fn append(&mut self, event: Event<'_>) -> io::Result<()> {
        let durable = !matches!(event, Event::Interaction { .. });
        let mut line = serde_json::to_vec(&Record {
            schema: PROTOCOL,
            session_id: &self.id,
            sequence: self.sequence,
            elapsed_ms: self.started.elapsed().as_millis(),
            event,
        })?;
        line.push(b'\n');
        let offset = self.file.stream_position()?;
        let result = self.file.write_all(&line).and_then(|()| {
            if durable {
                self.file.sync_data()
            } else {
                Ok(())
            }
        });
        if let Err(error) = result {
            self.file.set_len(offset)?;
            self.file.seek(SeekFrom::Start(offset))?;
            return Err(error);
        }
        self.sequence += 1;
        Ok(())
    }
}
