use crate::neural::{Document, Role};
pub use crate::study_protocol::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub type Cell = (usize, usize);
const PROTOCOL: &str = "five-layer-canvas-table/2";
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
pub struct Trial {
    pub number: usize,
    pub task: Task,
    pub view: View,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct Order {
    pub table_first: bool,
    pub unstructured_first: bool,
    pub swap_variants: bool,
}

impl Order {
    pub const ALL: [Self; 8] = [
        Self::new(false, false, false),
        Self::new(false, false, true),
        Self::new(false, true, false),
        Self::new(false, true, true),
        Self::new(true, false, false),
        Self::new(true, false, true),
        Self::new(true, true, false),
        Self::new(true, true, true),
    ];

    const fn new(table_first: bool, unstructured_first: bool, swap_variants: bool) -> Self {
        Self {
            table_first,
            unstructured_first,
            swap_variants,
        }
    }

    pub fn label(self) -> String {
        format!(
            "{} first / {} first / variant set {}",
            if self.table_first {
                View::Table.label()
            } else {
                View::Canvas.label()
            },
            if self.unstructured_first {
                "Unstructured"
            } else {
                "Structured"
            },
            if self.swap_variants { "2" } else { "1" }
        )
    }

    pub fn trials(self) -> [Trial; TRIALS] {
        std::array::from_fn(|i| {
            let table = self.table_first ^ (i >= 2);
            let unstructured = self.unstructured_first ^ (i % 2 == 1);
            let second_variant = self.swap_variants ^ table;
            let task = match (unstructured, second_variant) {
                (false, false) => Task::S1,
                (false, true) => Task::S2,
                (true, false) => Task::U1,
                (true, true) => Task::U2,
            };
            Trial {
                number: i + 1,
                task,
                view: if table { View::Table } else { View::Canvas },
            }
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
    Probe {
        slot: usize,
    },
    SignedColors {
        enabled: bool,
    },
}

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Event<'a> {
    SessionStarted {
        order: Option<Order>,
        #[serde(skip_serializing_if = "Option::is_none")]
        authoring_protocol: Option<&'static str>,
        remix: Option<RemixSource<'a>>,
        started_unix_ms: u128,
        app_version: &'static str,
    },
    TrialStarted {
        trial: Trial,
        signed_colors: Option<bool>,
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
        artifact: &'a Artifact,
        task_family: Family,
        passed: bool,
        session_complete: bool,
    },
    RemixStageStarted {
        stage: Stage,
        signed_colors: Option<bool>,
    },
    RemixInteraction {
        stage: Stage,
        stage_ms: u128,
        #[serde(flatten)]
        interaction: &'a Interaction,
    },
    ComprehensionSubmitted {
        comprehension_correct: usize,
        total: usize,
        stage_ms: u128,
    },
    PredictionSubmitted {
        prediction_correct: usize,
        total: usize,
        stage_ms: u128,
    },
    RemixSubmitted {
        score: Score,
        artifact: &'a Artifact,
        passed: bool,
        stage_ms: u128,
    },
    SessionAborted {
        trial: Option<Trial>,
        trial_ms: Option<u128>,
        completed_trials: usize,
        remix_stage: Option<Stage>,
        remix_stage_ms: Option<u128>,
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

#[derive(Serialize)]
pub struct Artifact {
    pub filename: String,
    pub sha256: String,
}

#[derive(Serialize)]
struct RemixSource<'a> {
    artifact: &'a Artifact,
    view: View,
    spec: RemixSpec,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Comprehension,
    Prediction,
    Execution,
    Complete,
}

struct Remix {
    plan: RemixPlan,
    document: Document,
    view: View,
    stage: Stage,
    since: Instant,
}

enum StudyMode {
    Author {
        trials: [Trial; TRIALS],
        completed: usize,
        since: Option<Instant>,
    },
    Remix(Box<Remix>),
}

pub struct Session {
    path: PathBuf,
    file: File,
    id: String,
    started: Instant,
    sequence: u64,
    mode: StudyMode,
    aborted: bool,
}

impl Session {
    pub fn start(directory: &Path, order: Order) -> io::Result<Self> {
        Self::create(
            directory,
            StudyMode::Author {
                trials: order.trials(),
                completed: 0,
                since: None,
            },
            Some(order),
            None,
        )
    }

    pub fn start_remix(
        directory: &Path,
        source: &Path,
        view: View,
        spec: RemixSpec,
    ) -> io::Result<Self> {
        let filename = source
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| artifact_name(name))
            .ok_or_else(|| {
                io::Error::other("Choose an anonymous author artifact exported by Study.")
            })?;
        let bytes = crate::neural::read_document(source).map_err(io::Error::other)?;
        let document = Document::from_json(&bytes).map_err(io::Error::other)?;
        let artifact = Artifact {
            filename: filename.into(),
            sha256: checksum(&bytes),
        };
        let plan = RemixPlan::new(&document, spec).map_err(io::Error::other)?;
        let mut session = Self::create(
            directory,
            StudyMode::Remix(Box::new(Remix {
                plan,
                document,
                view,
                stage: Stage::Comprehension,
                since: Instant::now(),
            })),
            None,
            Some(RemixSource {
                artifact: &artifact,
                view,
                spec,
            }),
        )?;
        session.append(Event::RemixStageStarted {
            stage: Stage::Comprehension,
            signed_colors: (view == View::Canvas).then_some(true),
        })?;
        if let StudyMode::Remix(remix) = &mut session.mode {
            remix.since = Instant::now();
        }
        Ok(session)
    }

    fn create(
        directory: &Path,
        mode: StudyMode,
        order: Option<Order>,
        remix: Option<RemixSource<'_>>,
    ) -> io::Result<Self> {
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
            mode,
            aborted: false,
        };
        session.append(Event::SessionStarted {
            order,
            authoring_protocol: order.map(|_| "category-mapping/1"),
            remix,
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
        match &self.mode {
            StudyMode::Author {
                trials, completed, ..
            } if !self.aborted => trials.get(*completed).copied(),
            _ => None,
        }
    }

    pub fn active_trial(&self) -> Option<Trial> {
        match &self.mode {
            StudyMode::Author { since: Some(_), .. } => self.next_trial(),
            _ => None,
        }
    }

    pub fn begin_trial(&mut self) -> io::Result<Trial> {
        let trial = self
            .next_trial()
            .filter(|_| self.active_trial().is_none())
            .ok_or_else(|| io::Error::other("No trial is ready to start."))?;
        self.append(Event::TrialStarted {
            trial,
            signed_colors: (trial.view == View::Canvas).then_some(true),
        })?;
        if let StudyMode::Author { since, .. } = &mut self.mode {
            *since = Some(Instant::now());
        }
        Ok(trial)
    }

    pub fn interaction(&mut self, interaction: &Interaction) -> io::Result<()> {
        if matches!(interaction, Interaction::Probe { slot } if !(1..=VISIBLE).contains(slot)) {
            return Err(io::Error::other(
                "Only the fixed visible probes can be run.",
            ));
        }
        match &self.mode {
            StudyMode::Remix(remix) if !self.aborted && remix.stage != Stage::Complete => {
                if remix.stage != Stage::Execution
                    && !matches!(
                        interaction,
                        Interaction::LayerSelected { .. }
                            | Interaction::Probe { .. }
                            | Interaction::SignedColors { .. }
                    )
                {
                    return Err(io::Error::other("Editing is locked."));
                }
                self.append(Event::RemixInteraction {
                    stage: remix.stage,
                    stage_ms: remix.since.elapsed().as_millis(),
                    interaction,
                })
            }
            _ => {
                let (trial, trial_ms) = self.active()?;
                self.append(Event::Interaction {
                    trial,
                    trial_ms,
                    interaction,
                })
            }
        }
    }

    pub fn submit(&mut self, document: &Document) -> io::Result<Score> {
        let (trial, trial_ms) = self.active()?;
        let score = trial.task.score(document);
        let artifact = self.save_artifact(
            document,
            &format!("artifact-{}-t{}.paintmodel", self.id, trial.number),
        )?;
        self.append(Event::TrialSubmitted {
            trial,
            trial_ms,
            score,
            artifact: &artifact,
            task_family: trial.task.family(),
            passed: score.passed(),
            session_complete: trial.number == TRIALS,
        })?;
        if let StudyMode::Author {
            completed, since, ..
        } = &mut self.mode
        {
            *completed += 1;
            *since = None;
        }
        Ok(score)
    }

    pub fn remix(&self) -> Option<(Stage, View, &RemixPlan, &Document)> {
        match &self.mode {
            StudyMode::Remix(remix) if !self.aborted => {
                Some((remix.stage, remix.view, &remix.plan, &remix.document))
            }
            _ => None,
        }
    }

    pub fn submit_comprehension(&mut self, guesses: [Answer; DIAGNOSTICS]) -> io::Result<usize> {
        let (remix, stage_ms) = self.remix_at(Stage::Comprehension)?;
        let correct = remix.plan.comprehension(guesses);
        self.advance(
            Event::ComprehensionSubmitted {
                comprehension_correct: correct,
                total: DIAGNOSTICS,
                stage_ms,
            },
            Stage::Prediction,
        )?;
        Ok(correct)
    }

    pub fn submit_prediction(&mut self, guesses: [Answer; CHECKS]) -> io::Result<usize> {
        let (remix, stage_ms) = self.remix_at(Stage::Prediction)?;
        let correct = remix.plan.prediction(guesses);
        self.advance(
            Event::PredictionSubmitted {
                prediction_correct: correct,
                total: CHECKS,
                stage_ms,
            },
            Stage::Execution,
        )?;
        Ok(correct)
    }

    fn advance(&mut self, event: Event<'_>, stage: Stage) -> io::Result<()> {
        self.append(event)?;
        if let StudyMode::Remix(remix) = &mut self.mode {
            remix.stage = stage;
            remix.since = Instant::now();
        }
        Ok(())
    }

    pub fn submit_remix(&mut self, document: &Document) -> io::Result<Score> {
        let (remix, stage_ms) = self.remix_at(Stage::Execution)?;
        let score = remix.plan.score(document);
        let artifact = self.save_artifact(document, &format!("remix-{}.paintmodel", self.id))?;
        self.advance(
            Event::RemixSubmitted {
                score,
                artifact: &artifact,
                passed: score.passed(),
                stage_ms,
            },
            Stage::Complete,
        )?;
        Ok(score)
    }

    fn remix_at(&self, stage: Stage) -> io::Result<(&Remix, u128)> {
        match &self.mode {
            StudyMode::Remix(remix) if !self.aborted && remix.stage == stage => {
                Ok((remix, remix.since.elapsed().as_millis()))
            }
            _ => Err(io::Error::other("This remix stage is locked.")),
        }
    }

    pub fn abort(&mut self) -> io::Result<()> {
        let (completed_trials, remix_stage, remix_stage_ms) = match &self.mode {
            StudyMode::Author { completed, .. } if *completed < TRIALS => (*completed, None, None),
            StudyMode::Remix(remix) if remix.stage != Stage::Complete => (
                0,
                Some(remix.stage),
                Some(remix.since.elapsed().as_millis()),
            ),
            _ => return Ok(()),
        };
        if !self.aborted {
            self.append(Event::SessionAborted {
                trial: self.active_trial(),
                trial_ms: self.active().ok().map(|(_, ms)| ms),
                completed_trials,
                remix_stage,
                remix_stage_ms,
            })?;
            self.aborted = true;
        }
        Ok(())
    }

    fn active(&self) -> io::Result<(Trial, u128)> {
        match (&self.mode, self.active_trial()) {
            (
                StudyMode::Author {
                    since: Some(since), ..
                },
                Some(trial),
            ) => Ok((trial, since.elapsed().as_millis())),
            _ => Err(io::Error::other("No active trial.")),
        }
    }

    fn save_artifact(&self, document: &Document, filename: &str) -> io::Result<Artifact> {
        let path = self.path.with_file_name(filename);
        document.save(&path).map_err(io::Error::other)?;
        let bytes = std::fs::read(path)?;
        Ok(Artifact {
            filename: filename.into(),
            sha256: checksum(&bytes),
        })
    }

    fn append(&mut self, event: Event<'_>) -> io::Result<()> {
        let durable = !matches!(
            event,
            Event::Interaction { .. } | Event::RemixInteraction { .. }
        );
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

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn artifact_name(name: &str) -> bool {
    let Some((id, trial)) = name
        .strip_prefix("artifact-model-paint-study-")
        .and_then(|s| s.strip_suffix(".paintmodel"))
        .and_then(|s| s.rsplit_once("-t"))
    else {
        return false;
    };
    id.len() == 12
        && id.bytes().all(|byte| byte.is_ascii_alphanumeric())
        && matches!(trial, "1" | "2" | "3" | "4")
}
