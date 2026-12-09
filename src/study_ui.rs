use crate::neural_ui::NeuralEditor;
use eframe::egui;
use model_paint_studio::{
    neural::{ALPHABET, Document},
    study::{Answer, Context, Order, RemixSpec, Score, Session, Stage, Trial, View},
};
use std::path::PathBuf;

#[derive(Default)]
pub struct Study {
    order: Order,
    remix_mode: bool,
    source: Option<PathBuf>,
    spec: RemixSpec,
    view: View,
    guesses: Vec<Guess>,
    remix_score: Option<Score>,
    session: Option<Session>,
    editor: Option<NeuralEditor>,
    results: Vec<(Trial, Score)>,
    error: Option<String>,
}

impl Study {
    pub fn undo(&mut self) {
        if let Some(editor) = &mut self.editor {
            editor.undo();
        }
    }

    pub fn redo(&mut self) {
        if let Some(editor) = &mut self.editor {
            editor.redo();
        }
    }

    pub fn flush(&mut self) {
        if let (Some(session), Some(editor)) = (&mut self.session, &mut self.editor) {
            for interaction in editor.take_interactions() {
                if let Err(error) = session.interaction(&interaction) {
                    self.error = Some(format!("Could not write the study log · {error}"));
                    break;
                }
            }
        }
    }

    pub fn close(&mut self) -> bool {
        self.flush();
        if let Some(session) = &mut self.session
            && let Err(error) = session.abort()
        {
            self.error = Some(format!("Could not close the study log · {error}"));
            return rfd::MessageDialog::new()
                .set_title("Close study")
                .set_description("The study log could not be finalized. Close the study anyway?")
                .set_buttons(rfd::MessageButtons::YesNo)
                .show()
                == rfd::MessageDialogResult::Yes;
        }
        true
    }

    pub fn show(&mut self, ctx: &egui::Context) -> bool {
        let mut close = false;
        egui::TopBottomPanel::top("study toolbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Canvas vs table");
                ui.separator();
                if let Some(editor) = &self.editor {
                    let (can_undo, can_redo) = (editor.can_undo(), editor.can_redo());
                    if ui
                        .add_enabled(can_undo, egui::Button::new("Undo"))
                        .clicked()
                    {
                        self.undo();
                    }
                    if ui
                        .add_enabled(can_redo, egui::Button::new("Redo"))
                        .clicked()
                    {
                        self.redo();
                    }
                    ui.separator();
                }
                close = ui.button("Leave study").clicked();
            });
        });

        if let Some(session) = &self.session {
            egui::TopBottomPanel::bottom("study file").show(ctx, |ui| {
                ui.label(format!("Local log  {}", session.path().display()));
            });
        }
        if let Some(message) = &self.error {
            egui::TopBottomPanel::bottom("study error").show(ctx, |ui| {
                ui.colored_label(ui.visuals().error_fg_color, message);
            });
        }
        if let Some((stage, _, _, _)) = self.session.as_ref().and_then(Session::remix) {
            self.show_remix(ctx, stage);
        } else if let Some(trial) = self.session.as_ref().and_then(Session::active_trial) {
            let mut submit = false;
            egui::TopBottomPanel::top("study task").show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("Trial {} of 4", trial.number));
                    ui.separator();
                    ui.label(trial.view.label());
                    ui.separator();
                    ui.heading(format!(
                        "{:?} · {:?} authoring",
                        trial.task,
                        trial.task.family()
                    ));
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(trial.task.instructions());
                    submit = ui
                        .add_enabled(self.error.is_none(), egui::Button::new("Submit trial"))
                        .clicked();
                });
                ui.weak("Router reads the previous symbol. Input maps the last symbol to hidden activations (ReLU). Output maps those activations to the next symbol.");
            });
            if let Some(editor) = &mut self.editor {
                editor.show(ctx);
            }
            self.flush();
            if submit && self.error.is_none() {
                let session = self.session.as_mut().expect("active session");
                let editor = self.editor.as_ref().expect("active editor");
                match session.submit(&editor.document) {
                    Ok(score) => {
                        self.results.push((trial, score));
                        self.editor = None;
                    }
                    Err(error) => {
                        self.error = Some(format!("Could not submit the trial · {error}"))
                    }
                }
            }
        } else {
            egui::CentralPanel::default().show(ctx, |ui| {
                if self.session.is_some() {
                    self.between_trials(ui);
                } else {
                    self.setup(ui);
                }
            });
        }
        close
    }

    fn show_remix(&mut self, ctx: &egui::Context, stage: Stage) {
        if stage == Stage::Complete {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.heading("Remix complete");
                if let Some(score) = self.remix_score {
                    ui.label(format!(
                        "Targets {}/{}    Preserved contexts {}/{}",
                        score.target_matches,
                        score.target_total,
                        score.control_matches,
                        score.control_total
                    ));
                    ui.label(format!(
                        "Unseen {}/{}",
                        score.unseen_score.correct, score.unseen_score.total
                    ));
                }
                ui.label("The edited model and results are in the selected folder.");
            });
            return;
        }
        let mut submitted = false;
        let (_, view, plan, _) = self
            .session
            .as_ref()
            .and_then(Session::remix)
            .expect("remix");
        egui::TopBottomPanel::top("remix stage").show(ctx, |ui| {
            ui.heading(match stage {
                Stage::Comprehension => "1 of 3 · Read-only comprehension",
                Stage::Prediction => "2 of 3 · Predict the consequences",
                Stage::Execution => "3 of 3 · Edit the model",
                Stage::Complete => unreachable!(),
            });
            ui.label(view.label());
            if stage == Stage::Comprehension {
                ui.label("Inspect the layers and visible probes. Predict the expert and next symbol for the locked contexts.");
            } else {
                ui.label(plan.instructions());
            }
            if stage == Stage::Execution {
                submitted = ui.add_enabled(self.error.is_none(), egui::Button::new("Submit remix")).clicked();
            }
        });
        if stage != Stage::Execution {
            let contexts: Vec<_> = if stage == Stage::Comprehension {
                plan.diagnostic().into_iter().collect()
            } else {
                plan.checks().into_iter().collect()
            };
            egui::SidePanel::left("locked contexts")
                .default_width(218.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        submitted =
                            answer_panel(ui, &contexts, &mut self.guesses, self.error.is_none());
                    });
                });
        }
        if let Some(editor) = &mut self.editor {
            editor.show(ctx);
        }
        self.flush();
        if !submitted || self.error.is_some() {
            return;
        }
        let session = self.session.as_mut().expect("remix");
        let editor = self.editor.as_mut().expect("remix editor");
        let result = match stage {
            Stage::Comprehension => session
                .submit_comprehension(answers(&self.guesses))
                .map(|_| ()),
            Stage::Prediction => session
                .submit_prediction(answers(&self.guesses))
                .map(|_| editor.unlock()),
            Stage::Execution => session.submit_remix(&editor.document).map(|score| {
                self.remix_score = Some(score);
            }),
            Stage::Complete => unreachable!(),
        };
        match result {
            Ok(()) => {
                self.guesses.clear();
                if stage == Stage::Execution {
                    self.editor = None;
                }
            }
            Err(error) => self.error = Some(format!("Could not submit the remix stage · {error}")),
        }
    }

    fn setup(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.remix_mode, false, "Authoring");
            ui.selectable_value(&mut self.remix_mode, true, "Blind remix");
        });
        ui.separator();
        if self.remix_mode {
            self.remix_setup(ui);
            return;
        }
        ui.heading("Compare editing views");
        ui.label("Build four models from blank weights. Each view gets one structured task and one interleaved task.");
        ui.add_space(8.0);
        ui.label("Router reads the previous symbol and chooses A or B.");
        ui.label("Input reads the last symbol and activates hidden units. Positive weights pass through ReLU.");
        ui.label("Output reads the hidden activations and scores the next symbol. Each expert needs both an input and an output path.");
        ui.add_space(8.0);
        egui::ComboBox::from_label("Trial order")
            .selected_text(self.order.label())
            .show_ui(ui, |ui| {
                for order in Order::ALL {
                    ui.selectable_value(&mut self.order, order, order.label());
                }
            });
        ui.add_space(8.0);
        ui.label("The local log records editing actions, elapsed time, and scores. It excludes prompt text, generated text, and names.");
        if ui.button("Choose folder and start").clicked()
            && let Some(directory) = rfd::FileDialog::new().pick_folder()
        {
            match Session::start(&directory, self.order) {
                Ok(session) => {
                    self.session = Some(session);
                    self.error = None;
                }
                Err(error) => {
                    self.error = Some(format!("Could not create the study log · {error}"))
                }
            }
        }
    }

    fn remix_setup(&mut self, ui: &mut egui::Ui) {
        ui.heading("Remix an anonymous model");
        ui.label("Load an author artifact and choose the editing view and remix rule. Editing unlocks after both prediction stages.");
        if ui.button("Open author artifact").clicked()
            && let Some(source) = rfd::FileDialog::new()
                .add_filter("Author model", &["paintmodel"])
                .pick_file()
        {
            self.source = Some(source);
        }
        if let Some(source) = &self.source {
            ui.label(source.file_name().unwrap_or_default().to_string_lossy());
        }
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.view, View::Canvas, View::Canvas.label());
            ui.selectable_value(&mut self.view, View::Table, View::Table.label());
        });
        egui::ComboBox::from_label("Remix rule")
            .selected_text(self.spec.label())
            .show_ui(ui, |ui| {
                for spec in RemixSpec::ALL {
                    ui.selectable_value(&mut self.spec, spec, spec.label());
                }
            });
        if ui
            .add_enabled(
                self.source.is_some(),
                egui::Button::new("Choose folder and start"),
            )
            .clicked()
            && let (Some(source), Some(directory)) =
                (&self.source, rfd::FileDialog::new().pick_folder())
        {
            match Session::start_remix(&directory, source, self.view, self.spec) {
                Ok(session) => {
                    let (_, view, _, document) = session.remix().expect("remix session");
                    self.editor = Some(NeuralEditor::for_study(document.clone(), view, true));
                    self.session = Some(session);
                    self.error = None;
                }
                Err(error) => self.error = Some(format!("Could not start the remix · {error}")),
            }
        }
    }

    fn between_trials(&mut self, ui: &mut egui::Ui) {
        let session = self.session.as_mut().expect("session");
        let Some(trial) = session.next_trial() else {
            ui.heading("Session complete");
            ui.label("All four trials were recorded.");
            egui::Grid::new("study results")
                .striped(true)
                .show(ui, |ui| {
                    for title in ["Trial", "View", "Task", "Visible", "Unseen"] {
                        ui.strong(title);
                    }
                    ui.end_row();
                    for (trial, score) in &self.results {
                        ui.label(trial.number.to_string());
                        ui.label(trial.view.label());
                        ui.label(format!("{:?}", trial.task));
                        ui.label(format!(
                            "{}/{}",
                            score.visible_score.correct, score.visible_score.total
                        ));
                        ui.label(format!(
                            "{}/{}",
                            score.unseen_score.correct, score.unseen_score.total
                        ));
                        ui.end_row();
                    }
                });
            return;
        };
        if trial.number > 1 {
            ui.label("Trial recorded.");
        }
        ui.heading(format!("Trial {} of 4", trial.number));
        ui.label(trial.view.label());
        if ui.button("Start trial").clicked() {
            match session.begin_trial() {
                Ok(trial) => {
                    self.editor = Some(NeuralEditor::for_study(
                        Document::blank(),
                        trial.view,
                        false,
                    ));
                    self.error = None;
                }
                Err(error) => self.error = Some(format!("Could not start the trial · {error}")),
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Guess {
    expert: Option<char>,
    next: Option<char>,
}

fn answers<const N: usize>(guesses: &[Guess]) -> [Answer; N] {
    std::array::from_fn(|i| Answer {
        expert: guesses[i].expert.expect("complete answer"),
        next: guesses[i].next.expect("complete answer"),
    })
}

fn answer_panel(
    ui: &mut egui::Ui,
    contexts: &[Context],
    guesses: &mut Vec<Guess>,
    enabled: bool,
) -> bool {
    guesses.resize(contexts.len(), Guess::default());
    ui.heading("Locked contexts");
    ui.label("Submit every prediction to continue.");
    egui::Grid::new("remix predictions")
        .striped(true)
        .show(ui, |ui| {
            for (slot, (context, guess)) in contexts.iter().zip(guesses.iter_mut()).enumerate() {
                ui.monospace(context.text());
                egui::ComboBox::from_id_salt(("expert", slot))
                    .width(68.0)
                    .selected_text(
                        guess
                            .expert
                            .map_or_else(|| "Expert".into(), |v| v.to_string()),
                    )
                    .show_ui(ui, |ui| {
                        for value in ['A', 'B'] {
                            ui.selectable_value(&mut guess.expert, Some(value), value.to_string());
                        }
                    });
                egui::ComboBox::from_id_salt(("symbol", slot))
                    .width(62.0)
                    .selected_text(guess.next.map_or_else(|| "Next".into(), |v| v.to_string()))
                    .show_ui(ui, |ui| {
                        for value in ALPHABET.chars() {
                            ui.selectable_value(&mut guess.next, Some(value), value.to_string());
                        }
                    });
                ui.end_row();
            }
        });
    ui.add_enabled(
        enabled
            && guesses
                .iter()
                .all(|guess| guess.expert.is_some() && guess.next.is_some()),
        egui::Button::new("Submit predictions"),
    )
    .clicked()
}
