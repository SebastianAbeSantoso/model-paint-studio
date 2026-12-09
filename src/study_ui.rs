use crate::neural_ui::NeuralEditor;
use eframe::egui;
use model_paint_studio::{
    neural::Document,
    study::{Order, Score, Session, Trial},
};

#[derive(Default)]
pub struct Study {
    order: Order,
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
        if let Some(trial) = self.session.as_ref().and_then(Session::active_trial) {
            let mut submit = false;
            egui::TopBottomPanel::top("study task").show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("Trial {} of 4", trial.number));
                    ui.separator();
                    ui.label(trial.view.label());
                    ui.separator();
                    ui.heading(trial.task.title());
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(trial.task.instructions());
                    submit = ui
                        .add_enabled(self.error.is_none(), egui::Button::new("Submit trial"))
                        .clicked();
                });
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

    fn setup(&mut self, ui: &mut egui::Ui) {
        ui.heading("Compare editing views");
        ui.label("Complete the same two tasks in each view. Every trial starts from the original five-layer example.");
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

    fn between_trials(&mut self, ui: &mut egui::Ui) {
        let session = self.session.as_mut().expect("session");
        let Some(trial) = session.next_trial() else {
            ui.heading("Session complete");
            ui.label("All four trials were recorded.");
            egui::Grid::new("study results")
                .striped(true)
                .show(ui, |ui| {
                    for title in ["Trial", "View", "Task", "Targets", "Controls"] {
                        ui.strong(title);
                    }
                    ui.end_row();
                    for (trial, score) in &self.results {
                        ui.label(trial.number.to_string());
                        ui.label(trial.view.label());
                        ui.label(trial.task.title());
                        ui.label(format!("{}/{}", score.target_matches, score.target_total));
                        ui.label(format!("{}/{}", score.control_matches, score.control_total));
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
                    self.editor = Some(NeuralEditor::for_trial(Document::example(), trial));
                    self.error = None;
                }
                Err(error) => self.error = Some(format!("Could not start the trial · {error}")),
            }
        }
    }
}
