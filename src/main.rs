#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod edit_history;
mod moe_ui;
mod neural_ui;
mod study_ui;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, StrokeKind, Vec2};
use model_paint_studio::{
    moe::{self, PaintModel},
    neural::Document,
    project::{Edit, HEADS, Project, STEPS, Stroke},
    worker::{Pairs, Worker},
};
use moe_ui::MoeEditor;
use neural_ui::NeuralEditor;
use std::{
    path::PathBuf,
    sync::mpsc::{self, Receiver, Sender},
    thread,
};
use study_ui::Study;

const MINT: Color32 = Color32::from_rgb(125, 221, 195);
type Request = (u64, [String; 2], Vec<u8>);
type Reply = (u64, Result<Pairs, String>);

struct Studio {
    project: Project,
    neural: Option<NeuralEditor>,
    moe: Option<MoeEditor>,
    study: Option<Study>,
    path: Option<PathBuf>,
    dirty: bool,
    strength: u8,
    drag: Option<Stroke>,
    step: Option<usize>,
    request: Sender<Request>,
    reply: Receiver<Reply>,
    generation: u64,
    outputs: Option<Pairs>,
    status: String,
    allow_close: bool,
}

impl Studio {
    fn new(ctx: egui::Context, path: Option<PathBuf>) -> Self {
        let (tx, rx) = mpsc::channel::<Request>();
        let (rtx, rrx) = mpsc::channel();
        thread::spawn(move || {
            let mut worker = None;
            while let Ok(mut req) = rx.recv() {
                while let Ok(newer) = rx.try_recv() {
                    req = newer;
                }
                let result = (|| {
                    if worker.is_none() {
                        worker = Some(Worker::start()?);
                    }
                    worker.as_mut().unwrap().compare(&req.1, &req.2)
                })();
                if result.is_err() {
                    worker = None;
                }
                if rtx.send((req.0, result)).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
        });
        let mut s = Self {
            project: Project::default(),
            neural: Some(NeuralEditor::new(Document::example())),
            moe: None,
            study: None,
            path: None,
            dirty: false,
            strength: 80,
            drag: None,
            step: None,
            request: tx,
            reply: rrx,
            generation: 0,
            outputs: None,
            status: "Local neural inference · 420 weights · 2 experts".into(),
            allow_close: false,
        };
        if let Some(p) = path {
            s.open(p);
        }
        s
    }
    fn refresh(&mut self) {
        self.generation += 1;
        self.outputs = None;
        if let Err(e) = self.project.check_prompts() {
            self.status = e;
            return;
        }
        let request = (
            self.generation,
            self.project.prompts.clone(),
            self.project.scene().mask(),
        );
        self.status = if self.request.send(request).is_ok() {
            "Generating continuations…"
        } else {
            "Inference worker stopped"
        }
        .into();
    }
    fn edit(&mut self, e: Edit) {
        match self.project.edit(e) {
            Ok(()) => {
                self.dirty = true;
                self.refresh();
            }
            Err(msg) => self.status = msg,
        }
    }
    fn undo(&mut self) {
        if let Some(moe) = &mut self.moe {
            self.dirty |= moe.undo();
            return;
        }
        if let Some(neural) = &mut self.neural {
            if neural.can_undo() {
                neural.undo();
                self.dirty = true;
            }
            return;
        }
        if self.project.can_undo() {
            self.project.undo();
            self.dirty = true;
            self.refresh();
        }
    }
    fn redo(&mut self) {
        if let Some(moe) = &mut self.moe {
            self.dirty |= moe.redo();
            return;
        }
        if let Some(neural) = &mut self.neural {
            if neural.can_redo() {
                neural.redo();
                self.dirty = true;
            }
            return;
        }
        if self.project.can_redo() {
            self.project.redo();
            self.dirty = true;
            self.refresh();
        }
    }
    fn save(&mut self, choose: bool) -> bool {
        let existing = if choose { None } else { self.path.clone() };
        let (extension, default_name) = if self.moe.is_some() {
            ("paintmodel", "Tiny-Gemma.paintmodel")
        } else if self.neural.is_some() {
            ("paintmodel", "Neural.paintmodel")
        } else {
            ("mps", "attention.mps")
        };
        let Some(mut p) = existing.or_else(|| {
            rfd::FileDialog::new()
                .add_filter("Model Paint project", &[extension])
                .set_file_name(default_name)
                .save_file()
        }) else {
            return false;
        };
        if extension == "paintmodel" && p.extension().is_none() {
            p.set_extension(extension);
        }
        if extension == "paintmodel"
            && !p
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
        {
            self.status = format!("Use the .{extension} file extension for this project.");
            return false;
        }
        let result = match (&self.moe, &self.neural) {
            (Some(moe), _) => moe.save(&p),
            (_, Some(neural)) => neural.document.save(&p),
            _ => self.project.save(&p),
        };
        match result {
            Ok(()) => {
                self.path = Some(p);
                self.dirty = false;
                if extension == "paintmodel" {
                    self.status = "Project saved.".into();
                }
                true
            }
            Err(e) => {
                self.status = e;
                false
            }
        }
    }
    fn may_leave(&mut self) -> bool {
        if !self.dirty {
            return true;
        }
        match rfd::MessageDialog::new()
            .set_title("Model Paint Studio")
            .set_description("Save your changes?")
            .set_buttons(rfd::MessageButtons::YesNoCancel)
            .show()
        {
            rfd::MessageDialogResult::Yes => self.save(false),
            rfd::MessageDialogResult::No => true,
            _ => false,
        }
    }
    fn open(&mut self, p: PathBuf) {
        if p.extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("paintmodel"))
        {
            match PaintModel::open(&p) {
                Ok(PaintModel::Neural(document)) => self.open_neural(document, Some(p)),
                Ok(PaintModel::Moe(document)) => self.open_moe(document, Some(p)),
                Err(error) => self.status = format!("Open failed · {error}"),
            }
            return;
        }
        match Project::open(&p) {
            Ok(project) => {
                self.project = project;
                self.neural = None;
                self.moe = None;
                self.path = Some(p);
                self.dirty = false;
                self.drag = None;
                self.step = None;
                self.refresh();
            }
            Err(e) => self.status = format!("Open failed: {e}"),
        }
    }
    fn open_neural(&mut self, document: Document, path: Option<PathBuf>) {
        self.neural = Some(NeuralEditor::new(document));
        self.moe = None;
        self.path = path;
        self.dirty = false;
        self.drag = None;
        self.generation += 1;
        self.outputs = None;
        self.status = "Local neural inference · 420 weights · 2 experts".into();
    }

    fn open_moe(&mut self, document: moe::Document, path: Option<PathBuf>) {
        self.moe = Some(MoeEditor::new(document));
        self.neural = None;
        self.path = path;
        self.dirty = false;
        self.drag = None;
        self.generation += 1;
        self.outputs = None;
        self.status = "Tiny Gemma MoE · Embedded tensors · Local Python inference".into();
    }

    fn pick(&mut self) {
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("Model Paint projects", &["mps", "paintmodel"])
            .pick_file()
        {
            if self.may_leave() {
                self.open(p);
            }
        }
    }
    fn canvas(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Attention canvas");
            ui.separator();
            ui.label("Block 5");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add(
                    egui::Slider::new(&mut self.strength, 0..=100)
                        .suffix("%")
                        .text("Strength"),
                );
            });
        });
        ui.label("Drag across a head to paint a fade. Click a cell for a constant edit.");
        let (box_rect, response) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), 162.),
            Sense::click_and_drag(),
        );
        let grid = Rect::from_min_max(
            box_rect.min + Vec2::new(62., 23.),
            box_rect.max - Vec2::new(2., 3.),
        );
        let cell = Vec2::new(grid.width() / STEPS as f32, grid.height() / HEADS as f32);
        let locate = |p: Pos2| -> (usize, usize) {
            (
                (((p.y - grid.top()) / cell.y).floor() as isize).clamp(0, HEADS as isize - 1)
                    as usize,
                (((p.x - grid.left()) / cell.x).floor() as isize).clamp(0, STEPS as isize - 1)
                    as usize,
            )
        };
        let (pressed, released, pos) = ui.input(|i| {
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_released(),
                i.pointer.interact_pos(),
            )
        });
        if pressed && response.hovered() {
            if let Some(p) = pos.filter(|p| grid.contains(*p)) {
                let (head, start) = locate(p);
                self.drag = Some(Stroke {
                    head,
                    start,
                    end: start,
                    strength: (self.strength as f32 * 2.55).round() as u8,
                });
            }
        }
        if let (Some(stroke), Some(p)) = (&mut self.drag, pos) {
            stroke.end = locate(p).1;
        }
        if released {
            if let Some(stroke) = self.drag.take() {
                self.edit(Edit::Paint(stroke));
            }
        }
        if ui.input(|i| !i.pointer.primary_down()) {
            self.drag = None;
        }
        let mut scene = self.project.scene();
        if let Some(s) = &self.drag {
            scene.layers.push(model_paint_studio::project::Layer {
                stroke: s.clone(),
                enabled: true,
                opacity: 255,
            });
        }
        let mask = scene.mask();
        let painter = ui.painter();
        for step in 0..STEPS {
            let x = grid.left() + cell.x * (step as f32 + 0.5);
            painter.text(
                Pos2::new(x, box_rect.top() + 10.),
                Align2::CENTER_CENTER,
                (step + 1).to_string(),
                FontId::monospace(11.),
                Color32::LIGHT_GRAY,
            );
        }
        for head in 0..HEADS {
            painter.text(
                Pos2::new(box_rect.left(), grid.top() + cell.y * (head as f32 + 0.5)),
                Align2::LEFT_CENTER,
                format!("Head {head}"),
                FontId::proportional(13.),
                Color32::WHITE,
            );
            for step in 0..STEPS {
                let m = mask[head * STEPS + step] as f32 / 255.;
                let top = grid.min + Vec2::new(step as f32 * cell.x, head as f32 * cell.y);
                let rect = Rect::from_min_size(top, cell).shrink(1.5);
                let color = Color32::from_rgb(
                    (39. + 88. * m) as u8,
                    (51. + 167. * m) as u8,
                    (60. + 129. * m) as u8,
                );
                painter.rect_filled(rect, 3., color);
                if self.step == Some(step) {
                    painter.rect_stroke(rect, 3., (1.5, Color32::WHITE), StrokeKind::Inside);
                }
                if m > 0. {
                    painter.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        format!("{:.0}%", 100. * m),
                        FontId::monospace(11.),
                        if m > 0.45 {
                            Color32::BLACK
                        } else {
                            Color32::WHITE
                        },
                    );
                }
            }
        }
        if let Some(p) = response.hover_pos().filter(|p| grid.contains(*p)) {
            let (h, s) = locate(p);
            response.on_hover_text(format!(
                "Head {h} · prediction {} · {:.1}% attenuation",
                s + 1,
                mask[h * STEPS + s] as f32 / 2.55
            ));
        }
        if ui.button("Paint head 2 sample fade").clicked() {
            self.edit(Edit::Paint(Stroke {
                head: 2,
                start: 0,
                end: 11,
                strength: 204,
            }));
        }
    }
    fn layers(&mut self, ui: &mut egui::Ui) {
        let scene = self.project.scene();
        ui.heading("Layers");
        if scene.layers.is_empty() {
            ui.label("Paint a stroke to add a layer.");
        }
        for (index, layer) in scene.layers.iter().enumerate().rev() {
            ui.group(|ui| {
                let mut enabled = layer.enabled;
                if ui
                    .checkbox(
                        &mut enabled,
                        format!(
                            "Head {} · steps {}–{}",
                            layer.stroke.head,
                            layer.stroke.start + 1,
                            layer.stroke.end + 1
                        ),
                    )
                    .changed()
                {
                    self.edit(Edit::Enable {
                        layer: index,
                        value: enabled,
                    });
                }
                let mut opacity = (layer.opacity as f32 / 2.55).round() as u8;
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::DragValue::new(&mut opacity)
                                .range(0..=100)
                                .suffix("%")
                                .prefix("Opacity "),
                        )
                        .changed()
                    {
                        self.edit(Edit::Opacity {
                            layer: index,
                            value: (opacity as f32 * 2.55).round() as u8,
                        });
                    }
                    if ui
                        .selectable_label(scene.solo == Some(index), "Solo")
                        .clicked()
                    {
                        self.edit(Edit::Solo(if scene.solo == Some(index) {
                            None
                        } else {
                            Some(index)
                        }));
                    }
                });
            });
        }
    }
    fn previews(&mut self, ui: &mut egui::Ui) {
        ui.heading("Text preview");
        for i in 0..2 {
            ui.add_space(6.);
            ui.label(if i == 0 {
                "Target prompt"
            } else {
                "Control prompt"
            });
            let input = ui.add(
                egui::TextEdit::singleline(&mut self.project.prompts[i])
                    .char_limit(400)
                    .desired_width(f32::INFINITY),
            );
            if input.changed() {
                self.dirty = true;
                self.generation += 1;
                self.outputs = None;
                self.status = "Prompt edited · refresh preview".into();
            }
            if input.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                self.refresh();
            }
            ui.columns(2, |columns| {
                for (i_col, col) in columns.iter_mut().enumerate() {
                    col.label(
                        RichText::new(if i_col == 0 { "Before" } else { "After" }).color(MINT),
                    );
                    if let Some(results) = &self.outputs {
                        let pair = &results[i];
                        let seq = if i_col == 0 {
                            &pair.before
                        } else {
                            &pair.after
                        };
                        let other = if i_col == 0 {
                            &pair.after
                        } else {
                            &pair.before
                        };
                        if seq.tokens.is_empty() {
                            col.weak("End of text");
                        } else {
                            col.label(&seq.text);
                        }
                        col.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 1.;
                            for (s, (id, piece)) in seq.tokens.iter().zip(&seq.pieces).enumerate() {
                                let color = if other.tokens.get(s) == Some(id) {
                                    Color32::LIGHT_GRAY
                                } else {
                                    Color32::from_rgb(253, 202, 130)
                                };
                                let label = if piece.is_empty() {
                                    "·".into()
                                } else {
                                    piece.replace('\n', "\\n")
                                };
                                if ui
                                    .selectable_label(
                                        self.step == Some(s),
                                        RichText::new(label).color(color),
                                    )
                                    .on_hover_text(format!("Step {} · token {id}", s + 1))
                                    .clicked()
                                {
                                    self.step = Some(s);
                                }
                            }
                        });
                    } else {
                        col.weak("—");
                    }
                }
            });
        }
    }
}

impl eframe::App for Studio {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(study) = &mut self.study {
            if ctx.input(|i| i.viewport().close_requested()) {
                if study.close() {
                    self.study = None;
                    if self.may_leave() {
                        self.allow_close = true;
                    } else {
                        ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                    }
                } else {
                    ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                }
                return;
            }
            if !ctx.wants_keyboard_input() {
                if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Z)) {
                    study.undo();
                }
                if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Y)) {
                    study.redo();
                }
            }
            if study.show(ctx) && study.close() {
                self.study = None;
            }
            return;
        }
        while let Ok((id, result)) = self.reply.try_recv() {
            if id == self.generation {
                match result {
                    Ok(p) => {
                        self.outputs = Some(p);
                        self.status =
                            "Preview ready · select a token to locate its generation step".into();
                    }
                    Err(e) => self.status = e,
                }
            }
        }
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close {
            if self.may_leave() {
                self.allow_close = true;
            } else {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            }
        }
        for (key, action) in [
            (egui::Key::S, 0),
            (egui::Key::O, 1),
            (egui::Key::Z, 2),
            (egui::Key::Y, 3),
        ] {
            if ctx.wants_keyboard_input() && matches!(action, 2 | 3) {
                continue;
            }
            if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, key)) {
                match action {
                    0 => {
                        self.save(false);
                    }
                    1 => self.pick(),
                    2 => self.undo(),
                    _ => self.redo(),
                }
            }
        }
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Model Paint");
                ui.separator();
                ui.menu_button("New", |ui| {
                    if ui.button("Attention project").clicked() {
                        ui.close_menu();
                        if self.may_leave() {
                            self.neural = None;
                            self.moe = None;
                            self.project = Project::default();
                            self.path = None;
                            self.dirty = false;
                            self.drag = None;
                            self.step = None;
                            self.refresh();
                        }
                    }
                    if ui.button("Blank neural project").clicked() {
                        ui.close_menu();
                        if self.may_leave() {
                            self.open_neural(Document::blank(), None);
                        }
                    }
                    if ui.button("Neural example").clicked() {
                        ui.close_menu();
                        if self.may_leave() {
                            self.open_neural(Document::example(), None);
                        }
                    }
                    if ui.button("Tiny Gemma example").clicked() {
                        ui.close_menu();
                        if self.may_leave() {
                            match moe::Document::example() {
                                Ok(document) => self.open_moe(document, None),
                                Err(error) => self.status = error,
                            }
                        }
                    }
                });
                if ui.button("Open").clicked() {
                    self.pick();
                }
                if ui.button("Save").clicked() {
                    self.save(false);
                }
                if ui.button("Save as").clicked() {
                    self.save(true);
                }
                if self.neural.is_some() && ui.button("Study").clicked() {
                    self.study = Some(Study::default());
                }
                ui.separator();
                let (can_undo, can_redo) = match (&self.moe, &self.neural) {
                    (Some(moe), _) => (moe.can_undo(), moe.can_redo()),
                    (_, Some(neural)) => (neural.can_undo(), neural.can_redo()),
                    _ => (self.project.can_undo(), self.project.can_redo()),
                };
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
                ui.label(if self.moe.is_some() {
                    "Tiny Gemma"
                } else if self.neural.is_some() {
                    "Neural"
                } else {
                    "Attention"
                });
                let name = self
                    .path
                    .as_deref()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .unwrap_or("Untitled");
                ui.label(format!("{}{}", name, if self.dirty { " *" } else { "" }));
            })
        });
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| ui.label(&self.status));
        if let Some(moe) = &mut self.moe {
            egui::SidePanel::right("moe layers")
                .default_width(225.0)
                .show(ctx, |ui| {
                    self.dirty |= moe.layers(ui);
                });
            egui::CentralPanel::default().show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.dirty |= moe.canvas(ui);
                    ui.add_space(8.0);
                    ui.separator();
                    moe.preview(ui);
                });
            });
            return;
        }
        if let Some(neural) = &mut self.neural {
            self.dirty |= neural.show(ctx);
            return;
        }
        egui::SidePanel::right("layer stack")
            .default_width(225.)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.layers(ui))
            });
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.canvas(ui);
                ui.add_space(12.);
                ui.separator();
                self.previews(ui);
                ui.add_space(8.);
                if ui.button("Refresh preview").clicked() {
                    self.refresh();
                }
            })
        });
    }
}

fn main() -> eframe::Result {
    let path = std::env::args_os().nth(1).map(PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1100., 610.])
            .with_min_inner_size([800., 500.]),
        ..Default::default()
    };
    eframe::run_native(
        "Model Paint Studio",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(Studio::new(cc.egui_ctx.clone(), path)))
        }),
    )
}
