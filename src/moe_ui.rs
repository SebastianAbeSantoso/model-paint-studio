use crate::{
    MINT,
    edit_history::{History, record_slider_change},
};
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Sense, StrokeKind, TextureHandle, Vec2};
use model_paint_studio::{
    moe::{Document, HEIGHT, PROMPT, WIDTH},
    worker::{Continuation, Worker},
};
use std::{
    path::Path,
    sync::mpsc::{self, Receiver, Sender},
    thread,
};

type Cell = (usize, usize);
type Request = (u64, Document, String, usize);
type Reply = (u64, Result<Continuation, String>);

pub struct MoeEditor {
    pub document: Document,
    history: History<Document>,
    layer: usize,
    opacity_recorded: bool,
    brush: u8,
    drag_start: Option<Cell>,
    texture: Option<TextureHandle>,
    prompt: String,
    steps: usize,
    preview: Option<Result<Continuation, String>>,
    running: bool,
    revision: u64,
    worker: Option<(Sender<Request>, Receiver<Reply>)>,
}

impl MoeEditor {
    pub fn new(document: Document) -> Self {
        Self {
            document,
            history: History::default(),
            layer: 0,
            opacity_recorded: false,
            brush: 191,
            drag_start: None,
            texture: None,
            prompt: PROMPT.into(),
            steps: 10,
            preview: None,
            running: false,
            revision: 0,
            worker: None,
        }
    }

    pub fn can_undo(&self) -> bool {
        self.history.can_undo()
    }

    pub fn can_redo(&self) -> bool {
        self.history.can_redo()
    }

    pub fn undo(&mut self) -> bool {
        let changed = self.history.undo(&mut self.document);
        if changed {
            self.edited();
        }
        changed
    }

    pub fn redo(&mut self) -> bool {
        let changed = self.history.redo(&mut self.document);
        if changed {
            self.edited();
        }
        changed
    }

    fn edited(&mut self) {
        self.texture = None;
        self.invalidate();
    }

    fn invalidate(&mut self) {
        self.revision += 1;
        self.preview = None;
    }

    pub fn layers(&mut self, ui: &mut egui::Ui) -> bool {
        ui.heading("Attenuation masks");
        ui.label("Block 5 · Expert 0 · Down projection");
        ui.separator();
        for (index, layer) in self.document.layers.iter().enumerate() {
            let title = if layer.enabled {
                layer.name().to_owned()
            } else {
                format!("{} · disabled", layer.name())
            };
            if ui.selectable_label(self.layer == index, title).clicked() && self.layer != index {
                self.layer = index;
                self.opacity_recorded = false;
                self.drag_start = None;
                self.texture = None;
            }
        }
        ui.separator();
        let layer = &self.document.layers[self.layer];
        let (mut enabled, mut opacity) = (layer.enabled, layer.opacity);
        let toggle = ui.checkbox(&mut enabled, "Layer enabled").changed();
        let slider = ui.add(egui::Slider::new(&mut opacity, 0..=255).text("Opacity"));
        let record = record_slider_change(ui, &slider, &mut self.opacity_recorded);
        if toggle || record {
            self.history.record(self.document.clone());
        }
        let mut changed = toggle || slider.changed();
        if changed {
            let layer = &mut self.document.layers[self.layer];
            layer.enabled = enabled;
            layer.opacity = opacity;
            self.invalidate();
        }
        ui.add_space(8.0);
        if ui.button("Import mask PNG").clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("Mask PNG", &["png"])
                .pick_file()
        {
            let before = self.document.clone();
            match self.document.import_mask(self.layer, &path) {
                Ok(()) if self.document.layers != before.layers => {
                    self.history.record(before);
                    self.edited();
                    changed = true;
                }
                Ok(()) => {}
                Err(error) => {
                    self.preview = Some(Err(error));
                }
            }
        }
        if ui.button("Export mask PNG").clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("Mask PNG", &["png"])
                .set_file_name("mask.png")
                .save_file()
            && let Err(error) = self.document.export_mask(self.layer, &path)
        {
            self.preview = Some(Err(error));
        }
        changed
    }

    pub fn canvas(&mut self, ui: &mut egui::Ui) -> bool {
        ui.heading(self.document.layers[self.layer].name());
        ui.horizontal(|ui| {
            ui.label("Brush");
            ui.add(egui::DragValue::new(&mut self.brush).range(0..=255));
            if ui.button("Erase").clicked() {
                self.brush = 0;
            }
            if ui.button("191 · 75%").clicked() {
                self.brush = 191;
            }
        });
        let scale = (ui.available_width() / WIDTH as f32)
            .floor()
            .clamp(1.0, 3.0);
        let (rect, response) = ui.allocate_exact_size(
            Vec2::new(WIDTH as f32, HEIGHT as f32) * scale,
            Sense::click_and_drag(),
        );
        let cell_at = |point: Pos2| {
            let offset = (point - rect.min) / scale;
            (
                (offset.x as usize).min(WIDTH - 1),
                (offset.y as usize).min(HEIGHT - 1),
            )
        };
        let cell_rect = |(x, y): Cell| {
            Rect::from_min_size(
                rect.min + Vec2::new(x as f32, y as f32) * scale,
                Vec2::splat(scale),
            )
        };
        let texture = self.texture.get_or_insert_with(|| {
            let bytes = self.document.layers[self.layer].pixels();
            ui.ctx().load_texture(
                "active-mask",
                ColorImage::from_gray([WIDTH, HEIGHT], bytes),
                egui::TextureOptions::NEAREST,
            )
        });
        let painter = ui.painter();
        painter.image(
            texture.id(),
            rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        painter.rect_stroke(
            rect,
            0.0,
            (1.0, ui.visuals().widgets.noninteractive.bg_stroke.color),
            StrokeKind::Outside,
        );
        let (pointer, pressed, released, down) = ui.input(|i| {
            (
                i.pointer.interact_pos(),
                i.pointer.primary_pressed(),
                i.pointer.primary_released(),
                i.pointer.primary_down(),
            )
        });
        let hovered = pointer
            .filter(|p| rect.contains(*p) && response.contains_pointer())
            .map(cell_at);
        if pressed {
            self.drag_start = hovered;
        }
        let selection = self.drag_start.zip(pointer.map(cell_at));
        if let Some((a, b)) = selection {
            let selected = cell_rect(a).union(cell_rect(b));
            painter.rect_filled(selected, 0.0, Color32::from_gray(self.brush));
            painter.rect_stroke(selected, 0.0, (1.0, MINT), StrokeKind::Inside);
        } else if let Some(cell) = hovered {
            painter.rect_stroke(cell_rect(cell), 0.0, (1.0, MINT), StrokeKind::Outside);
        }
        ui.label(match hovered {
            Some((x, y)) => {
                let (index, gain) = self.document.pixel_info(x, y);
                format!(
                    "x {x}  y {y}   ·   Mask {}   ·   Weight [{}, {}] × {gain:.3}",
                    self.document.layers[self.layer].pixel(x, y),
                    index / WIDTH,
                    index % WIDTH
                )
            }
            None => {
                "192 × 128 · Click a pixel or drag a rectangle. Black leaves weights intact.".into()
            }
        });
        if !down || released {
            self.drag_start = None;
        }
        if released && let Some((from, to)) = selection {
            let before = self.document.clone();
            self.document.layers[self.layer].paint(from, to, self.brush);
            if self.document.layers != before.layers {
                self.history.record(before);
                self.edited();
                return true;
            }
        }
        false
    }

    fn run(&mut self, ctx: &egui::Context) {
        let (send, _) = self.worker.get_or_insert_with(|| start_worker(ctx.clone()));
        self.revision += 1;
        self.preview = None;
        self.running = send
            .send((
                self.revision,
                self.document.clone(),
                self.prompt.clone(),
                self.steps,
            ))
            .is_ok();
        if !self.running {
            self.worker = None;
            self.preview = Some(Err(
                "Tiny Gemma worker stopped. Run again to restart it.".into()
            ));
        }
    }

    pub fn preview(&mut self, ui: &mut egui::Ui) {
        if let Some((_, replies)) = &self.worker
            && let Ok((revision, result)) = replies.try_recv()
        {
            self.running = false;
            if revision == self.revision {
                self.preview = Some(result);
            }
        }
        ui.heading("Inference");
        let prompt = ui.add(
            egui::TextEdit::singleline(&mut self.prompt)
                .char_limit(400)
                .desired_width(560.0)
                .hint_text("Enter a text prompt"),
        );
        ui.horizontal(|ui| {
            let steps = ui.add(
                egui::DragValue::new(&mut self.steps)
                    .range(1..=64)
                    .suffix(" steps"),
            );
            if prompt.changed() || steps.changed() {
                self.invalidate();
            }
            if ui
                .add_enabled(!self.running, egui::Button::new("Run"))
                .clicked()
                || (!self.running
                    && prompt.lost_focus()
                    && ui.input(|i| i.key_pressed(egui::Key::Enter)))
            {
                self.run(ui.ctx());
            }
            if self.running {
                ui.spinner();
                ui.label("Generating locally…");
            }
        });
        match &self.preview {
            Some(Ok(output)) => {
                ui.label(
                    egui::RichText::new(if output.text.is_empty() {
                        "End of sequence"
                    } else {
                        &output.text
                    })
                    .color(MINT),
                );
                ui.collapsing("Generated token IDs", |ui| {
                    ui.monospace(format!("{:?}", output.tokens));
                });
            }
            Some(Err(error)) => {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
            None if !self.running => {
                ui.weak("Run to preview the current masks.");
            }
            None => {}
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        self.document.save(path)
    }
}

fn start_worker(ctx: egui::Context) -> (Sender<Request>, Receiver<Reply>) {
    let (send, receive) = mpsc::channel::<Request>();
    let (reply, results) = mpsc::channel();
    thread::spawn(move || {
        let mut worker = None;
        while let Ok((revision, document, prompt, steps)) = receive.recv() {
            let result = (|| {
                if worker.is_none() {
                    worker = Some(Worker::start_moe(&document)?);
                }
                worker.as_mut().unwrap().run_moe(&document, &prompt, steps)
            })();
            if result.is_err() {
                worker = None;
            }
            if reply.send((revision, result)).is_err() {
                break;
            }
            ctx.request_repaint();
        }
    });
    (send, results)
}
