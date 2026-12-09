use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, StrokeKind, Vec2};
use model_paint_studio::neural::{ALPHABET, Document, MAX_STEPS, NEUTRAL, Role, Run};
use std::mem;

use crate::MINT;

type Cell = (usize, usize);
const HISTORY_LIMIT: usize = 256;

pub struct NeuralEditor {
    pub document: Document,
    undo: Vec<Document>,
    redo: Vec<Document>,
    layer: usize,
    brush: u8,
    drag_start: Option<Cell>,
    prompt: String,
    steps: usize,
    preview: Option<Result<Run, String>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, RawInput};

    #[test]
    fn pointer_edits_support_undo_redo_and_reopen() {
        let ctx = egui::Context::default();
        let mut editor = NeuralEditor::new(Document::example());
        editor.brush = NEUTRAL;
        let frame = |editor: &mut NeuralEditor, events, layer| {
            let mut canvas = Rect::NOTHING;
            let _ = ctx.run(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 500.0))),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        editor.layer = layer;
                        editor.canvas(ui);
                        if let Some(response) = ctx.read_response(ui.id().with("weight pixels")) {
                            canvas = response.rect;
                        }
                    });
                },
            );
            assert!(canvas.is_positive());
            canvas
        };
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let cell = |canvas: Rect, x, y| {
            let size = canvas.height() / 10.0;
            canvas.min + Vec2::new((x as f32 + 0.5) * size, (y as f32 + 0.5) * size)
        };
        let predict = |editor: &NeuralEditor| editor.document.run("ba", 1).unwrap().text;
        assert_eq!(predict(&editor), "bae");
        let router = frame(&mut editor, vec![], 0);
        let target = cell(router, 1, 5);
        frame(
            &mut editor,
            vec![Event::PointerMoved(target), button(target, true)],
            0,
        );
        frame(&mut editor, vec![button(target, false)], 0);
        assert_eq!(predict(&editor), "baa");
        editor.undo();
        assert_eq!(predict(&editor), "bae");
        editor.redo();
        assert_eq!(predict(&editor), "baa");

        editor.brush = 210;
        let input = frame(&mut editor, vec![], 3);
        let from = cell(input, 5, 6);
        let to = cell(input, 3, 4);
        frame(
            &mut editor,
            vec![Event::PointerMoved(from), button(from, true)],
            3,
        );
        frame(&mut editor, vec![Event::PointerMoved(to)], 3);
        frame(&mut editor, vec![button(to, false)], 3);
        for y in 4..=6 {
            for x in 3..=5 {
                assert_eq!(editor.document.layers()[3].pixel(x, y), 210);
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("painted.paintmodel");
        editor.document.save(&path).unwrap();
        let reopened = NeuralEditor::new(Document::open(&path).unwrap());
        assert_eq!(reopened.document, editor.document);
        assert_eq!(predict(&reopened), "baa");
    }
}

impl NeuralEditor {
    pub fn new(document: Document) -> Self {
        Self {
            document,
            undo: Vec::new(),
            redo: Vec::new(),
            layer: 0,
            brush: 255,
            drag_start: None,
            prompt: "ba".into(),
            steps: 10,
            preview: None,
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self) {
        if let Some(document) = self.undo.pop() {
            self.redo.push(mem::replace(&mut self.document, document));
            self.preview = None;
        }
    }

    pub fn redo(&mut self) {
        if let Some(document) = self.redo.pop() {
            self.undo.push(mem::replace(&mut self.document, document));
            self.preview = None;
        }
    }

    fn edit(&mut self, change: impl FnOnce(&mut Document)) -> bool {
        let before = self.document.clone();
        change(&mut self.document);
        if before == self.document {
            return false;
        }
        if self.undo.len() == HISTORY_LIMIT {
            self.undo.remove(0);
        }
        self.undo.push(before);
        self.redo.clear();
        self.preview = None;
        true
    }

    pub fn layers(&mut self, ui: &mut egui::Ui) -> bool {
        ui.heading("Weight layers");
        ui.add_space(6.0);
        for (i, layer) in self.document.layers().iter().enumerate() {
            let label = if layer.enabled {
                layer.name().to_owned()
            } else {
                format!("{} · disabled", layer.name())
            };
            if ui.selectable_label(i == self.layer, label).clicked() {
                self.layer = i;
                self.drag_start = None;
            }
        }
        ui.separator();
        let layer = &self.document.layers()[self.layer];
        let mut enabled = layer.enabled;
        let mut opacity = layer.opacity;
        let enabled_changed = ui.checkbox(&mut enabled, "Layer enabled").changed();
        let opacity_changed = ui
            .add(egui::Slider::new(&mut opacity, 0..=255).text("Opacity"))
            .changed();
        if !enabled_changed && !opacity_changed {
            return false;
        }
        let selected = self.layer;
        self.edit(|document| {
            let layer = document.layer_mut(selected);
            layer.enabled = enabled;
            layer.opacity = opacity;
        })
    }

    pub fn canvas(&mut self, ui: &mut egui::Ui) -> bool {
        let layer = &self.document.layers()[self.layer];
        let (width, height) = (layer.width(), layer.height());
        let (rows, columns) = match layer.role() {
            Role::Gate => ("Previous symbol", "Expert"),
            Role::AIn | Role::BIn => ("Last symbol", "Hidden unit"),
            Role::AOut | Role::BOut => ("Hidden unit", "Next symbol"),
        };
        ui.heading(layer.name());
        ui.label(format!("{rows} ↓   {columns} →"));
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.brush, 0..=255).text("Brush"));
            if ui.button("Zero weight").clicked() {
                self.brush = NEUTRAL;
            }
        });

        let size = ((ui.available_width() - 24.0) / width as f32).clamp(18.0, 28.0);
        let (area, _) = ui.allocate_exact_size(
            Vec2::new(24.0 + width as f32 * size, 22.0 + height as f32 * size),
            Sense::hover(),
        );
        let origin = area.min + Vec2::new(24.0, 22.0);
        let canvas = Rect::from_min_max(origin, area.max);
        let response = ui.interact(
            canvas,
            ui.id().with("weight pixels"),
            Sense::click_and_drag(),
        );
        let cell_at = |pos: Pos2| {
            let offset = (pos - origin) / size;
            (
                (offset.x as usize).min(width - 1),
                (offset.y as usize).min(height - 1),
            )
        };
        let cell_rect = |(x, y): Cell| {
            Rect::from_min_size(
                origin + Vec2::new(x as f32 * size, y as f32 * size),
                Vec2::splat(size),
            )
        };
        let (pointer, pressed, released, down) = ui.input(|i| {
            (
                i.pointer.interact_pos(),
                i.pointer.primary_pressed(),
                i.pointer.primary_released(),
                i.pointer.primary_down(),
            )
        });
        if pressed
            && let Some(pos) =
                pointer.filter(|p| canvas.contains(*p) && response.contains_pointer())
        {
            self.drag_start = Some(cell_at(pos));
        }
        let selection = self.drag_start.zip(pointer.map(cell_at));
        let painter = ui.painter();
        let font = FontId::monospace(12.0);
        let axis_color = ui.visuals().text_color();
        let axis = |name: &str, i: usize| match name {
            "Expert" => ['A', 'B'][i].to_string(),
            "Hidden unit" => (i + 1).to_string(),
            _ => char::from(ALPHABET.as_bytes()[i]).to_string(),
        };
        for y in 0..height {
            painter.text(
                Pos2::new(area.left() + 11.0, cell_rect((0, y)).center().y),
                Align2::CENTER_CENTER,
                axis(rows, y),
                font.clone(),
                axis_color,
            );
            for x in 0..width {
                let rect = cell_rect((x, y)).shrink(0.75);
                let value = layer.pixel(x, y);
                painter.rect_filled(rect, 1.5, Color32::from_gray(value));
            }
        }
        for x in 0..width {
            painter.text(
                Pos2::new(cell_rect((x, 0)).center().x, area.top() + 11.0),
                Align2::CENTER_CENTER,
                axis(columns, x),
                font.clone(),
                axis_color,
            );
        }
        let hovered = pointer.filter(|p| canvas.contains(*p)).map(cell_at);
        if let Some(rect) = selection
            .map(|(a, b)| cell_rect(a).union(cell_rect(b)))
            .or_else(|| hovered.map(cell_rect))
        {
            if selection.is_some() {
                painter.rect_filled(rect.shrink(0.75), 1.5, Color32::from_gray(self.brush));
            }
            painter.rect_stroke(rect, 1.5, (1.5, MINT), StrokeKind::Inside);
        }
        ui.label(match hovered {
            Some((x, y)) => format!(
                "{} / {}   ·   Pixel {}   ·   Weight {:+.3}",
                axis(rows, y),
                axis(columns, x),
                layer.pixel(x, y),
                layer.weight(x, y),
            ),
            None => "Click a pixel or drag to fill a rectangle. Gray 128 is zero.".into(),
        });
        if !down || released {
            self.drag_start = None;
        }
        if released && let Some((from, to)) = selection {
            let (layer, value) = (self.layer, self.brush);
            return self.edit(|document| document.layer_mut(layer).paint(from, to, value));
        }
        false
    }

    pub fn preview(&mut self, ui: &mut egui::Ui) {
        ui.heading("Inference");
        ui.horizontal(|ui| {
            ui.label("Prompt");
            let prompt = ui.add(
                egui::TextEdit::singleline(&mut self.prompt)
                    .id(egui::Id::new("neural prompt"))
                    .desired_width(130.0),
            );
            let steps = ui.add(
                egui::DragValue::new(&mut self.steps)
                    .range(1..=MAX_STEPS)
                    .suffix(" steps"),
            );
            if prompt.changed() || steps.changed() {
                self.preview = None;
            }
            if ui.button("Run").clicked()
                || (prompt.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
            {
                self.preview = Some(self.document.run(&self.prompt, self.steps));
            }
        });
        ui.label(format!("Alphabet  {ALPHABET}"));
        match &self.preview {
            Some(Ok(run)) => {
                let mut text = egui::text::LayoutJob::default();
                let font = FontId::monospace(17.0);
                text.append(
                    &self.prompt,
                    0.0,
                    egui::TextFormat::simple(font.clone(), ui.visuals().text_color()),
                );
                text.append(
                    &run.text[self.prompt.len()..],
                    0.0,
                    egui::TextFormat::simple(font, MINT),
                );
                ui.label(text);
                ui.label(format!(
                    "First prediction routes to expert {} and selects {}.",
                    run.first.expert, run.first.next
                ));
            }
            Some(Err(error)) => {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
            None => {
                ui.label(RichText::new("Run to preview the current weights.").weak());
            }
        }
    }
}
