use crate::{
    MINT,
    edit_history::{History, record_slider_change},
};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, StrokeKind, Vec2};
use model_paint_studio::neural::{ALPHABET, Document, MAX_STEPS, NEUTRAL, Role, Run};
use model_paint_studio::study::{Cell, Interaction, VISIBLE, View, visible_probes};

pub struct NeuralEditor {
    pub document: Document,
    history: History<Document>,
    layer: usize,
    opacity_recorded: bool,
    brush: u8,
    signed_colors: bool,
    drag_start: Option<Cell>,
    prompt: String,
    steps: usize,
    preview: Result<Run, String>,
    view: View,
    table_selection: Option<(Cell, Cell)>,
    table_drag: Option<Cell>,
    table_last_click: Option<Cell>,
    probe: Option<usize>,
    visited_probes: [bool; VISIBLE],
    read_only: bool,
    interactions: Option<Vec<Interaction>>,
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

    #[test]
    fn table_selects_and_applies_a_rectangle_like_the_canvas() {
        let ctx = egui::Context::default();
        let mut editor = NeuralEditor::for_study(Document::example(), View::Table, false);
        editor.brush = NEUTRAL;
        let frame = |editor: &mut NeuralEditor, events, modifiers| {
            let _ = ctx.run(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 500.0))),
                    events,
                    modifiers,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        editor.table(ui);
                    });
                },
            );
        };
        frame(&mut editor, vec![], Modifiers::NONE);
        frame(&mut editor, vec![], Modifiers::NONE);
        let id = |cell| egui::Id::new(("table test cell", cell));
        let click = |editor: &mut NeuralEditor, target, modifiers| {
            let point = ctx
                .read_response(target)
                .expect("rendered table control")
                .rect
                .center();
            let button = |pressed| Event::PointerButton {
                pos: point,
                button: PointerButton::Primary,
                pressed,
                modifiers,
            };
            frame(
                editor,
                vec![Event::PointerMoved(point), button(true)],
                modifiers,
            );
            frame(editor, vec![button(false)], modifiers);
        };
        click(&mut editor, id((1usize, 6usize)), Modifiers::NONE);
        click(&mut editor, id((1usize, 5usize)), Modifiers::SHIFT);
        click(
            &mut editor,
            egui::Id::new("table test apply"),
            Modifiers::NONE,
        );
        let mut canvas = Document::example();
        canvas.layer_mut(0).paint((1, 6), (1, 5), NEUTRAL);
        assert_eq!(editor.document, canvas);
        assert_eq!(editor.preview.as_ref().unwrap().text, "baa");
        assert!(matches!(
            editor.take_interactions().as_slice(),
            [Interaction::SetPixels {
                from: (1, 5),
                to: (1, 6),
                changed_cells: 2,
                ..
            }]
        ));
        editor.undo();
        assert_eq!(editor.document, Document::example());
        editor.redo();
        assert_eq!(editor.document, canvas);

        editor.undo();
        let point = |cell| {
            ctx.read_response(id(cell))
                .expect("table cell")
                .rect
                .center()
        };
        let from = point((1usize, 5usize));
        let to = point((1usize, 6usize));
        let pointer = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        frame(
            &mut editor,
            vec![Event::PointerMoved(from), pointer(from, true)],
            Modifiers::NONE,
        );
        frame(&mut editor, vec![Event::PointerMoved(to)], Modifiers::NONE);
        frame(&mut editor, vec![pointer(to, false)], Modifiers::NONE);
        assert_eq!(editor.table_selection, Some(((1, 5), (1, 6))));
        assert_eq!(editor.document, Document::example());
        editor.brush = 224;
        click(
            &mut editor,
            egui::Id::new(("weight test preset", NEUTRAL)),
            Modifiers::NONE,
        );
        assert_eq!(editor.brush, NEUTRAL);
        assert_eq!(editor.table_selection, Some(((1, 5), (1, 6))));
        frame(
            &mut editor,
            vec![Event::Key {
                key: egui::Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            Modifiers::NONE,
        );
        assert_eq!(editor.document, canvas);

        editor.undo();
        click(
            &mut editor,
            egui::Id::new("weight test value"),
            Modifiers::NONE,
        );
        frame(
            &mut editor,
            vec![Event::Text("130".into())],
            Modifiers::NONE,
        );
        let enter = Event::Key {
            key: egui::Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        frame(&mut editor, vec![enter], Modifiers::NONE);
        assert_eq!(editor.brush, 130);
        assert_eq!(editor.document.layers()[0].pixel(1, 5), 130);
        assert_eq!(editor.document.layers()[0].pixel(1, 6), 130);
    }

    #[test]
    fn category_authoring_dry_run_through_both_editors() {
        use model_paint_studio::study::{Order, Session};
        use std::time::Instant;

        let started = Instant::now();
        let directory = tempfile::tempdir().unwrap();
        let mut session = Session::start(directory.path(), Order::default()).unwrap();
        for _ in 0..4 {
            let trial = session.begin_trial().unwrap();
            let ctx = egui::Context::default();
            let mut editor = NeuralEditor::for_study(Document::blank(), trial.view, false);
            editor.brush = 224;
            let mut canvas = Rect::NOTHING;
            let mut frame = |editor: &mut NeuralEditor, events| {
                let _ = ctx.run(
                    RawInput {
                        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 500.0))),
                        events,
                        ..Default::default()
                    },
                    |ctx| {
                        egui::CentralPanel::default().show(ctx, |ui| match trial.view {
                            View::Canvas => {
                                editor.canvas(ui);
                                canvas = ctx
                                    .read_response(ui.id().with("weight pixels"))
                                    .unwrap()
                                    .rect;
                            }
                            View::Table => {
                                editor.table(ui);
                            }
                        });
                    },
                );
                canvas
            };
            let (group, outputs) = trial.task.rule();
            let mut operations = Vec::new();
            let categories: Vec<_> = ALPHABET
                .chars()
                .map(|c| usize::from(!group.contains(c)))
                .collect();
            let mut start = 0;
            while start < categories.len() {
                let category = categories[start];
                let end = start
                    + categories[start..]
                        .iter()
                        .take_while(|&&c| c == category)
                        .count();
                for layer in [0, 1, 3] {
                    operations.push((layer, (category, start), (category, end - 1)));
                }
                start = end;
            }
            for (expert, tokens) in outputs.into_iter().enumerate() {
                for (row, token) in tokens.into_iter().enumerate() {
                    let column = ALPHABET.find(token).unwrap();
                    operations.push((2 + 2 * expert, (column, row), (column, row)));
                }
            }
            operations.sort_by_key(|operation| operation.0);
            let trial_started = Instant::now();
            for &(layer, from, to) in &operations {
                if editor.layer != layer {
                    editor.layer = layer;
                    editor.table_selection = None;
                    editor.table_last_click = None;
                }
                let bounds = frame(&mut editor, vec![]);
                frame(&mut editor, vec![]);
                let point = |(x, y)| match trial.view {
                    View::Canvas => {
                        bounds.min
                            + Vec2::new(x as f32 + 0.5, y as f32 + 0.5) * (bounds.height() / 10.0)
                    }
                    View::Table => ctx
                        .read_response(egui::Id::new(("table test cell", (x, y))))
                        .unwrap()
                        .rect
                        .center(),
                };
                let (from, to) = (point(from), point(to));
                let button = |pos, pressed| Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                };
                frame(
                    &mut editor,
                    vec![Event::PointerMoved(from), button(from, true)],
                );
                frame(
                    &mut editor,
                    vec![Event::PointerMoved(to), button(to, false)],
                );
                if trial.view == View::Table {
                    let key = |pressed| Event::Key {
                        key: egui::Key::Enter,
                        physical_key: None,
                        pressed,
                        repeat: false,
                        modifiers: Modifiers::NONE,
                    };
                    frame(&mut editor, vec![key(true)]);
                    frame(&mut editor, vec![key(false)]);
                }
            }
            let interactions = editor.take_interactions();
            assert_eq!(interactions.len(), operations.len());
            for (event, operation) in interactions.iter().zip(&operations) {
                assert!(matches!(
                    event,
                    Interaction::SetPixels {
                        changed_cells: 1..,
                        ..
                    }
                ));
                if let Interaction::SetPixels { from, to, .. } = event {
                    assert_eq!(
                        (*from, *to),
                        (operation.1, operation.2),
                        "{trial:?} {event:?}"
                    );
                }
                session.interaction(event).unwrap();
            }
            let score = session.submit(&editor.document).unwrap();
            assert!(score.passed(), "{trial:?} {score:?}");
            eprintln!(
                "{:?} {:?} · {} edits · {:?}",
                trial.view,
                trial.task,
                operations.len(),
                trial_started.elapsed()
            );
        }
        eprintln!("Scripted four-trial dry run · {:?}", started.elapsed());
    }
}

impl NeuralEditor {
    pub fn new(document: Document) -> Self {
        let preview = document.run("ba", 10);
        Self {
            document,
            history: History::default(),
            layer: 0,
            opacity_recorded: false,
            brush: 255,
            signed_colors: false,
            drag_start: None,
            prompt: "ba".into(),
            steps: 10,
            preview,
            view: View::Canvas,
            table_selection: None,
            table_drag: None,
            table_last_click: None,
            probe: None,
            visited_probes: [false; VISIBLE],
            read_only: false,
            interactions: None,
        }
    }

    pub fn for_study(document: Document, view: View, read_only: bool) -> Self {
        let mut editor = Self::new(document);
        editor.view = view;
        editor.steps = 1;
        editor.signed_colors = true;
        editor.read_only = read_only;
        editor.interactions = Some(Vec::new());
        editor
    }

    pub fn unlock(&mut self) {
        self.read_only = false;
    }

    fn run_probe(&mut self, slot: usize) {
        self.probe = Some(slot);
        self.visited_probes[slot] = true;
        self.prompt = visible_probes()[slot].text();
        self.refresh();
        self.log(Interaction::Probe { slot: slot + 1 });
    }

    pub fn take_interactions(&mut self) -> Vec<Interaction> {
        self.interactions
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    fn log(&mut self, interaction: Interaction) {
        if let Some(interactions) = &mut self.interactions {
            interactions.push(interaction);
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
            self.refresh();
            self.log(Interaction::Undo);
        }
        changed
    }

    pub fn redo(&mut self) -> bool {
        let changed = self.history.redo(&mut self.document);
        if changed {
            self.refresh();
            self.log(Interaction::Redo);
        }
        changed
    }

    fn edit(&mut self, change: impl FnOnce(&mut Document)) -> bool {
        let before = self.document.clone();
        change(&mut self.document);
        if before == self.document {
            return false;
        }
        self.history.record(before);
        self.refresh();
        true
    }

    fn refresh(&mut self) {
        self.preview = self.document.run(&self.prompt, self.steps);
    }

    fn set_pixels(&mut self, from: Cell, to: Cell) -> bool {
        let layer = &self.document.layers()[self.layer];
        let value = self.brush;
        if self.read_only {
            return false;
        }
        let (left, right) = (from.0.min(to.0), from.0.max(to.0));
        let (top, bottom) = (from.1.min(to.1), from.1.max(to.1));
        let changed_cells = (top..=bottom)
            .flat_map(|y| (left..=right).map(move |x| (x, y)))
            .filter(|&(x, y)| layer.pixel(x, y) != value)
            .count();
        let role = layer.role();
        let index = self.layer;
        let changed = self.edit(|document| document.layer_mut(index).paint(from, to, value));
        self.log(Interaction::SetPixels {
            layer: role,
            from: (left, top),
            to: (right, bottom),
            pixel: value,
            changed_cells,
        });
        changed
    }

    pub fn show(&mut self, ctx: &egui::Context) -> bool {
        let mut changed = egui::SidePanel::right("neural layers")
            .default_width(225.0)
            .show(ctx, |ui| self.layers(ui))
            .inner;
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                if self.interactions.is_none() {
                    let previous = self.view;
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.view, View::Canvas, View::Canvas.label());
                        ui.selectable_value(&mut self.view, View::Table, View::Table.label());
                    });
                    if previous != self.view {
                        self.drag_start = None;
                        self.table_drag = None;
                    }
                    ui.separator();
                }
                changed |= match self.view {
                    View::Canvas => self.canvas(ui),
                    View::Table => self.table(ui),
                };
                ui.add_space(8.0);
                ui.separator();
                self.preview(ui);
            });
        });
        changed
    }

    pub fn layers(&mut self, ui: &mut egui::Ui) -> bool {
        ui.heading("Weight layers");
        ui.add_space(6.0);
        let mut selected = self.layer;
        for (i, layer) in self.document.layers().iter().enumerate() {
            let label = if layer.enabled {
                layer.name().to_owned()
            } else {
                format!("{} · disabled", layer.name())
            };
            if ui.selectable_label(i == self.layer, label).clicked() {
                selected = i;
            }
        }
        if selected != self.layer {
            self.layer = selected;
            self.opacity_recorded = false;
            self.drag_start = None;
            self.table_selection = None;
            self.table_drag = None;
            self.table_last_click = None;
            self.log(Interaction::LayerSelected {
                layer: self.document.layers()[selected].role(),
            });
        }
        ui.separator();
        let layer = &self.document.layers()[self.layer];
        let mut enabled = layer.enabled;
        let mut opacity = layer.opacity;
        let enabled_changed = ui
            .add_enabled(
                !self.read_only,
                egui::Checkbox::new(&mut enabled, "Layer enabled"),
            )
            .changed();
        let slider = ui.add_enabled(
            !self.read_only,
            egui::Slider::new(&mut opacity, 0..=255).text("Weight scale"),
        );
        let record = record_slider_change(ui, &slider, &mut self.opacity_recorded);
        ui.weak("Positive values scale scores. Zero mutes the layer.");
        if !enabled_changed && !slider.changed() {
            return false;
        }
        if enabled_changed || record {
            self.history.record(self.document.clone());
        }
        let layer = self.document.layer_mut(self.layer);
        layer.enabled = enabled;
        layer.opacity = opacity;
        let role = layer.role();
        self.refresh();
        if enabled_changed {
            self.log(Interaction::LayerEnabled {
                layer: role,
                enabled,
            });
        }
        if slider.changed() {
            self.log(Interaction::WeightScale {
                layer: role,
                value: opacity,
                new_undo_entry: record,
            });
        }
        true
    }

    fn weight_controls(&mut self, ui: &mut egui::Ui, axes: (Axis, Axis)) {
        ui.heading(self.document.layers()[self.layer].name());
        ui.label(format!(
            "Rows  {}    Columns  {}",
            axes.0.label(),
            axes.1.label()
        ));
        let mut colors = self.signed_colors;
        ui.horizontal(|ui| {
            ui.add_enabled_ui(!self.read_only, |ui| {
                ui.label("Set pixel");
                let _numeric = ui.add(egui::DragValue::new(&mut self.brush).range(0..=255));
                #[cfg(test)]
                ui.interact(
                    _numeric.rect,
                    egui::Id::new("weight test value"),
                    Sense::hover(),
                );
                for (value, label) in [
                    (32, "−3"),
                    (96, "−1"),
                    (NEUTRAL, "0"),
                    (160, "+1"),
                    (224, "+3"),
                ] {
                    let preset = ui.button(label);
                    #[cfg(test)]
                    ui.interact(
                        preset.rect,
                        egui::Id::new(("weight test preset", value)),
                        Sense::hover(),
                    );
                    if preset.clicked() {
                        self.brush = value;
                        if preset.clicked_by(egui::PointerButton::Primary) {
                            preset.surrender_focus();
                        }
                    }
                }
            });
            if self.view == View::Canvas {
                ui.checkbox(&mut colors, "Signed colors");
            }
        });
        if colors != self.signed_colors {
            self.signed_colors = colors;
            self.log(Interaction::SignedColors { enabled: colors });
        }
    }

    pub fn canvas(&mut self, ui: &mut egui::Ui) -> bool {
        let axes = axes(self.document.layers()[self.layer].role());
        self.weight_controls(ui, axes);
        let (rows, columns) = axes;
        let layer = &self.document.layers()[self.layer];
        let (width, height) = (layer.width(), layer.height());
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
        if !self.read_only
            && pressed
            && let Some(pos) =
                pointer.filter(|p| canvas.contains(*p) && response.contains_pointer())
        {
            self.drag_start = Some(cell_at(pos));
        }
        let selection = self.drag_start.zip(pointer.map(cell_at));
        let painter = ui.painter();
        let font = FontId::monospace(12.0);
        let axis_color = ui.visuals().text_color();
        for y in 0..height {
            painter.text(
                Pos2::new(area.left() + 11.0, cell_rect((0, y)).center().y),
                Align2::CENTER_CENTER,
                rows.cell(y),
                font.clone(),
                axis_color,
            );
            for x in 0..width {
                let rect = cell_rect((x, y)).shrink(0.75);
                let value = layer.pixel(x, y);
                painter.rect_filled(rect, 1.5, pixel_color(value, self.signed_colors));
            }
        }
        for x in 0..width {
            painter.text(
                Pos2::new(cell_rect((x, 0)).center().x, area.top() + 11.0),
                Align2::CENTER_CENTER,
                columns.cell(x),
                font.clone(),
                axis_color,
            );
        }
        let hovered = pointer.filter(|p| canvas.contains(*p)).map(cell_at);
        if !self.read_only
            && response.secondary_clicked()
            && let Some((x, y)) = hovered
        {
            self.brush = layer.pixel(x, y);
        }
        if let Some(rect) = selection
            .map(|(a, b)| cell_rect(a).union(cell_rect(b)))
            .or_else(|| hovered.map(cell_rect))
        {
            if selection.is_some() {
                painter.rect_filled(
                    rect.shrink(0.75),
                    1.5,
                    pixel_color(self.brush, self.signed_colors),
                );
            }
            painter.rect_stroke(rect, 1.5, (1.5, MINT), StrokeKind::Inside);
        }
        ui.label(match hovered {
            Some((x, y)) => format!(
                "{} / {}   ·   Pixel {}   ·   Weight {:+.3}",
                rows.cell(y),
                columns.cell(x),
                layer.pixel(x, y),
                layer.weight(x, y),
            ),
            None if self.read_only => "Inspect the weights. Editing is locked.".into(),
            None => {
                "Click or drag to paint. Right-click to sample a pixel. Pixel 128 is zero.".into()
            }
        });
        if !down || released {
            self.drag_start = None;
        }
        if released && let Some((from, to)) = selection {
            return self.set_pixels(from, to);
        }
        false
    }

    fn table(&mut self, ui: &mut egui::Ui) -> bool {
        let axes = axes(self.document.layers()[self.layer].role());
        self.weight_controls(ui, axes);
        let (rows, columns) = axes;
        let layer = &self.document.layers()[self.layer];
        ui.weak(if self.read_only {
            "Inspect the weights. Editing is locked."
        } else {
            "Drag or Shift-click to select a rectangle. Press Enter to apply, double-click a cell to set it, or right-click to sample."
        });
        let (pointer, pressed, released, down, shift) = ui.input(|input| {
            let pointer = input
                .events
                .iter()
                .rev()
                .find_map(|event| match event {
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        ..
                    } => Some(*pos),
                    _ => None,
                })
                .or_else(|| input.pointer.interact_pos());
            (
                pointer,
                input.pointer.primary_pressed(),
                input.pointer.primary_released(),
                input.pointer.primary_down(),
                input.modifiers.shift,
            )
        });
        let mut hit = None;
        let mut sampled = None;
        let mut clicked = None;
        let keyboard_id = ui.id().with("table keyboard");
        let keyboard = !self.read_only
            && self.table_selection.is_some()
            && (!ui.ctx().wants_keyboard_input()
                || ui.memory(|memory| memory.has_focus(keyboard_id)))
            && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
        ui.interact(
            Rect::from_min_size(ui.cursor().min, Vec2::ZERO),
            keyboard_id,
            Sense::focusable_noninteractive(),
        );
        let cell_width =
            ((ui.available_width() - 68.0) / layer.width() as f32 - 4.0).clamp(44.0, 62.0);
        let label_width = 28.0;
        let mut selection = self.table_selection;
        egui::ScrollArea::horizontal()
            .id_salt("weight table scroll")
            .show(ui, |ui| {
                egui::Grid::new(("weight table", self.layer))
                    .spacing([4.0, 2.0])
                    .striped(true)
                    .show(ui, |ui| {
                        ui.add_sized([label_width, 20.0], egui::Label::new(""));
                        for x in 0..layer.width() {
                            ui.allocate_ui_with_layout(
                                Vec2::new(cell_width, 20.0),
                                egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
                                |ui| {
                                    ui.strong(columns.cell(x));
                                },
                            );
                        }
                        ui.end_row();
                        for y in 0..layer.height() {
                            ui.add_sized(
                                [label_width, 21.0],
                                egui::Label::new(egui::RichText::new(rows.cell(y)).strong()),
                            );
                            for x in 0..layer.width() {
                                let pixel = layer.pixel(x, y);
                                let selected = selection.is_some_and(|(a, b)| {
                                    (a.0.min(b.0)..=a.0.max(b.0)).contains(&x)
                                        && (a.1.min(b.1)..=a.1.max(b.1)).contains(&y)
                                });
                                let weight = (f64::from(pixel) - f64::from(NEUTRAL)) / 32.0;
                                let label = if pixel == NEUTRAL {
                                    " 0.000".into()
                                } else {
                                    format!("{weight:+.3}")
                                };
                                let response = ui
                                    .add_sized(
                                        [cell_width, 21.0],
                                        egui::Button::new(
                                            egui::RichText::new(label).monospace().size(12.0),
                                        )
                                        .selected(selected)
                                        .min_size(Vec2::new(cell_width, 21.0))
                                        .sense(Sense::click_and_drag()),
                                    )
                                    .on_hover_text(format!(
                                        "{} {} / {} {}\nPixel {pixel} · Effective weight {:+.5}",
                                        rows.label(),
                                        rows.cell(y),
                                        columns.label(),
                                        columns.cell(x),
                                        layer.weight(x, y)
                                    ));
                                #[cfg(test)]
                                ui.interact(
                                    response.rect,
                                    egui::Id::new(("table test cell", (x, y))),
                                    Sense::hover(),
                                );
                                let cell = (x, y);
                                if pointer.is_some_and(|p| response.interact_rect.contains(p)) {
                                    hit = Some(cell);
                                }
                                if response.secondary_clicked() {
                                    sampled = Some(pixel);
                                }
                                if response.clicked() {
                                    clicked = Some((cell, response.double_clicked()));
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        if self.read_only {
            return false;
        }
        if let Some(pixel) = sampled {
            self.brush = pixel;
        }
        if pressed && let Some(cell) = hit {
            let anchor = selection
                .filter(|_| shift)
                .map_or(cell, |(anchor, _)| anchor);
            self.table_drag = Some(anchor);
            selection = Some((anchor, cell));
            ui.memory_mut(|memory| memory.request_focus(keyboard_id));
        }
        if let Some((anchor, cell)) = self.table_drag.zip(hit) {
            selection = Some((anchor, cell));
        }
        if !down || released {
            self.table_drag = None;
        }
        self.table_selection = selection;
        if let Some((cell, double)) = clicked {
            let previous = self.table_last_click.replace(cell);
            if double && !shift && previous == Some(cell) {
                self.table_selection = Some((cell, cell));
                return self.set_pixels(cell, cell);
            }
        } else if released {
            self.table_last_click = None;
        }
        let count = selection.map_or(0, |(a, b)| {
            (1 + a.0.abs_diff(b.0)) * (1 + a.1.abs_diff(b.1))
        });
        let apply = ui
            .horizontal(|ui| {
                let response = ui.add_enabled(count > 0, egui::Button::new("Apply to selection"));
                #[cfg(test)]
                ui.interact(
                    response.rect,
                    egui::Id::new("table test apply"),
                    Sense::hover(),
                );
                if count > 0 {
                    ui.label(format!("{count} selected"));
                }
                response.clicked()
            })
            .inner;
        if (apply || keyboard)
            && let Some((from, to)) = selection
        {
            return self.set_pixels(from, to);
        }
        false
    }

    pub fn preview(&mut self, ui: &mut egui::Ui) {
        if self.interactions.is_some() {
            ui.heading("Visible probes");
            ui.horizontal_wrapped(|ui| {
                for (slot, context) in visible_probes().into_iter().enumerate() {
                    let text = context.text();
                    let text = if self.visited_probes[slot] {
                        format!("{text} ✓")
                    } else {
                        text
                    };
                    if ui
                        .selectable_label(self.probe == Some(slot), text)
                        .clicked()
                    {
                        self.run_probe(slot);
                    }
                }
            });
            if self.probe.is_some() {
                self.preview_result(ui);
            }
            return;
        }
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
                self.refresh();
            }
            if ui.button("Run").clicked()
                || (prompt.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
            {
                self.refresh();
            }
        });
        ui.label(format!("Alphabet  {ALPHABET}"));
        self.preview_result(ui);
        ui.collapsing("All contexts", |ui| {
            ui.label("Rows show the previous symbol. Columns show the last symbol. Select a result to inspect it.");
            let mut selected = None;
            egui::Grid::new("context predictions").striped(true).show(ui, |ui| {
                ui.label("");
                for last in ALPHABET.chars() {
                    ui.strong(last.to_string());
                }
                ui.end_row();
                for previous in ALPHABET.chars() {
                    ui.strong(previous.to_string());
                    for last in ALPHABET.chars() {
                        let prompt = format!("{previous}{last}");
                        let first = self.document.run(&prompt, 1).expect("alphabet context").first;
                        if ui.small_button(format!("{} · {}", first.next, first.expert)).clicked() {
                            selected = Some(prompt);
                        }
                    }
                    ui.end_row();
                }
            });
            if let Some(prompt) = selected {
                self.prompt = prompt;
                self.refresh();
            }
        });
    }
    fn preview_result(&self, ui: &mut egui::Ui) {
        match &self.preview {
            Ok(run) => {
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
                ui.collapsing("First-step logits and hidden units", |ui| {
                    egui::Grid::new("neural scores")
                        .striped(true)
                        .show(ui, |ui| {
                            ui.strong("Symbol");
                            ui.strong("Logit");
                            ui.strong("Hidden unit");
                            ui.strong("Activation");
                            ui.end_row();
                            for (index, symbol) in ALPHABET.chars().enumerate() {
                                ui.monospace(symbol.to_string());
                                ui.monospace(format!("{:+.4}", run.first.logits[index]));
                                ui.monospace((index + 1).to_string());
                                ui.monospace(format!("{:.4}", run.first.hidden[index]));
                                ui.end_row();
                            }
                        });
                });
            }
            Err(error) => {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Axis {
    Previous,
    Last,
    Next,
    Expert,
    Hidden,
}

impl Axis {
    fn label(self) -> &'static str {
        match self {
            Self::Previous => "Previous symbol",
            Self::Last => "Last symbol",
            Self::Next => "Next symbol",
            Self::Expert => "Expert",
            Self::Hidden => "Hidden unit",
        }
    }

    fn cell(self, index: usize) -> String {
        match self {
            Self::Expert => ['A', 'B'][index].to_string(),
            Self::Hidden => (index + 1).to_string(),
            _ => char::from(ALPHABET.as_bytes()[index]).to_string(),
        }
    }
}

fn axes(role: Role) -> (Axis, Axis) {
    match role {
        Role::Gate => (Axis::Previous, Axis::Expert),
        Role::AIn | Role::BIn => (Axis::Last, Axis::Hidden),
        Role::AOut | Role::BOut => (Axis::Hidden, Axis::Next),
        Role::Attenuate => unreachable!("attenuation mask in a neural document"),
    }
}

fn pixel_color(value: u8, signed: bool) -> Color32 {
    if !signed {
        return Color32::from_gray(value);
    }
    let strength = value.abs_diff(NEUTRAL) as f32 / 128.0;
    let tone = if value < NEUTRAL {
        [226.0, 124.0, 91.0]
    } else {
        [103.0, 193.0, 229.0]
    };
    let [r, g, b] = tone.map(|channel| (55.0 + (channel - 55.0) * strength).round() as u8);
    Color32::from_rgb(r, g, b)
}
