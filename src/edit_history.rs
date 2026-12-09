use std::{collections::VecDeque, mem};

const LIMIT: usize = 256;

pub struct History<T> {
    undo: VecDeque<T>,
    redo: Vec<T>,
}

impl<T> Default for History<T> {
    fn default() -> Self {
        Self {
            undo: VecDeque::new(),
            redo: Vec::new(),
        }
    }
}

impl<T> History<T> {
    pub fn record(&mut self, before: T) {
        if self.undo.len() == LIMIT {
            self.undo.pop_front();
        }
        self.undo.push_back(before);
        self.redo.clear();
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self, current: &mut T) -> bool {
        if let Some(before) = self.undo.pop_back() {
            self.redo.push(mem::replace(current, before));
            return true;
        }
        false
    }

    pub fn redo(&mut self, current: &mut T) -> bool {
        if let Some(after) = self.redo.pop() {
            self.undo.push_back(mem::replace(current, after));
            return true;
        }
        false
    }
}

// Treat changes during a pointer drag as one operation, even on the first frame
// that moves the slider before egui reports drag_started.
pub fn record_slider_change(
    ui: &eframe::egui::Ui,
    response: &eframe::egui::Response,
    recorded: &mut bool,
) -> bool {
    let held = response.is_pointer_button_down_on() || response.dragged();
    if !held || ui.input(|i| i.pointer.primary_pressed()) {
        *recorded = false;
    }
    if !response.changed() || *recorded {
        return false;
    }
    *recorded = held;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{
        CentralPanel, Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Slider, Vec2,
    };

    #[test]
    fn one_slider_drag_creates_one_undo_entry() {
        let ctx = Context::default();
        let mut history = History::default();
        let mut recorded = false;
        let mut opacity = 255u8;
        let mut frame = |events| {
            let mut rect = Rect::NOTHING;
            let _ = ctx.run(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(500.0, 220.0))),
                    events,
                    ..RawInput::default()
                },
                |ctx| {
                    CentralPanel::default().show(ctx, |ui| {
                        let before = opacity;
                        let response = ui.add(Slider::new(&mut opacity, 0..=255).show_value(false));
                        rect = response.rect;
                        if record_slider_change(ui, &response, &mut recorded) {
                            history.record(before);
                        }
                    });
                },
            );
            rect
        };
        let rect = frame(vec![]);
        let start = rect.left_center() + Vec2::new(25.0, 0.0);
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        frame(vec![Event::PointerMoved(start), button(start, true)]);
        for offset in [15.0, 25.0, 36.0] {
            frame(vec![Event::PointerMoved(start + Vec2::new(offset, 0.0))]);
        }
        frame(vec![button(start + Vec2::new(36.0, 0.0), false)]);
        let changed = opacity;
        assert_ne!(changed, 255);
        assert!(history.undo(&mut opacity));
        assert_eq!(opacity, 255);
        assert!(!history.can_undo());
        assert!(history.redo(&mut opacity));
        assert_eq!(opacity, changed);
    }
}
