use serde::{Deserialize, Serialize};
use std::{fs, io::Write, path::Path};

pub const STEPS: usize = 12;
pub const HEADS: usize = 4;
pub const MODEL: &str = "shibatch/tinygemma4moe3m@1f5a65c91ae6212ddd2a5644920e10a66025eb37";
pub const MAPPING: &str = "block5.o_proj.input/head-major/u8/greedy12/v1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Stroke {
    pub head: usize,
    pub start: usize,
    pub end: usize,
    pub strength: u8,
}

impl Stroke {
    fn valid(&self) -> bool {
        self.head < HEADS && self.start < STEPS && self.end < STEPS
    }

    pub fn at(&self, step: usize) -> u8 {
        if !(self.start.min(self.end)..=self.start.max(self.end)).contains(&step) {
            return 0;
        }
        let distance = self.start.abs_diff(self.end);
        if distance == 0 {
            return self.strength;
        }
        ((self.strength as usize * self.end.abs_diff(step) + distance / 2) / distance) as u8
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub stroke: Stroke,
    pub opacity: u8,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edit {
    Paint(Stroke),
    Opacity { layer: usize, value: u8 },
    Enable { layer: usize, value: bool },
    Solo(Option<usize>),
}

#[derive(Default, Clone)]
pub struct Scene {
    pub layers: Vec<Layer>,
    pub solo: Option<usize>,
}

impl Scene {
    fn apply(&mut self, edit: &Edit) -> Result<(), String> {
        match edit {
            Edit::Paint(s) if s.valid() => self.layers.push(Layer {
                stroke: s.clone(),
                opacity: 255,
                enabled: true,
            }),
            Edit::Opacity { layer, value } => {
                self.layers.get_mut(*layer).ok_or("Missing layer")?.opacity = *value
            }
            Edit::Enable { layer, value } => {
                self.layers.get_mut(*layer).ok_or("Missing layer")?.enabled = *value
            }
            Edit::Solo(i) if i.is_none_or(|i| i < self.layers.len()) => self.solo = *i,
            _ => return Err("Invalid edit coordinates or layer".into()),
        }
        Ok(())
    }

    pub fn mask(&self) -> Vec<u8> {
        let mut gains = [1.0; HEADS * STEPS];
        for (i, layer) in self.layers.iter().enumerate() {
            if !layer.enabled || self.solo.is_some_and(|s| s != i) {
                continue;
            }
            for step in 0..STEPS {
                let amount = layer.stroke.at(step) as f64 * layer.opacity as f64 / (255. * 255.);
                gains[layer.stroke.head * STEPS + step] *= 1. - amount;
            }
        }
        gains.map(|g| ((1. - g) * 255.).round() as u8).to_vec()
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Project {
    format: u8,
    model: String,
    mapping: String,
    pub prompts: [String; 2],
    history: Vec<Edit>,
    cursor: usize,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            format: 1,
            model: MODEL.into(),
            mapping: MAPPING.into(),
            prompts: [
                "May said, \"Could the duck come inside".into(),
                "May said, \"The duck came inside".into(),
            ],
            history: vec![],
            cursor: 0,
        }
    }
}

impl Project {
    pub fn scene(&self) -> Scene {
        let mut s = Scene::default();
        for e in &self.history[..self.cursor] {
            s.apply(e).expect("validated history");
        }
        s
    }
    pub fn edit(&mut self, e: Edit) -> Result<(), String> {
        if self.cursor >= 4096 {
            return Err("Project history is full".into());
        }
        self.scene().apply(&e)?;
        self.history.truncate(self.cursor);
        self.history.push(e);
        self.cursor += 1;
        Ok(())
    }
    pub fn can_undo(&self) -> bool {
        self.cursor > 0
    }
    pub fn can_redo(&self) -> bool {
        self.cursor < self.history.len()
    }
    pub fn undo(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }
    pub fn redo(&mut self) {
        self.cursor = (self.cursor + 1).min(self.history.len());
    }
    pub fn check_prompts(&self) -> Result<(), String> {
        if self
            .prompts
            .iter()
            .any(|p| p.trim().is_empty() || p.chars().count() > 400)
        {
            return Err("Enter 1–400 characters in each prompt.".into());
        }
        Ok(())
    }
    pub fn open(path: &Path) -> Result<Self, String> {
        if fs::metadata(path).map_err(|e| e.to_string())?.len() > 2_000_000 {
            return Err("Project too large".into());
        }
        let p: Self = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if p.format != 1
            || p.model != MODEL
            || p.mapping != MAPPING
            || p.cursor > p.history.len()
            || p.history.len() > 4096
        {
            return Err("Unsupported project format, model, mapping or history".into());
        }
        p.check_prompts()?;
        let mut s = Scene::default();
        for e in &p.history {
            s.apply(e)?;
        }
        Ok(p)
    }
    pub fn save(&self, path: &Path) -> Result<(), String> {
        self.check_prompts()?;
        save_json(self, path)
    }
}

pub(crate) fn save_json<T: Serialize>(project: &T, path: &Path) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut file, project).map_err(|e| e.to_string())?;
    file.flush()
        .and_then(|_| file.as_file().sync_all())
        .map_err(|e| e.to_string())?;
    file.persist(path).map_err(|e| e.to_string())?;
    Ok(())
}
