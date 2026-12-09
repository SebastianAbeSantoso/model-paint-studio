use base64::{Engine, prelude::BASE64_STANDARD};
use serde::{Deserialize, Serialize};
use std::{fs::File, io::Read, path::Path};

pub const ALPHABET: &str = "aeioubcdfg";
pub const NEUTRAL: u8 = 128;
pub const MAX_STEPS: usize = 64;
pub(crate) const FORMAT: &str = "model-paint.document/1";
const BACKEND: &str = "two-symbol-neural-moe/1";
const SYMBOLS: usize = ALPHABET.len();
const MAX_FILE_SIZE: u64 = 64 * 1024;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Role {
    Gate,
    AIn,
    AOut,
    BIn,
    BOut,
    Attenuate,
}

impl Role {
    const ORDER: [Self; 5] = [Self::Gate, Self::AIn, Self::AOut, Self::BIn, Self::BOut];

    fn width(self) -> usize {
        if self == Self::Gate { 2 } else { SYMBOLS }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Gate => "Router",
            Self::AIn => "A · input",
            Self::AOut => "A · output",
            Self::BIn => "B · input",
            Self::BOut => "B · output",
            Self::Attenuate => "Attenuate",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Layer {
    role: Role,
    name: String,
    width: usize,
    height: usize,
    #[serde(with = "raster")]
    pixels: Vec<u8>,
    pub opacity: u8,
    pub enabled: bool,
}

impl Layer {
    pub fn role(&self) -> Role {
        self.role
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn pixel(&self, x: usize, y: usize) -> u8 {
        self.pixels[y * self.width + x]
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    pub(crate) fn replace_pixels(&mut self, pixels: Vec<u8>) {
        assert_eq!(pixels.len(), self.pixels.len());
        self.pixels = pixels;
    }

    pub fn paint(&mut self, from: (usize, usize), to: (usize, usize), value: u8) {
        let (x0, y0) = from;
        let (x1, y1) = to;
        assert!(x0.max(x1) < self.width && y0.max(y1) < self.height);
        for y in y0.min(y1)..=y0.max(y1) {
            let row = y * self.width;
            self.pixels[row + x0.min(x1)..=row + x0.max(x1)].fill(value);
        }
    }

    pub fn weight(&self, x: usize, y: usize) -> f64 {
        let scale = if self.enabled {
            f64::from(self.opacity) / 255.0 / 32.0
        } else {
            0.0
        };
        (f64::from(self.pixel(x, y)) - f64::from(NEUTRAL)) * scale
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(try_from = "WireDocument")]
pub struct Document {
    format: String,
    backend: String,
    alphabet: String,
    layers: [Layer; 5],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    pub logits: [f64; SYMBOLS],
    pub hidden: [f64; SYMBOLS],
    pub expert: char,
    pub next: char,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub text: String,
    pub first: Prediction,
}

impl Document {
    pub fn blank() -> Self {
        Self {
            format: FORMAT.into(),
            backend: BACKEND.into(),
            alphabet: ALPHABET.into(),
            layers: Role::ORDER.map(|role| Layer {
                role,
                name: role.name().into(),
                width: role.width(),
                height: SYMBOLS,
                pixels: vec![NEUTRAL; role.width() * SYMBOLS],
                opacity: 255,
                enabled: true,
            }),
        }
    }

    pub fn example() -> Self {
        Self::from_json(include_bytes!("../examples/Neural.paintmodel")).expect("bundled example")
    }

    pub fn layers(&self) -> &[Layer; 5] {
        &self.layers
    }

    pub fn layer_mut(&mut self, index: usize) -> &mut Layer {
        &mut self.layers[index]
    }

    pub fn from_json(json: &[u8]) -> Result<Self, String> {
        if json.len() as u64 > MAX_FILE_SIZE {
            return Err("Five-layer project is too large.".into());
        }
        serde_json::from_slice(json).map_err(|e| e.to_string())
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        Self::from_json(&read_document(path)?)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        crate::project::save_json(self, path)
    }

    pub fn run(&self, prompt: &str, steps: usize) -> Result<Run, String> {
        if !(1..=MAX_STEPS).contains(&steps) {
            return Err(format!("Choose 1–{MAX_STEPS} steps."));
        }
        let [.., previous, last] = prompt.as_bytes() else {
            return Err(prompt_error());
        };
        if !prompt.bytes().all(|b| ALPHABET.as_bytes().contains(&b)) {
            return Err(prompt_error());
        }
        let mut previous = symbol_index(*previous);
        let mut last = symbol_index(*last);
        let (first, next) = self.predict(previous, last);
        let mut text = String::with_capacity(prompt.len() + steps);
        text.push_str(prompt);
        text.push(first.next);
        (previous, last) = (last, next);
        for _ in 1..steps {
            let (prediction, next) = self.predict(previous, last);
            text.push(prediction.next);
            (previous, last) = (last, next);
        }
        Ok(Run { text, first })
    }

    fn predict(&self, previous: usize, last: usize) -> (Prediction, usize) {
        let gate = &self.layers[0];
        let expert = usize::from(gate.weight(1, previous) > gate.weight(0, previous));
        let input = &self.layers[1 + 2 * expert];
        let output = &self.layers[2 + 2 * expert];
        let hidden: [f64; SYMBOLS] = std::array::from_fn(|h| input.weight(h, last).max(0.0));
        let logits: [f64; SYMBOLS] = std::array::from_fn(|x| {
            hidden
                .iter()
                .enumerate()
                .map(|(y, value)| value * output.weight(x, y))
                .sum()
        });
        let mut best = 0;
        for x in 1..SYMBOLS {
            if logits[x] > logits[best] {
                best = x;
            }
        }
        (
            Prediction {
                logits,
                hidden,
                expert: ['A', 'B'][expert],
                next: char::from(ALPHABET.as_bytes()[best]),
            },
            best,
        )
    }
}

pub(crate) fn read_document(path: &Path) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut json = Vec::new();
    file.take(MAX_FILE_SIZE + 1)
        .read_to_end(&mut json)
        .map_err(|e| e.to_string())?;
    if json.len() as u64 > MAX_FILE_SIZE {
        return Err("Five-layer project is too large.".into());
    }
    Ok(json)
}

fn symbol_index(byte: u8) -> usize {
    ALPHABET
        .bytes()
        .position(|b| b == byte)
        .expect("valid symbol")
}

fn prompt_error() -> String {
    format!("Enter at least two symbols from {ALPHABET}.")
}

#[derive(Deserialize)]
struct WireDocument {
    format: String,
    backend: String,
    alphabet: String,
    layers: [Layer; 5],
}

impl TryFrom<WireDocument> for Document {
    type Error = String;

    fn try_from(wire: WireDocument) -> Result<Self, Self::Error> {
        if wire.format != FORMAT || wire.backend != BACKEND || wire.alphabet != ALPHABET {
            return Err("Expected a version-one five-layer neural document.".into());
        }
        for (layer, role) in wire.layers.iter().zip(Role::ORDER) {
            if layer.role != role
                || layer.width != role.width()
                || layer.height != SYMBOLS
                || layer.pixels.len() != role.width() * SYMBOLS
            {
                return Err(format!(
                    "Unexpected role, dimensions or raster size for {}.",
                    role.name()
                ));
            }
        }
        Ok(Self {
            format: wire.format,
            backend: wire.backend,
            alphabet: wire.alphabet,
            layers: wire.layers,
        })
    }
}

mod raster {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&BASE64_STANDARD.encode(bytes))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        BASE64_STANDARD
            .decode(String::deserialize(deserializer)?)
            .map_err(serde::de::Error::custom)
    }
}
