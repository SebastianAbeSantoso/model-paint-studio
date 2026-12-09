use crate::{
    neural::{self, FORMAT, Layer, Role},
    project::{MODEL, save_json},
};
use base64::{Engine, prelude::BASE64_STANDARD};
use image::{ImageDecoder, ImageFormat, ImageReader, Limits};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::{
    collections::HashSet,
    fs::File,
    io::{BufReader, Read},
    path::Path,
    sync::Arc,
};

pub const WIDTH: usize = 192;
pub const HEIGHT: usize = 128;
pub const CELLS: usize = WIDTH * HEIGHT;
pub const PROMPT: &str = "At the ticket booth, Owen said, \"I feel so";
const BACKEND: &str = "tinygemma4-moe/1";
const SITE: &str = "model.layers.5.experts.down_proj";
const MAX_FILE: u64 = 32_000_000;
const EXAMPLE: &str = "Tiny-Gemma.paintmodel";

#[derive(Clone)]
pub struct Document {
    model: Arc<Model>,
    pub layers: [Layer; 2],
}

struct Model {
    config: Box<RawValue>,
    tokenizer: Box<RawValue>,
    tensors: Vec<Tensor>,
    map: Vec<u16>,
}

#[derive(Serialize, Deserialize)]
struct Tensor {
    name: String,
    shape: Vec<usize>,
    image: String,
}

#[derive(Serialize, Deserialize)]
struct Wire<S, J, T, L> {
    format: S,
    backend: S,
    source: S,
    site: S,
    expert: usize,
    config: J,
    tokenizer: J,
    tensors: T,
    map_u16le: String,
    layers: L,
}

pub enum PaintModel {
    Neural(neural::Document),
    Moe(Document),
}

impl PaintModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let bytes = read_limited(path, MAX_FILE)?;
        #[derive(Deserialize)]
        struct Header {
            backend: String,
        }
        let header: Header = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        match header.backend.as_str() {
            BACKEND => Document::from_json(&bytes).map(Self::Moe),
            "two-symbol-neural-moe/1" => neural::Document::from_json(&bytes).map(Self::Neural),
            _ => Err("This .paintmodel backend is unsupported.".into()),
        }
    }
}

impl Document {
    pub fn example() -> Result<Self, String> {
        let current = std::env::current_dir().map_err(|error| error.to_string())?;
        let executable = std::env::current_exe().map_err(|error| error.to_string())?;
        let directory = executable.parent().unwrap_or(&current);
        let roots = std::iter::once(current.as_path()).chain(directory.ancestors());
        for root in roots {
            for path in [root.join(EXAMPLE), root.join("examples").join(EXAMPLE)] {
                if path.is_file() {
                    return Self::open(&path);
                }
            }
        }
        Err(format!(
            "Open {EXAMPLE} from the examples folder or place it beside the executable."
        ))
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        Self::from_json(&read_limited(path, MAX_FILE)?)
    }

    fn from_json(bytes: &[u8]) -> Result<Self, String> {
        let wire: Wire<String, Box<RawValue>, Vec<Tensor>, [Layer; 2]> =
            serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if wire.format != FORMAT
            || wire.backend != BACKEND
            || wire.source != MODEL
            || wire.site != SITE
            || wire.expert != 0
            || wire.tensors.len() != 155
            || !wire.config.get().trim_start().starts_with('{')
            || !wire.tokenizer.get().trim_start().starts_with('{')
        {
            return Err("Expected a complete version-one Tiny Gemma document.".into());
        }
        for layer in &wire.layers {
            if layer.role() != Role::Attenuate
                || layer.width() != WIDTH
                || layer.height() != HEIGHT
                || layer.pixels().len() != CELLS
            {
                return Err("Expected two 192 × 128 attenuation masks.".into());
            }
        }
        let mut names = HashSet::new();
        for tensor in &wire.tensors {
            if tensor.name.is_empty()
                || !names.insert(&tensor.name)
                || tensor.shape.contains(&0)
                || tensor
                    .shape
                    .iter()
                    .try_fold(1usize, |n, size| n.checked_mul(*size))
                    .is_none_or(|n| n > 4_000_000)
                || tensor.image.is_empty()
            {
                return Err(format!("Invalid packed tensor {}.", tensor.name));
            }
        }
        if !wire
            .tensors
            .iter()
            .any(|t| t.name == SITE && t.shape == [4, HEIGHT, WIDTH])
        {
            return Err("The mapped expert tensor is missing or has the wrong shape.".into());
        }
        let raw = BASE64_STANDARD
            .decode(wire.map_u16le)
            .map_err(|e| e.to_string())?;
        if raw.len() != CELLS * 2 {
            return Err("The weight map has the wrong size.".into());
        }
        let mut seen = vec![false; CELLS];
        let mut map = Vec::with_capacity(CELLS);
        for pair in raw.chunks_exact(2) {
            let index = u16::from_le_bytes([pair[0], pair[1]]);
            let entry = seen
                .get_mut(usize::from(index))
                .ok_or("Weight map index is out of bounds.")?;
            if std::mem::replace(entry, true) {
                return Err("The weight map contains a repeated index.".into());
            }
            map.push(index);
        }
        Ok(Self {
            model: Arc::new(Model {
                config: wire.config,
                tokenizer: wire.tokenizer,
                tensors: wire.tensors,
                map,
            }),
            layers: wire.layers,
        })
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let map: Vec<u8> = self
            .model
            .map
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        save_json(
            &Wire {
                format: FORMAT,
                backend: BACKEND,
                source: MODEL,
                site: SITE,
                expert: 0,
                config: self.model.config.as_ref(),
                tokenizer: self.model.tokenizer.as_ref(),
                tensors: &self.model.tensors,
                map_u16le: BASE64_STANDARD.encode(map),
                layers: &self.layers,
            },
            path,
        )
    }

    pub(crate) fn shares_model(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.model, &other.model)
    }

    pub fn native_gains(&self) -> Vec<f64> {
        let mut native = vec![1.0; CELLS];
        for (index, &mapped) in self.model.map.iter().enumerate() {
            native[usize::from(mapped)] = self.gain(index);
        }
        native
    }

    pub fn pixel_info(&self, x: usize, y: usize) -> (usize, f64) {
        assert!(x < WIDTH && y < HEIGHT);
        let index = y * WIDTH + x;
        (usize::from(self.model.map[index]), self.gain(index))
    }

    fn gain(&self, index: usize) -> f64 {
        self.layers
            .iter()
            .filter(|layer| layer.enabled)
            .fold(1.0, |gain, layer| {
                gain * (1.0
                    - (f64::from(layer.pixels()[index]) / 255.0)
                        * (f64::from(layer.opacity) / 255.0))
            })
    }

    pub fn import_mask(&mut self, layer: usize, path: &Path) -> Result<(), String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        if file.metadata().map_err(|e| e.to_string())?.len() > 1_000_000 {
            return Err("Mask PNG is too large.".into());
        }
        let mut reader = ImageReader::with_format(BufReader::new(file), ImageFormat::Png);
        let mut limits = Limits::default();
        limits.max_image_width = Some(WIDTH as u32);
        limits.max_image_height = Some(HEIGHT as u32);
        limits.max_alloc = Some(4 * 1024 * 1024);
        reader.limits(limits);
        let decoder = reader.into_decoder().map_err(|e| e.to_string())?;
        if decoder.dimensions() != (WIDTH as u32, HEIGHT as u32) {
            return Err("Use a 192 × 128 mask PNG.".into());
        }
        let decoded = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
        if decoded.color().bits_per_pixel() / u16::from(decoded.color().channel_count()) != 8 {
            return Err("Use an 8-bit mask PNG.".into());
        }
        let mut pixels = Vec::with_capacity(CELLS);
        for [r, g, b, a] in decoded.to_rgba8().pixels().map(|p| p.0) {
            if r != g || r != b || a != 255 {
                return Err("The mask PNG must be opaque grayscale.".into());
            }
            pixels.push(r);
        }
        self.layers[layer].replace_pixels(pixels);
        Ok(())
    }

    pub fn export_mask(&self, layer: usize, path: &Path) -> Result<(), String> {
        image::save_buffer_with_format(
            path,
            self.layers[layer].pixels(),
            WIDTH as u32,
            HEIGHT as u32,
            image::ColorType::L8,
            ImageFormat::Png,
        )
        .map_err(|e| e.to_string())
    }
}

fn read_limited(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limit {
        return Err("The .paintmodel file is too large.".into());
    }
    Ok(bytes)
}
