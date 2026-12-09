use model_paint_studio::{
    moe::{CELLS, Document, PaintModel, WIDTH},
    worker::{Continuation, Worker},
};
use serde::Deserialize;
use serde_json::Value;
use std::{fs, path::Path};

const EXAMPLE: &str = "examples/Tiny-Gemma.paintmodel";
const MASK: &str = "examples/Exclamation-mask.png";

fn painted(document: &Document) -> Document {
    let mut document = document.clone();
    document.layers[0].paint((47, 31), (0, 0), 191);
    document
}

#[test]
fn mask_io_and_weight_mapping_match_the_packaged_prototype() {
    let original = Document::example().unwrap();
    assert!(matches!(
        PaintModel::open(Path::new(EXAMPLE)).unwrap(),
        PaintModel::Moe(_)
    ));
    assert!(matches!(
        PaintModel::open(Path::new("examples/Neural.paintmodel")).unwrap(),
        PaintModel::Neural(_)
    ));
    assert_eq!(original.native_gains(), vec![1.0; CELLS]);
    let mut imported = original.clone();
    imported.import_mask(0, Path::new(MASK)).unwrap();
    let mut document = painted(&original);
    assert_eq!(imported.layers, document.layers);
    let native = document.native_gains();
    assert_eq!(native.iter().filter(|&&gain| gain < 1.0).count(), 48 * 32);
    assert_eq!(document.layers[0].pixel(48, 31), 0);

    let (index, single) = document.pixel_info(16, 12);
    assert_eq!(single, 1.0 - 191.0 / 255.0);
    assert_eq!(native[index], single);
    document.layers[1].paint((16, 12), (66, 47), 127);
    document.layers[1].opacity = 97;
    let both = single * (1.0 - (127.0 / 255.0) * (97.0 / 255.0));
    assert_eq!(document.native_gains()[index], both);
    document.layers[0].enabled = false;
    assert_eq!(
        document.native_gains()[index],
        1.0 - (127.0 / 255.0) * (97.0 / 255.0)
    );

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edited.paintmodel");
    document.save(&path).unwrap();
    let reopened = Document::open(&path).unwrap();
    assert_eq!(reopened.layers, document.layers);
    assert_eq!(reopened.native_gains(), document.native_gains());
    let source: Value = serde_json::from_slice(&fs::read(EXAMPLE).unwrap()).unwrap();
    let saved: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for key in [
        "tensors",
        "config",
        "tokenizer",
        "map_u16le",
        "site",
        "source",
        "expert",
    ] {
        assert_eq!(source[key], saved[key], "{key}");
    }
    let exported = dir.path().join("mask.png");
    reopened.export_mask(0, &exported).unwrap();
    imported.import_mask(1, &exported).unwrap();
    for y in 0..128 {
        for x in 0..WIDTH {
            assert_eq!(
                imported.layers[0].pixel(x, y),
                imported.layers[1].pixel(x, y)
            );
        }
    }

    let mut malformed = saved;
    malformed["map_u16le"] = Value::String("A".repeat(CELLS * 8 / 3));
    fs::write(&path, serde_json::to_vec(&malformed).unwrap()).unwrap();
    assert!(matches!(Document::open(&path), Err(error) if error.contains("repeated index")));
}

#[derive(Deserialize)]
struct Reference {
    prompt: String,
    neutral_prompt: String,
    steps: usize,
    baseline: Continuation,
    rectangle: Continuation,
    muted: Continuation,
    composed: Continuation,
    neutral_baseline: Continuation,
    neutral_rectangle: Continuation,
}

#[test]
#[ignore = "runs local CPU inference; install the Tiny Gemma Python runtime documented in README"]
fn live_tiny_gemma_prototype_parity() {
    let reference: Reference = serde_json::from_str(include_str!("fixtures/moe.json")).unwrap();
    let original = Document::example().unwrap();
    let mut worker = Worker::start_moe(&original).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("painted.paintmodel");
    let rectangle = painted(&original);
    rectangle.save(&file).unwrap();
    let run = |worker: &mut Worker, document: &Document, prompt: &str, result: &Continuation| {
        assert_eq!(
            &worker.run_moe(document, prompt, reference.steps).unwrap(),
            result
        );
    };
    run(
        &mut worker,
        &original,
        &reference.prompt,
        &reference.baseline,
    );
    run(
        &mut worker,
        &rectangle,
        &reference.prompt,
        &reference.rectangle,
    );
    run(
        &mut worker,
        &original,
        &reference.neutral_prompt,
        &reference.neutral_baseline,
    );
    run(
        &mut worker,
        &rectangle,
        &reference.neutral_prompt,
        &reference.neutral_rectangle,
    );
    let mut muted = rectangle.clone();
    muted.layers[0].enabled = false;
    run(&mut worker, &muted, &reference.prompt, &reference.muted);
    let mut composed = rectangle;
    composed.layers[1].paint((16, 12), (66, 47), 127);
    composed.layers[1].opacity = 97;
    run(
        &mut worker,
        &composed,
        &reference.prompt,
        &reference.composed,
    );
    drop(worker);
    let reopened = Document::open(&file).unwrap();
    let mut fresh = Worker::start_moe(&reopened).unwrap();
    run(
        &mut fresh,
        &reopened,
        &reference.prompt,
        &reference.rectangle,
    );
}
