use model_paint_studio::neural::{Document, NEUTRAL};
use serde_json::Value;

#[test]
fn browser_prototype_matches_every_context_before_and_after_painting_and_reopening() {
    let runs: Value = serde_json::from_str(include_str!("fixtures/neural.json")).unwrap();
    let mut document = Document::example();
    compare(&document, &runs["example"]);

    document.layer_mut(0).paint((1, 5), (1, 5), NEUTRAL);
    compare(&document, &runs["router"]);
    assert_eq!(document.run("ba", 1).unwrap().text, "baa");
    assert_eq!(Document::example().run("ba", 1).unwrap().text, "bae");

    document.layer_mut(1).paint((3, 2), (0, 0), 0);
    document.layer_mut(2).paint((0, 0), (9, 5), 241);
    document.layer_mut(3).paint((4, 6), (5, 8), 251);
    document.layer_mut(4).paint((3, 7), (0, 4), 30);
    document.layer_mut(1).opacity = 173;
    document.layer_mut(3).opacity = 174;
    compare(&document, &runs["rectangle"]);

    document.layer_mut(0).enabled = false;
    document.layer_mut(2).enabled = false;
    compare(&document, &runs["muted"]);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("Neural.paintmodel");
    Document::example().save(&path).unwrap();
    document.save(&path).unwrap();
    let reopened = Document::open(&path).unwrap();
    assert_eq!(document, reopened);
    compare(&reopened, &runs["muted"]);
}

fn compare(document: &Document, cases: &Value) {
    let cases = cases.as_array().unwrap();
    assert_eq!(cases.len(), 100);
    for case in cases {
        let (prompt, text, expert, logits): (String, String, char, [f64; 10]) =
            serde_json::from_value(case.clone()).unwrap();
        let run = document.run(&prompt, 10).unwrap();
        assert_eq!(run.text, text, "prompt {prompt}");
        assert_eq!(run.first.expert, expert, "prompt {prompt}");
        assert_eq!(run.first.next, text.chars().nth(2).unwrap());
        for (rust, browser) in run.first.logits.into_iter().zip(logits) {
            assert!(
                (rust - browser).abs() < 1e-12,
                "prompt {prompt}, {rust} vs {browser}"
            );
        }
    }
}

#[test]
fn positive_weight_scale_can_break_an_exact_tie_by_rounding() {
    let mut document = Document::blank();
    let input = document.layer_mut(1);
    input.paint((0, 0), (1, 0), 224);
    let output = document.layer_mut(2);
    for (x, y, pixel) in [(0, 0, 130), (0, 1, 132), (1, 0, 129), (1, 1, 133)] {
        output.paint((x, y), (x, y), pixel);
    }
    assert_eq!(document.run("aa", 1).unwrap().text, "aaa");
    document.layer_mut(2).opacity = 173;
    assert_eq!(document.run("aa", 1).unwrap().text, "aae");
}

#[test]
fn blank_canvas_and_input_validation() {
    let document = Document::blank();
    let run = document.run("gb", 64).unwrap();
    assert_eq!(run.text, format!("gb{}", "a".repeat(64)));
    assert_eq!(run.first.expert, 'A');
    assert_eq!(run.first.logits, [0.0; 10]);
    assert!(document.run("a", 1).is_err());
    assert!(document.run("zaa", 1).is_err());
    assert!(document.run("äa", 1).is_err());
    assert!(document.run("ba", 0).is_err());
    assert!(document.run("ba", 65).is_err());

    let original: Value =
        serde_json::from_str(include_str!("../examples/Neural.paintmodel")).unwrap();
    for (key, invalid) in [
        ("role", serde_json::json!("a-in")),
        ("pixels", serde_json::json!("AAAA")),
        ("pixels", serde_json::json!("&!")),
        ("width", serde_json::json!(10)),
        ("opacity", serde_json::json!(256)),
        ("enabled", serde_json::json!(1)),
    ] {
        let mut modified = original.clone();
        modified["layers"][0][key] = invalid;
        assert!(
            Document::from_json(&serde_json::to_vec(&modified).unwrap()).is_err(),
            "{key}"
        );
    }
}
