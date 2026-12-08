use model_paint_studio::{
    project::{Edit, Project, Stroke},
    worker::{Pairs, Worker},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    prompts: [String; 2],
    mask: Vec<u8>,
    baseline: Pairs,
    painted: Pairs,
}
fn reference() -> Reference {
    serde_json::from_str(include_str!("fixtures/head2.json")).unwrap()
}
fn fade() -> Edit {
    Edit::Paint(Stroke {
        head: 2,
        start: 0,
        end: 11,
        strength: 204,
    })
}

#[test]
fn fade_layers_and_history() {
    let mut p = Project::default();
    p.edit(fade()).unwrap();
    assert_eq!(p.scene().mask(), reference().mask);
    p.edit(Edit::Opacity { layer: 0, value: 0 }).unwrap();
    assert_eq!(p.scene().mask(), vec![0; 48]);
    p.undo();
    p.edit(Edit::Paint(Stroke {
        head: 1,
        start: 11,
        end: 0,
        strength: 255,
    }))
    .unwrap();
    assert!(!p.can_redo());
    p.edit(Edit::Solo(Some(0))).unwrap();
    assert_eq!(p.scene().mask(), reference().mask);
    p.edit(Edit::Enable {
        layer: 0,
        value: false,
    })
    .unwrap();
    assert_eq!(p.scene().mask(), vec![0; 48]);
    assert!(p.edit(Edit::Solo(Some(5))).is_err());
}

#[test]
#[ignore = "runs the pinned local model; set MODEL_PAINT_PYTHON and MODEL_PAINT_CHECKPOINT"]
fn live_prototype_parity() {
    let oracle = reference();
    let mut worker = Worker::start().unwrap();
    let check = |worker: &mut Worker, p: &Project, expected: &Pairs| {
        let actual = worker.compare(&p.prompts, &p.scene().mask()).unwrap();
        for (a, b) in actual.iter().zip(expected) {
            for (left, right) in [(&a.before, &b.before), (&a.after, &b.after)] {
                assert_eq!(left.text, right.text);
                assert_eq!(left.tokens, right.tokens);
                assert_eq!(left.pieces.concat(), right.text);
                assert_eq!(left.pieces.len(), left.tokens.len());
            }
        }
    };
    let mut p = Project::default();
    assert_eq!(p.prompts, oracle.prompts);
    check(&mut worker, &p, &oracle.baseline);
    p.edit(fade()).unwrap();
    assert_eq!(p.scene().mask(), oracle.mask);
    check(&mut worker, &p, &oracle.painted);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("fade.mps");
    p.save(&file).unwrap();
    p.undo();
    check(&mut worker, &p, &oracle.baseline);
    p.redo();
    check(&mut worker, &p, &oracle.painted);
    drop(worker);
    let mut fresh = Worker::start().unwrap();
    let mut restored = Project::open(&file).unwrap();
    assert_eq!(restored.scene().mask(), oracle.mask);
    check(&mut fresh, &restored, &oracle.painted);
    restored.undo();
    check(&mut fresh, &restored, &oracle.baseline);
    restored.save(&file).unwrap();
    let mut undone = Project::open(&file).unwrap();
    check(&mut fresh, &undone, &oracle.baseline);
    undone.redo();
    check(&mut fresh, &undone, &oracle.painted);
}
