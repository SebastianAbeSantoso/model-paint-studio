use model_paint_studio::{
    neural::{ALPHABET, Document, Role},
    study::{
        CHECKS, DIAGNOSTICS, Family, Interaction, Order, RemixSpec, Session, Stage, Task, View,
        contexts, visible_probes,
    },
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn records(path: &Path) -> Vec<Value> {
    let text = fs::read_to_string(path).unwrap();
    assert!(text.ends_with('\n'));
    text.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn author(task: Task) -> Document {
    let mut document = Document::blank();
    let (group, outputs) = task.rule();
    let categories: Vec<_> = ALPHABET
        .chars()
        .map(|c| usize::from(!group.contains(c)))
        .collect();
    let mut edits = 0;
    let mut start = 0;
    while start < categories.len() {
        let category = categories[start];
        let end = start
            + categories[start..]
                .iter()
                .take_while(|&&c| c == category)
                .count();
        for layer in [0, 1, 3] {
            document
                .layer_mut(layer)
                .paint((category, start), (category, end - 1), 224);
            edits += 1;
        }
        start = end;
    }
    for (expert, outputs) in outputs.into_iter().enumerate() {
        for (row, token) in outputs.into_iter().enumerate() {
            let column = ALPHABET.find(token).unwrap();
            document
                .layer_mut(2 + 2 * expert)
                .paint((column, row), (column, row), 224);
            edits += 1;
        }
    }
    assert_eq!(
        edits,
        if task.family() == Family::Structured {
            10
        } else {
            34
        }
    );
    document
}

#[test]
fn all_orders_balance_position_view_family_and_variant() {
    assert_eq!(Order::ALL.len(), 8);
    for order in Order::ALL {
        let trials = order.trials();
        for task in Task::ALL {
            assert_eq!(trials.iter().filter(|t| t.task == task).count(), 1);
        }
        for view in [View::Canvas, View::Table] {
            for family in [Family::Structured, Family::Unstructured] {
                assert_eq!(
                    trials
                        .iter()
                        .filter(|t| t.view == view && t.task.family() == family)
                        .count(),
                    1
                );
            }
        }
    }
    for position in 0..4 {
        let trials: Vec<_> = Order::ALL
            .into_iter()
            .map(|o| o.trials()[position])
            .collect();
        assert_eq!(trials.iter().filter(|t| t.view == View::Table).count(), 4);
        assert_eq!(
            trials
                .iter()
                .filter(|t| t.task.family() == Family::Structured)
                .count(),
            4
        );
        for task in Task::ALL {
            assert_eq!(trials.iter().filter(|t| t.task == task).count(), 2);
        }
    }
    for task in Task::ALL {
        let table = Order::ALL
            .into_iter()
            .flat_map(Order::trials)
            .filter(|t| t.task == task && t.view == View::Table)
            .count();
        assert_eq!(table, 4);
    }
}

#[test]
fn grading_separates_every_visible_and_unseen_context() {
    let probes = visible_probes();
    assert_eq!(
        probes
            .iter()
            .map(|c| c.index())
            .collect::<std::collections::HashSet<_>>()
            .len(),
        24
    );
    for task in Task::ALL {
        let complete = task.score(&author(task));
        assert_eq!(
            (
                complete.visible_score.correct,
                complete.unseen_score.correct
            ),
            (24, 76)
        );
        let blank = task.score(&Document::blank());
        assert_eq!(
            (blank.visible_score.total, blank.unseen_score.total),
            (24, 76)
        );
        assert!(!blank.passed());
    }
}

#[test]
fn author_handoff_keeps_artifact_hashes_and_remix_stages() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::start(dir.path(), Order::default()).unwrap();
    assert!(session.submit(&Document::blank()).is_err());
    for number in 1..=4 {
        let trial = session.begin_trial().unwrap();
        assert_eq!(trial.number, number);
        session
            .interaction(&Interaction::Probe { slot: 1 })
            .unwrap();
        assert!(
            session
                .interaction(&Interaction::Probe { slot: 25 })
                .is_err()
        );
        assert!(session.submit(&author(trial.task)).unwrap().passed());
    }
    assert!(session.begin_trial().is_err());
    let rows = records(session.path());
    assert_eq!(rows.len(), 13);
    assert_eq!(rows[0]["authoring_protocol"], "category-mapping/1");
    let export = &rows[3];
    assert_eq!(export["task_family"], "structured");
    let filename = export["artifact"]["filename"].as_str().unwrap();
    let path = dir.path().join(filename);
    let original = Document::open(&path).unwrap();
    assert_eq!(original, author(Task::S1));
    let digest = format!("{:x}", Sha256::digest(fs::read(&path).unwrap()));
    assert_eq!(export["artifact"]["sha256"], digest);
    assert_eq!(rows[12]["session_complete"], true);

    let mut remix =
        Session::start_remix(dir.path(), &path, View::Table, RemixSpec::MoveToB).unwrap();
    let (_, _, plan, _) = remix.remix().unwrap();
    let diagnostic = plan.diagnostic();
    let checks = plan.checks();
    assert_eq!(diagnostic.len(), DIAGNOSTICS);
    assert_eq!(checks.len(), CHECKS);
    assert!(
        diagnostic
            .iter()
            .chain(checks.iter())
            .all(|c| !visible_probes().contains(c))
    );
    assert!(diagnostic.iter().all(|c| !checks.contains(c)));
    assert_eq!(checks.iter().filter(|&&c| plan.expected(c).1).count(), 3);
    assert!(
        checks
            .iter()
            .any(|&c| plan.expected(c).0.expert != c.answer(&original).expert)
    );
    assert!(checks.iter().any(|&c| {
        plan.expected(c).1 && plan.expected(c).0.expert == c.answer(&original).expert
    }));
    let understanding = diagnostic.map(|c| c.answer(&original));
    let prediction = checks.map(|c| plan.expected(c).0);
    assert!(remix.submit_prediction(prediction).is_err());
    assert!(remix.submit_remix(&original).is_err());
    assert!(remix.interaction(&Interaction::Undo).is_err());
    assert_eq!(remix.submit_comprehension(understanding).unwrap(), 8);
    assert_eq!(remix.remix().unwrap().0, Stage::Prediction);
    assert!(remix.submit_comprehension(understanding).is_err());
    assert!(remix.submit_remix(&original).is_err());
    assert_eq!(remix.submit_prediction(prediction).unwrap(), 6);
    assert_eq!(remix.remix().unwrap().0, Stage::Execution);
    let mut edited = original.clone();
    for row in 0..2 {
        edited.layer_mut(0).paint((0, row), (0, row), 128);
        edited.layer_mut(0).paint((1, row), (1, row), 224);
    }
    let (_, outputs) = Task::S1.rule();
    for (row, token) in outputs[1].into_iter().enumerate() {
        let column = ALPHABET.find(token).unwrap();
        edited.layer_mut(4).paint((column, row), (column, row), 128);
        let next = (column + 1) % ALPHABET.len();
        edited.layer_mut(4).paint((next, row), (next, row), 224);
    }
    let score = remix.submit_remix(&edited).unwrap();
    assert!(score.passed());
    assert_eq!((score.target_matches, score.control_matches), (70, 30));
    assert_eq!(
        score.unseen_target_matches + score.unseen_control_matches,
        76
    );
    assert_eq!(remix.remix().unwrap().0, Stage::Complete);
    let rows = records(remix.path());
    assert_eq!(rows[0]["remix"]["artifact"]["sha256"], digest);
    assert_eq!(rows[2]["comprehension_correct"], 8);
    assert_eq!(rows[3]["prediction_correct"], 6);
    let remixed_path = dir
        .path()
        .join(rows[4]["artifact"]["filename"].as_str().unwrap());
    assert_eq!(Document::open(&remixed_path).unwrap(), edited);
    assert_eq!(Document::open(&path).unwrap(), original);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["schema"], "five-layer-canvas-table/2");
        assert_eq!(row["sequence"], i);
        assert!(row.get("prompt").is_none() && row.get("text").is_none());
    }

    let blank = dir
        .path()
        .join("artifact-model-paint-study-123456789abc-t1.paintmodel");
    Document::blank().save(&blank).unwrap();
    assert!(Session::start_remix(dir.path(), &blank, View::Canvas, RemixSpec::MoveToB).is_err());
    let wrong_name = dir.path().join("personal-resaved.paintmodel");
    fs::copy(path, &wrong_name).unwrap();
    assert!(
        Session::start_remix(dir.path(), &wrong_name, View::Canvas, RemixSpec::MoveToA).is_err()
    );
    assert_eq!(contexts().count(), 100);
}

#[test]
fn abort_preserves_partial_log_without_a_submission() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::start(dir.path(), Order::default()).unwrap();
    session.begin_trial().unwrap();
    session
        .interaction(&Interaction::LayerSelected { layer: Role::Gate })
        .unwrap();
    session.abort().unwrap();
    session.abort().unwrap();
    assert!(session.next_trial().is_none());
    let rows = records(session.path());
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[3]["event"], "session_aborted");
    assert_eq!(rows[3]["completed_trials"], 0);
}
