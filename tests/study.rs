use model_paint_studio::{
    neural::{Document, Role},
    study::{Interaction, Order, Session, Task, View},
};
use serde_json::Value;
use std::{fs, path::Path};

fn records(path: &Path) -> Vec<Value> {
    let text = fs::read_to_string(path).unwrap();
    assert!(text.ends_with('\n'));
    text.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn orders_pair_each_task_with_both_views() {
    assert_eq!(Order::A.trials()[0].view, View::Canvas);
    assert_eq!(Order::B.trials()[0].view, View::Table);
    assert_eq!(Order::C.trials()[0].task, Task::PredictI);
    assert_eq!(Order::D.trials()[0].task, Task::PredictI);
    for order in Order::ALL {
        let trials = order.trials();
        for task in [Task::RouteB, Task::PredictI] {
            for view in [View::Canvas, View::Table] {
                assert_eq!(
                    trials
                        .iter()
                        .filter(|t| t.task == task && t.view == view)
                        .count(),
                    1
                );
            }
        }
    }
}

fn solve(task: Task, document: &mut Document) -> Interaction {
    match task {
        Task::RouteB => {
            document.layer_mut(0).paint((1, 5), (1, 5), 128);
            Interaction::SetPixels {
                layer: Role::Gate,
                from: (1, 5),
                to: (1, 5),
                pixel: 128,
                changed_cells: 1,
            }
        }
        Task::PredictI => {
            document.layer_mut(4).paint((2, 0), (2, 0), 255);
            Interaction::SetPixels {
                layer: Role::BOut,
                from: (2, 0),
                to: (2, 0),
                pixel: 255,
                changed_cells: 1,
            }
        }
    }
}

#[test]
fn paired_trials_log_actions_and_scores_and_only_finish_once() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::start(dir.path(), Order::D).unwrap();
    assert!(session.interaction(&Interaction::Undo).is_err());
    assert!(session.submit(&Document::example()).is_err());
    for number in 1..=4 {
        let trial = session.begin_trial().unwrap();
        assert_eq!(trial.number, number);
        assert!(session.begin_trial().is_err());
        let mut document = Document::example();
        let initial = trial.task.score(&document);
        assert_eq!(initial.target_matches, 0);
        assert_eq!(initial.control_matches, initial.control_total);
        session
            .interaction(&solve(trial.task, &mut document))
            .unwrap();
        session
            .interaction(&Interaction::Run {
                valid: true,
                steps: 1,
            })
            .unwrap();
        let score = session.submit(&document).unwrap();
        assert!(score.passed());
        assert_eq!(score.target_total + score.control_total, 100);
        assert!(session.submit(&document).is_err());
    }
    assert!(session.begin_trial().is_err());
    session.abort().unwrap();
    let rows = records(session.path());
    assert_eq!(rows.len(), 17);
    assert_eq!(rows[0]["event"], "session_started");
    assert_eq!(rows[0]["order"], "d");
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["schema"], "five-layer-canvas-table/1");
        assert_eq!(row["sequence"], i);
        assert_eq!(row["session_id"], rows[0]["session_id"]);
        assert!(row.get("prompt").is_none());
        assert!(row.get("text").is_none());
        if i > 0 {
            assert!(row["elapsed_ms"].as_u64() >= rows[i - 1]["elapsed_ms"].as_u64());
        }
    }
    assert_eq!(rows[2]["action"], "set_pixels");
    assert_eq!(rows[2]["trial"]["view"], "table");
    assert_eq!(rows[3]["action"], "run");
    assert_eq!(rows[4]["score"]["target_matches"], 5);
    assert_eq!(rows[4]["score"]["control_matches"], 95);
    assert_eq!(rows[4]["session_complete"], false);
    assert_eq!(rows[16]["session_complete"], true);
}

#[test]
fn score_counts_spill_and_abort_keeps_an_independent_partial_log() {
    let dir = tempfile::tempdir().unwrap();
    let mut first = Session::start(dir.path(), Order::A).unwrap();
    let mut second = Session::start(dir.path(), Order::A).unwrap();
    assert_ne!(first.path(), second.path());
    let trial = first.begin_trial().unwrap();
    let mut document = Document::example();
    solve(trial.task, &mut document);
    document.layer_mut(0).paint((1, 6), (1, 6), 128);
    let score = first.submit(&document).unwrap();
    assert_eq!(score.target_matches, 10);
    assert_eq!(score.control_matches, 80);
    assert!(!score.passed());
    first.begin_trial().unwrap();
    first.abort().unwrap();
    first.abort().unwrap();
    second.abort().unwrap();
    let rows = records(first.path());
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[4]["event"], "session_aborted");
    assert_eq!(rows[4]["completed_trials"], 1);
    assert_eq!(rows[4]["trial"]["number"], 2);
    let rows = records(second.path());
    assert_eq!(rows.len(), 2);
    assert!(rows[1]["trial"].is_null());
    assert!(rows[1]["trial_ms"].is_null());
}
