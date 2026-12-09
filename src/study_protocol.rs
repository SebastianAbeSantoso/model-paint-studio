use crate::neural::{ALPHABET, Document};
use serde::Serialize;

pub const SYMBOLS: usize = ALPHABET.len();
pub const CONTEXTS: usize = SYMBOLS * SYMBOLS;
pub const VISIBLE: usize = 24;
pub const DIAGNOSTICS: usize = 8;
pub const CHECKS: usize = 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Context(usize);

impl Context {
    pub fn index(self) -> usize {
        self.0
    }
    pub fn text(self) -> String {
        [symbol(self.0 / SYMBOLS), symbol(self.0 % SYMBOLS)]
            .into_iter()
            .collect()
    }
    pub fn answer(self, document: &Document) -> Answer {
        let run = document
            .run(&self.text(), 1)
            .expect("two-symbol study context");
        Answer {
            expert: run.first.expert,
            next: run.first.next,
        }
    }
}

pub fn contexts() -> impl Iterator<Item = Context> {
    (0..CONTEXTS).map(Context)
}

pub fn visible_probes() -> [Context; VISIBLE] {
    std::array::from_fn(|i| {
        let row = i % SYMBOLS;
        let column = (row + 3 * (i / SYMBOLS)) % SYMBOLS;
        Context(row * SYMBOLS + column)
    })
}

fn is_visible(context: Context) -> bool {
    visible_probes().contains(&context)
}

fn symbol(index: usize) -> char {
    char::from(ALPHABET.as_bytes()[index])
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Answer {
    pub expert: char,
    pub next: char,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    Structured,
    Unstructured,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    S1,
    S2,
    U1,
    U2,
}

impl Task {
    pub const ALL: [Self; 4] = [Self::S1, Self::S2, Self::U1, Self::U2];

    pub fn family(self) -> Family {
        match self {
            Self::S1 | Self::S2 => Family::Structured,
            Self::U1 | Self::U2 => Family::Unstructured,
        }
    }

    // Each variant has two five-symbol input categories and two distinct outputs per expert.
    // Contiguous and interleaved variants differ in where those rows appear in the editor.
    pub fn rule(self) -> (&'static str, [[char; 2]; 2]) {
        match self {
            Self::S1 => ("aeiou", [['a', 'o'], ['u', 'c']]),
            Self::S2 => ("bcdfg", [['i', 'b'], ['e', 'g']]),
            Self::U1 => ("aiucf", [['e', 'c'], ['o', 'd']]),
            Self::U2 => ("eobdg", [['u', 'g'], ['a', 'f']]),
        }
    }

    pub fn instructions(self) -> String {
        let (group, [[a_in, a_out], [b_in, b_out]]) = self.rule();
        format!(
            "Route to A when the previous symbol is in {group}, and to B otherwise. When the last symbol is in {group}, predict {a_in} in A or {b_in} in B. For all other last symbols, predict {a_out} in A or {b_out} in B."
        )
    }

    pub fn expected(self, context: Context) -> Answer {
        let (group, outputs) = self.rule();
        let expert_b = !group.contains(symbol(context.0 / SYMBOLS));
        let outside = !group.contains(symbol(context.0 % SYMBOLS));
        Answer {
            expert: if expert_b { 'B' } else { 'A' },
            next: outputs[usize::from(expert_b)][usize::from(outside)],
        }
    }

    pub fn score(self, document: &Document) -> Score {
        score(document, |context| (self.expected(context), true))
    }
}

fn shifted(token: char, shift: i8) -> char {
    let index = ALPHABET.find(token).expect("alphabet output");
    symbol((index as i8 + shift).rem_euclid(SYMBOLS as i8) as usize)
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct Count {
    pub correct: usize,
    pub total: usize,
}

impl Count {
    fn add(&mut self, correct: bool) {
        self.total += 1;
        self.correct += usize::from(correct);
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct Score {
    pub visible_score: Count,
    pub unseen_score: Count,
    pub target_matches: usize,
    pub target_total: usize,
    pub control_matches: usize,
    pub control_total: usize,
    pub unseen_target_matches: usize,
    pub unseen_target_total: usize,
    pub unseen_control_matches: usize,
    pub unseen_control_total: usize,
}

impl Score {
    pub fn passed(self) -> bool {
        self.visible_score.correct == self.visible_score.total
            && self.unseen_score.correct == self.unseen_score.total
    }
}

fn score(document: &Document, expected: impl Fn(Context) -> (Answer, bool)) -> Score {
    let mut result = Score::default();
    for context in contexts() {
        let (answer, target) = expected(context);
        let correct = context.answer(document) == answer;
        let visible = is_visible(context);
        if visible {
            &mut result.visible_score
        } else {
            &mut result.unseen_score
        }
        .add(correct);
        let (matches, total) = if target {
            (&mut result.target_matches, &mut result.target_total)
        } else {
            (&mut result.control_matches, &mut result.control_total)
        };
        *matches += usize::from(correct);
        *total += 1;
        if !visible {
            let (matches, total) = if target {
                (
                    &mut result.unseen_target_matches,
                    &mut result.unseen_target_total,
                )
            } else {
                (
                    &mut result.unseen_control_matches,
                    &mut result.unseen_control_total,
                )
            };
            *matches += usize::from(correct);
            *total += 1;
        }
    }
    result
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RemixSpec {
    #[default]
    MoveToB,
    MoveToA,
}

impl RemixSpec {
    pub const ALL: [Self; 2] = [Self::MoveToB, Self::MoveToA];

    pub fn label(self) -> &'static str {
        match self {
            Self::MoveToB => "Move two A routes to B and advance B's outputs",
            Self::MoveToA => "Move two B routes to A and move A's outputs back",
        }
    }
}

pub struct RemixPlan {
    original: [Answer; CONTEXTS],
    destination: char,
    moves: [usize; 2],
    reference: usize,
    shift: i8,
    diagnostic: [Context; DIAGNOSTICS],
    checks: [Context; CHECKS],
}

impl RemixPlan {
    pub fn new(document: &Document, spec: RemixSpec) -> Result<Self, String> {
        let (from, destination, shift) = match spec {
            RemixSpec::MoveToB => ('A', 'B', 1),
            RemixSpec::MoveToA => ('B', 'A', -1),
        };
        let original: [Answer; CONTEXTS] =
            std::array::from_fn(|index| Context(index).answer(document));
        let rows =
            |expert| (0..SYMBOLS).filter(move |row| original[row * SYMBOLS].expert == expert);
        let mut source = rows(from);
        let (Some(first), Some(second), Some(_), Some(reference)) = (
            source.next(),
            source.next(),
            source.next(),
            rows(destination).next(),
        ) else {
            return Err("This remix needs at least three routes into its source expert and one into its destination.".into());
        };
        let moves = [first, second];
        let held = || contexts().filter(|context| !is_visible(*context));
        let moved = |context: Context| moves.contains(&(context.0 / SYMBOLS));
        let destination_context = |context: Context| original[context.0].expert == destination;
        let moved_contexts: Vec<_> = held().filter(|c| moved(*c)).collect();
        let destination_contexts: Vec<_> = held().filter(|c| destination_context(*c)).collect();
        let control_contexts: Vec<_> = held()
            .filter(|c| !moved(*c) && !destination_context(*c))
            .collect();
        let moved_samples = sample::<3>(&moved_contexts);
        let destination_samples = sample::<4>(&destination_contexts);
        let control_samples = sample::<7>(&control_contexts);
        let diagnostic = [
            moved_samples[0],
            control_samples[0],
            destination_samples[0],
            control_samples[2],
            moved_samples[2],
            control_samples[4],
            destination_samples[2],
            control_samples[6],
        ];
        let checks = [
            moved_samples[1],
            control_samples[1],
            destination_samples[1],
            control_samples[3],
            destination_samples[3],
            control_samples[5],
        ];
        Ok(Self {
            original,
            destination,
            moves,
            reference,
            shift,
            diagnostic,
            checks,
        })
    }

    pub fn instructions(&self) -> String {
        let [first, second] = self.moves.map(symbol);
        let destination = self.destination;
        let shift = self.shift;
        let preserved = if destination == 'A' { 'B' } else { 'A' };
        format!(
            "Route previous symbols {first} and {second} to expert {destination}. For each last symbol, shift {destination}'s original next symbol by {shift:+} in {ALPHABET}, wrapping at the ends. Keep the other routes and expert {preserved}'s predictions."
        )
    }

    pub fn diagnostic(&self) -> [Context; DIAGNOSTICS] {
        self.diagnostic
    }
    pub fn checks(&self) -> [Context; CHECKS] {
        self.checks
    }

    pub fn comprehension(&self, guesses: [Answer; DIAGNOSTICS]) -> usize {
        self.diagnostic
            .into_iter()
            .zip(guesses)
            .filter(|(context, guess)| self.original[context.0] == *guess)
            .count()
    }

    pub fn prediction(&self, guesses: [Answer; CHECKS]) -> usize {
        self.checks
            .into_iter()
            .zip(guesses)
            .filter(|(context, guess)| self.expected(*context).0 == *guess)
            .count()
    }

    pub fn expected(&self, context: Context) -> (Answer, bool) {
        let before = self.original[context.0];
        if self.moves.contains(&(context.0 / SYMBOLS)) || before.expert == self.destination {
            let last = context.0 % SYMBOLS;
            (
                Answer {
                    expert: self.destination,
                    next: shifted(
                        self.original[self.reference * SYMBOLS + last].next,
                        self.shift,
                    ),
                },
                true,
            )
        } else {
            (before, false)
        }
    }

    pub fn score(&self, document: &Document) -> Score {
        score(document, |context| self.expected(context))
    }
}

fn sample<const N: usize>(candidates: &[Context]) -> [Context; N] {
    // The routing prerequisite leaves at least seven held-out cells in each relevant row.
    std::array::from_fn(|index| candidates[index * (candidates.len() - 1) / (N - 1)])
}
