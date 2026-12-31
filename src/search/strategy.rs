//! Opt-in experiments. Do not change the default Expert policy or proof APIs.
use super::*;
use std::time::{Duration, Instant};

#[derive(Default, Copy, Clone, PartialEq)]
pub(crate) enum Policy {
    #[default]
    Base,
    Shield,
    Pressure,
    Risk,
    NoTail,
    NoReduction,
    Escape,
    LateEscape,
    Sparse,
    Contact,
    Contour,
    Bound,
}

impl Policy {
    pub(crate) fn parse(name: &str) -> Result<Self, &'static str> {
        match name {
            "base" => Ok(Self::Base),
            "shield" => Ok(Self::Shield),
            "pressure" => Ok(Self::Pressure),
            "risk" => Ok(Self::Risk),
            "no-tail" => Ok(Self::NoTail),
            "no-reduction" => Ok(Self::NoReduction),
            "escape" => Ok(Self::Escape),
            "late-escape" => Ok(Self::LateEscape),
            "sparse" => Ok(Self::Sparse),
            "contact" => Ok(Self::Contact),
            "contour" => Ok(Self::Contour),
            "bound" => Ok(Self::Bound),
            _ => Err("Unknown study policy"),
        }
    }
}

// Root comparisons only. The last two fields are absent if the budget ran out.
pub(crate) type Event = (
    u8,
    u8,
    usize,
    u8,
    i32,
    i32,
    u64,
    bool,
    Option<i32>,
    Option<u64>,
);

#[derive(Default)]
pub(super) struct Study {
    pub policy: Policy,
    pub trace: Option<Vec<Event>>,
    pub proof_nodes: u64,
    pub alternative: Option<(Action, Action, u8, u8)>,
    pub activation: Option<(Action, Action, u8)>,
    pub midpoint: Option<Instant>,
}

impl Position {
    fn losses(self, layout: Layout) -> i32 {
        let bridges = layout.bridges(self);
        let mut lost = 0;
        for action in self.actions((self.right, self.down)) {
            let next = self.play(action);
            let (r, d) = action.edge();
            if r & bridges.0 != 0 || d & bridges.1 != 0 {
                if let Some(value) = next.terminal(1) {
                    lost += i32::from(value > 0);
                    continue;
                }
            }
            for reply in next.actions(layout.bridges(next)) {
                if next.play(reply).terminal(2).is_some_and(|value| value < 0) {
                    lost += 1;
                    break;
                }
            }
        }
        lost
    }

    // Favor a player with fewer immediately losing options. The hypothetical
    // other turn is used only as a feature. A pass is never a legal child.
    pub(super) fn safety(self, layout: Layout) -> i32 {
        let flipped = Self {
            us: self.them,
            them: self.us,
            ..self
        };
        20 * (flipped.losses(layout) - self.losses(layout))
    }
}

pub(crate) fn features(game: &Game) -> Result<(i32, i32, i32), &'static str> {
    let (s, p, _, _) = root(game, 1024)?;
    let flip = Position {
        us: p.them,
        them: p.us,
        ..p
    };
    Ok((p.evaluate(), p.losses(s.layout), flip.losses(s.layout)))
}

pub(crate) fn timed(
    game: &Game,
    ns: u64,
    policy: Policy,
    start: Instant,
) -> Result<(Analysis, u8), &'static str> {
    if !(1..=86_400_000_000_000).contains(&ns)
        || matches!(policy, Policy::Risk | Policy::NoTail | Policy::NoReduction)
    {
        return Err("Invalid duration or offline-only leaf experiment");
    }
    let (mut search, pos, remaining, cycles) = root(game, 4_000_000)?;
    search.study.policy = policy;
    search.study.midpoint = Some(start + Duration::from_nanos(ns) / 2);
    deepen(
        &mut search,
        pos,
        remaining,
        cycles,
        Some((start, Duration::from_nanos(ns))),
    )
}

pub(crate) type Probe = (Option<(i32, i32, u8)>, u64, Vec<Event>);

pub(crate) fn inspect(
    game: &Game,
    depth: u8,
    nodes: u64,
    full: bool,
    policy: Policy,
    trace: bool,
    clock_table: bool,
) -> Result<Probe, &'static str> {
    if depth > MAX_PLY as u8 || (depth == 0 && full) {
        return Err("Use depth 1..84 for matched depth or 0 for the deployed budget policy");
    }
    if nodes < 1024 {
        return Err("Search requires at least 1024 nodes");
    }
    // Isolate variation in table capacity when replaying wall-clock logs at
    // the observed node count. This cannot reproduce wall-clock interruptions.
    let (mut s, pos, remaining, cycles) = root(game, if clock_table { 4_000_000 } else { nodes })?;
    s.limit = nodes;
    s.study.policy = policy;
    if trace {
        s.study.trace = Some(Vec::new());
    }
    let answer = if depth == 0 {
        let (a, _) = deepen(&mut s, pos, remaining, cycles, None)?;
        Some((game.action_for(a.mv, game.blue_turn), a.score, a.depth))
    } else {
        // Matched depth, no preliminary endgame proof, no partial answers.
        // Full width still uses sound alpha-beta cutoffs and a fresh table.
        s.full_width |= full;
        let mut result = None;
        for d in 1..=depth.min(remaining) {
            let Some((value, mv)) = s.negamax(pos, d, 0, INF, -INF, INF) else {
                result = None;
                break;
            };
            s.leader = Some((value, mv, d));
            result = Some((game.action_for(mv.to_move(), game.blue_turn), value, d));
            if value.abs() >= WIN - MAX_PLY as i32 {
                break;
            }
        }
        result
    };
    let mut rows = s.study.trace.unwrap_or_default();
    for t in &mut rows {
        t.1 = game.action_for(Action(t.1).to_move(), game.blue_turn) as u8;
    }
    Ok((answer, s.nodes, rows))
}

// Two independent, finite-horizon tests. The score from a selective search
// merely triggers the check. Never replace a move on an unverified claim.
impl Search {
    pub(super) fn insure(&mut self, pos: Position, mv: Action, value: i32, depth: u8) {
        if self.full_width
            || !matches!(self.study.policy, Policy::Escape | Policy::LateEscape)
            || (self.study.policy == Policy::LateEscape
                && self
                    .study
                    .midpoint
                    .map_or_else(|| self.nodes < self.limit / 2, |t| Instant::now() < t))
            || !matches!(self.leader, Some((_, a, _)) if a == mv)
            || !(-WIN + 2..=-WIN + 10).contains(&value)
        {
            return;
        }
        self.study.alternative = None;
        let horizon = (WIN + value) as u8;
        let budget = self.limit.saturating_sub(self.nodes).min(
            (self.limit / 5)
                .min(400_000)
                .saturating_sub(self.study.proof_nodes),
        );
        if budget < 1024 || self.deadline.is_some_and(|end| Instant::now() >= end) {
            return;
        }
        let mut proof = Search {
            deadline: self.deadline,
            full_width: true,
            study: Study::default(),
            layout: self.layout,
            killers: [[Action::NONE; 2]; MAX_PLY + 1],
            history: [[0; 7 * 8 * 4]; 2],
            replies: [[Action::NONE; 7 * 8]; 7 * 8],
            table: vec![Entry::default(); 65536],
            nodes: 0,
            limit: budget,
            leader: None,
            root_work: [0; 7 * 8 * 4],
        };
        let threshold = WIN - i32::from(horizon);
        // The child is at ply one. Depth zero includes the terminal cut scan.
        let mut loses = |candidate| {
            proof
                .negamax(
                    pos.play(candidate),
                    horizon - 2,
                    1,
                    INF,
                    threshold - 1,
                    threshold,
                )
                .map(|(score, _)| score >= threshold)
        };
        if loses(mv) == Some(true) {
            // Largest previously searched alternatives first. A nonzero work
            // entry is necessarily a nonterminal legal root move here.
            let mut alternatives: Vec<_> = pos
                .actions((pos.right, pos.down))
                .filter(|&a| a != mv && self.root_work[a.0 as usize] != 0)
                .collect();
            alternatives
                .sort_unstable_by_key(|a| (std::cmp::Reverse(self.root_work[a.0 as usize]), a.0));
            for action in alternatives.into_iter().take(3) {
                match loses(action) {
                    Some(false) => {
                        self.study.alternative = Some((mv, action, depth, horizon));
                        break;
                    }
                    Some(true) => {}
                    None => break,
                }
            }
        }
        self.nodes += proof.nodes;
        self.study.proof_nodes += proof.nodes;
    }
}

pub(crate) type EscapeReview = ((i32, i32, u8, u64), u64, Option<(i32, i32, u8)>);

pub(crate) fn review_escape(
    game: &Game,
    nodes: u64,
    late: bool,
) -> Result<EscapeReview, &'static str> {
    if nodes < 1024 {
        return Err("Search requires at least 1024 nodes");
    }
    let (mut s, pos, remaining, cycles) = root(game, 4_000_000)?;
    s.limit = nodes;
    s.study.policy = if late {
        Policy::LateEscape
    } else {
        Policy::Escape
    };
    let (a, _) = deepen(&mut s, pos, remaining, cycles, None)?;
    let convert = |mv| game.action_for(mv, game.blue_turn);
    let fallback = s
        .study
        .activation
        .map(|(old, new, limit)| (convert(old.to_move()), convert(new.to_move()), limit));
    Ok((
        (convert(a.mv), a.score, a.depth, a.nodes),
        s.study.proof_nodes,
        fallback,
    ))
}
