//! Deterministic search for the desktop board. Each row has a spare bit so that
//! the squares and the vertices of the wall lattice share the same stride.
use super::{Coordinate, Direction, Game, Move};

mod network;
mod race;
mod value_v8;
mod weights;
use network::Network;

pub(super) const USE_MODELS: bool = !cfg!(any(feature = "strategy", feature = "paired-eval"));
pub(super) const V8: bool = USE_MODELS && cfg!(feature = "v8");
const VALUE: &Network = if V8 {
    &value_v8::VALUE
} else {
    &weights::VALUE
};

#[cfg(feature = "training")]
pub(super) fn training_rows(game: &Game) -> Vec<(i32, Vec<i32>)> {
    let (layout, pos) = Layout::from_game(game);
    let features = |p: Position| p.race(layout.bridges(p)).into_iter().flatten().collect();
    let mut rows = vec![(-1, features(pos))];
    for mv in pos.actions((pos.right, pos.down)) {
        let child = pos.play(mv);
        if child.terminal(1).is_none() {
            rows.push((
                game.action_for(mv.to_move(), game.blue_turn),
                features(child),
            ));
        }
    }
    rows
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod paired;
#[cfg(feature = "strategy")]
pub(super) mod strategy;
#[cfg(test)]
mod tests;

const WIN: i32 = 30_000;
const INF: i32 = WIN + 1;
const MAX_PLY: usize = 84; // 2 * 7 * 6 internal edges

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Position {
    right: u64, // squares with a free edge to their right
    down: u64,
    us: u8,
    them: u8,
}

#[derive(Clone, Copy)]
struct Layout {
    right: u64,
    down: u64,
    border: u64,
}

// Absolute destination followed by the two direction bits used by do_action.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Action(u8);

impl Action {
    const NONE: Self = Self(255);

    fn to_move(self) -> Move {
        let sq = self.0 / 4;
        let dir = [
            Direction::Up,
            Direction::Left,
            Direction::Down,
            Direction::Right,
        ];
        Move::new(
            Coordinate::new((sq % 8).into(), (sq / 8).into()),
            dir[(self.0 % 4) as usize],
        )
    }

    fn edge(self) -> (u64, u64) {
        let bit = 1u64 << (self.0 / 4);
        match self.0 % 4 {
            0 => (0, bit >> 8),
            1 => (bit >> 1, 0),
            2 => (0, bit),
            _ => (bit, 0),
        }
    }
}

impl Layout {
    fn from_game(game: &Game) -> (Self, Position) {
        let (w, h) = (game.width, game.height);
        let square = |p: Coordinate| (8 * p.y + p.x) as u8;
        let (mut us, mut them) = (square(game.blue_position), square(game.green_position));
        if !game.blue_turn {
            std::mem::swap(&mut us, &mut them);
        }
        let mut pos = Position {
            us,
            them,
            ..Position::default()
        };
        let mut layout = Self {
            right: 0,
            down: 0,
            border: 0,
        };
        for y in 0..=h {
            for x in 0..=w {
                let p = Coordinate::new(x, y);
                let bit = 1 << square(p);
                if x == 0 || x == w || y == 0 || y == h {
                    layout.border |= bit;
                }
                if x + 1 < w && y < h {
                    layout.right |= bit;
                    if game.vertical_walls.get(p).is_empty() {
                        pos.right |= bit;
                    }
                }
                if y + 1 < h && x < w {
                    layout.down |= bit;
                    if game.horizontal_walls.get(p).is_empty() {
                        pos.down |= bit;
                    }
                }
            }
        }
        (layout, pos)
    }

    // Removing an open edge splits a component iff its dual wall would
    // close a cycle. Find *all* such edges with one flood per wall group.
    // The outside rim is one group. An internal loop can also enclose cells.
    fn bridges(&self, pos: Position) -> (u64, u64) {
        let walls = Position {
            right: (self.down ^ pos.down) << 8,
            down: (self.right ^ pos.right) << 1,
            ..Position::default()
        };
        // A new wall can close an interior cycle only if its component
        // already contains a path with at least three edges. Skip groups
        // that have no vertex of degree two or more (isolated walls).
        let (l, r) = (walls.right << 1, walls.right);
        let (u, d) = (walls.down << 8, walls.down);
        let mut pending = (l & r) | (u & d) | ((l | r) & (u | d));
        let mut start = self.border;
        let (mut r, mut d) = (0, 0);
        loop {
            let group = walls.flood(start);
            r |= (group & (group >> 8)) >> 1;
            d |= (group & (group >> 1)) >> 8;
            pending &= !group;
            if pending == 0 {
                return (r & pos.right, d & pos.down);
            }
            start = pending & pending.wrapping_neg();
        }
    }
}

impl Position {
    #[inline(always)]
    fn expand(self, set: u64) -> u64 {
        set | ((set & self.right) << 1)
            | ((set >> 1) & self.right)
            | ((set & self.down) << 8)
            | ((set >> 8) & self.down)
    }

    fn flood(self, mut set: u64) -> u64 {
        loop {
            let next = self.expand(set);
            if set == next {
                return set;
            }
            set = next;
        }
    }

    fn destinations(self) -> u64 {
        let allowed = !(1u64 << self.them);
        let mut set = 1u64 << self.us;
        for _ in 0..3 {
            set = self.expand(set) & allowed;
        }
        set
    }

    fn actions(self, (r, d): (u64, u64)) -> Actions {
        let dest = self.destinations();
        Actions([dest & (d << 8), dest & (r << 1), dest & d, dest & r])
    }

    fn play(self, action: Action) -> Self {
        let (r, d) = action.edge();
        Self {
            right: self.right ^ r,
            down: self.down ^ d,
            us: self.them,
            them: action.0 / 4,
        }
    }

    // Called after placing a bridge wall. The detached component may be
    // unoccupied. Only the two components containing tokens count.
    fn terminal(self, ply: usize) -> Option<i32> {
        let target = 1u64 << self.them;
        let mut mine = 1u64 << self.us;
        loop {
            let next = self.expand(mine);
            if next & target != 0 {
                return None;
            }
            if mine == next {
                break;
            }
            mine = next;
        }
        let other = self.flood(1 << self.them);
        let diff = mine.count_ones() as i32 - other.count_ones() as i32;
        Some(diff.signum() * (WIN - ply as i32))
    }

    // Count open edges inside a connected set, counting each edge once.
    // Subtracting the edges in a spanning tree leaves its cycle rank.
    fn cycles(self, region: u64) -> i32 {
        let horizontal = (region & self.right & (region >> 1)).count_ones();
        let vertical = (region & self.down & (region >> 8)).count_ones();
        (horizontal + vertical) as i32 - region.count_ones() as i32 + 1
    }

    // Each SSE2 lane represents one player's cumulative flood. The same
    // shifts work for both players and crossing the opposing token is forbidden.
    #[cfg(target_arch = "x86_64")]
    fn evaluate(self) -> i32 {
        use std::arch::x86_64::*;

        // SAFETY: SSE2 is part of the x86-64 baseline. No memory is accessed
        // through intrinsics; all masks are in registers.
        unsafe {
            // Exchange the two 64-bit lanes.
            let swap = |x| _mm_shuffle_epi32::<0x4e>(x);
            let low = |x| _mm_cvtsi128_si64(x) as u64;
            let high = |x| low(swap(x));
            let diff = |x| balance(low(x), high(x));
            let union = |x| low(_mm_or_si128(x, swap(x)));
            let r = _mm_set1_epi64x(self.right as i64);
            let d = _mm_set1_epi64x(self.down as i64);
            let mut x = _mm_set_epi64x(1i64 << self.them, 1i64 << self.us);
            let blocked = swap(x);
            let zero = _mm_setzero_si128();
            let (mut px, mut one, mut two, mut three) = (zero, zero, zero, zero);
            let mut step = || {
                let right = _mm_slli_epi64::<1>(_mm_and_si128(x, r));
                let left = _mm_and_si128(_mm_srli_epi64::<1>(x), r);
                let down = _mm_slli_epi64::<8>(_mm_and_si128(x, d));
                let up = _mm_and_si128(_mm_srli_epi64::<8>(x), d);
                let added = _mm_or_si128(_mm_or_si128(right, left), _mm_or_si128(down, up));
                let nx = _mm_andnot_si128(blocked, _mm_or_si128(x, added));
                let ny = swap(nx);
                // Leads of at least one, two and three individual steps.
                one = _mm_or_si128(one, _mm_andnot_si128(ny, nx));
                two = _mm_or_si128(two, _mm_andnot_si128(ny, x));
                three = _mm_or_si128(three, _mm_andnot_si128(ny, px));
                let done = union(x) == union(px);
                px = x;
                x = nx;
                (nx, done)
            };
            let (mut score, mut early, mut first) = (0, zero, true);
            loop {
                let (x1, _) = step();
                let (x2, _) = step();
                let (x3, done) = step();
                if first {
                    score += 4 * (diff(x1) + diff(x2)) + 6 * diff(x3);
                    first = false;
                }
                // A lead at a multiple of three is a lead in whole turns.
                early = _mm_or_si128(early, _mm_andnot_si128(swap(x3), x3));
                if done {
                    score += 12 * union(x3).count_ones() as i32;
                    break;
                }
            }
            // Each reachable cell starts at +12. A full-turn lead
            // raises this to +20 or lowers it to -20.
            score += 8 * low(early).count_ones() as i32 - 32 * high(early).count_ones() as i32;
            let resilience = self.cycles(low(one)) - self.cycles(high(one));
            score + 90 * resilience + 11 * diff(one) + 10 * diff(two) + 14 * diff(three)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn evaluate(self) -> i32 {
        self.scalar_eval()
    }

    #[cfg(any(test, not(target_arch = "x86_64")))]
    fn scalar_eval(self) -> i32 {
        // Race two flood fills, blocking the opposing token. Track both
        // individual steps and whole turns. A square both players can
        // reach on the same turn has extra value to the player on move.
        let (a, b) = (1u64 << self.us, 1u64 << self.them);
        let (mut x, mut y) = (a, b);
        let (mut px, mut py) = (0, 0);
        let (mut won, mut lost) = (0, 0);
        let (mut two, mut two_opp) = (0, 0);
        let (mut three, mut three_opp) = (0, 0);
        let mut claimed = a | b;
        let mut score = 0;
        let mut step = || {
            let nx = self.expand(x) & !b;
            let ny = self.expand(y) & !a;
            // Union masks over all distances. A lead of k steps means
            // we reach the cell at t but they still miss it at t+k-1.
            won |= nx & !ny;
            lost |= ny & !nx;
            two |= x & !ny;
            two_opp |= y & !nx;
            three |= px & !ny;
            three_opp |= py & !nx;
            // The final two steps after the union stops growing suffice
            // to distinguish leads of at least three. Checking this at
            // turn boundaries only repeats bits already in the masks.
            let done = (x | y) == (px | py);
            (px, py) = (x, y);
            (x, y) = (nx, ny);
            (nx, ny, done)
        };
        let mut first = true;
        loop {
            let (x1, y1, _) = step();
            let (x2, y2, _) = step();
            let (x3, y3, done) = step();
            if first {
                score += 4 * (balance(x1, y1) + balance(x2, y2)) + 6 * balance(x3, y3);
                first = false;
            }
            let turn = !claimed;
            score += 20 * balance(x3 & turn, y3 & turn) + 12 * (x3 & y3 & turn).count_ones() as i32;
            if done {
                break;
            }
            claimed = x3 | y3;
        }
        // Every shortest path to a strictly closer cell stays in our
        // region. Independent cycles reward alternate routes through it.
        let resilience = self.cycles(won | a) - self.cycles(lost | b);
        score
            + 90 * resilience
            + 11 * balance(won, lost)
            + 10 * balance(two, two_opp)
            + 14 * balance(three, three_opp)
    }
}

fn balance(x: u64, y: u64) -> i32 {
    x.count_ones() as i32 - y.count_ones() as i32
}

// Four destination sets, one per wall direction. Iteration needs no heap.
struct Actions([u64; 4]);

impl Actions {
    fn remove(&mut self, action: Action) -> bool {
        let mask = &mut self.0[(action.0 % 4) as usize];
        let bit = 1u64 << (action.0 / 4);
        let present = *mask & bit != 0;
        *mask &= !bit;
        present
    }
}

impl Iterator for Actions {
    type Item = Action;
    fn next(&mut self) -> Option<Action> {
        for (dir, set) in self.0.iter_mut().enumerate() {
            if *set != 0 {
                let sq = set.trailing_zeros() as u8;
                *set &= *set - 1;
                return Some(Action(sq * 4 + dir as u8));
            }
        }
        None
    }
}

#[derive(Clone, Copy, Default)]
enum Bound {
    #[default]
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    pos: Position,
    action: Action,
    score: i16,
    depth: u8,
    bound: Bound,
}

impl Position {
    fn index(self, len: usize) -> usize {
        let key = self.down.wrapping_mul(0x9e3779b97f4a7c15)
            ^ self.right.rotate_left(23)
            ^ ((self.us as u64) << 8)
            ^ self.them as u64;
        let hash = (key ^ (key >> 29)).wrapping_mul(0xbf58476d1ce4e5b9);
        (hash >> 32) as usize & (len - 1)
    }
}

struct Search {
    #[cfg(feature = "strategy")]
    study: strategy::Study,
    deadline: Option<std::time::Instant>,
    // Last completed subtree size by absolute move, including PVS rechecks.
    // This is local to one decision and never contributes to a position score.
    root_work: [u64; 7 * 8 * 4],
    // Completed root comparisons only. Never written to the table on abort.
    leader: Option<(i32, Action, u8)>,
    layout: Layout,
    full_width: bool,
    table: Vec<Entry>,
    killers: [[Action; 2]; MAX_PLY + 1],
    // Absolute action by side and reply by (our square, their square).
    // These are ordering hints local to this decision, never score bounds.
    history: [[i32; 7 * 8 * 4]; 2],
    replies: [[Action; 7 * 8]; 7 * 8],
    nodes: u64,
    limit: u64,
}

pub(super) struct Analysis {
    pub mv: Move,
    pub score: i32,
    pub depth: u8,
    pub nodes: u64,
}

impl Search {
    // Keep the old research controls, exact proofs and smaller boards on
    // their original evaluator. The weights only saw live 7x7 positions.
    fn learned(&self) -> bool {
        // Six horizontal edges in each of seven rows, with an 8-bit stride.
        USE_MODELS && !self.full_width && self.layout.right == 0x003f_3f3f_3f3f_3f3f
    }

    fn bonus(&self, ply: usize, mv: Action) -> i32 {
        self.history[ply % 2][mv.0 as usize] * 160 / 1024
    }

    fn remember(&mut self, pos: Position, ply: usize, depth: u8, tried: &[Action]) {
        let winner = *tried.last().unwrap();
        self.replies[pos.us as usize][pos.them as usize] = winner;
        // Reward deep refutations more. Penalize earlier unsuccessful
        // replies by half as much. Gravity keeps each entry in ±1024.
        let reward = (8 * i32::from(depth).pow(2) + 8).min(384);
        for &mv in tried {
            let h = &mut self.history[ply % 2][mv.0 as usize];
            let change = if mv == winner { reward } else { -reward / 2 };
            *h += change - *h * change.abs() / 1024;
        }
    }

    // Stop on the requested budget, propagating cancellation without storing
    // incomplete bounds. Only finished root comparisons can change the move.
    fn negamax(
        &mut self,
        pos: Position,
        depth: u8,
        ply: usize,
        cached: i32,
        mut alpha: i32,
        beta: i32,
    ) -> Option<(i32, Action)> {
        if self.nodes >= self.limit
            || (self.nodes != 0
                && self.nodes & 255 == 0
                && self
                    .deadline
                    .is_some_and(|end| std::time::Instant::now() >= end))
        {
            return None;
        }
        self.nodes += 1;
        let original = alpha;
        let slot = pos.index(self.table.len());
        let mut hash_move = Action::NONE;
        if depth > 0 {
            let entry = self.table[slot];
            // Full position comparison. Every turn removes one edge, so
            // transpositions within this search also have identical ply.
            if entry.pos == pos && entry.depth > 0 {
                let score = i32::from(entry.score);
                hash_move = entry.action;
                if entry.depth >= depth
                    && match entry.bound {
                        Bound::Exact => true,
                        Bound::Lower => score >= beta,
                        Bound::Upper => score <= alpha,
                    }
                {
                    return Some((score, hash_move));
                }
            }
        }

        let learned = self.learned();
        let adaptive = V8 && learned;
        if adaptive && depth == 0 {
            let entry = self.table[slot];
            if entry.depth == 0 && entry.pos == pos {
                return Some((i32::from(entry.score), entry.action));
            }
        }
        let eval = if depth == 0 && !learned {
            // If we have a free neighbour other than the opposing token,
            // we can close that edge from at least one of its endpoints
            // without ending the game. If the edge is a bridge, choose
            // the endpoint on the opponent's side. Otherwise stay put.
            // The static score is then a lower bound on our horizon rule.
            let us = 1u64 << pos.us;
            if pos.expand(us) & !(us | (1u64 << pos.them)) == 0 {
                let mv = pos.actions((pos.right, pos.down)).next().unwrap();
                return Some((-pos.play(mv).terminal(ply + 1).unwrap(), mv));
            }
            let score = if cfg!(feature = "paired-eval") && cached != INF {
                cached
            } else {
                pos.evaluate()
            };
            #[cfg(feature = "strategy")]
            let score = if self.study.policy == strategy::Policy::Risk {
                score + pos.safety(self.layout)
            } else {
                score
            };
            if score >= beta {
                return Some((score, Action::NONE));
            }
            score
        } else {
            0
        };
        let bridges = self.layout.bridges(pos);
        if depth == 0 && !learned && bridges == (0, 0) {
            return Some((eval, Action::NONE));
        }
        let mut actions = pos.actions((pos.right, pos.down));
        let (mut best, mut choice) = (-INF, Action::NONE);
        // Extend the horizon by all immediate cuts. No speculative wall
        // score can outrank a terminal win.
        if bridges != (0, 0) {
            for mv in pos.actions(bridges) {
                if let Some(value) = pos.play(mv).terminal(ply + 1) {
                    actions.remove(mv);
                    let score = -value;
                    #[cfg(feature = "strategy")]
                    if ply == 0 {
                        if let Some(events) = &mut self.study.trace {
                            events.push((
                                depth,
                                mv.0,
                                0,
                                0,
                                alpha,
                                beta,
                                self.nodes,
                                false,
                                Some(score),
                                Some(0),
                            ));
                        }
                    }
                    if score > best {
                        best = score;
                        choice = mv;
                    }
                    if best > 0 || best >= beta {
                        return Some((best, choice));
                    }
                    alpha = alpha.max(best);
                }
            }
        }
        if actions.0 == [0; 4] {
            return Some((best, choice));
        }
        if depth == 0 {
            // v7 defers inference until after immediate cuts. A forced
            // terminal never needs either network.
            let eval = if learned {
                VALUE.score(pos.race(bridges), 200)
            } else {
                eval
            };
            let score = best.max(eval);
            // Only complete horizon results reach this point. Never
            // overwrite a deeper bound or reuse a leaf in a proof.
            if adaptive && self.table[slot].depth == 0 {
                self.table[slot] = Entry {
                    pos,
                    action: choice,
                    score: score as i16,
                    depth: 0,
                    bound: Bound::Exact,
                };
            }
            return Some((score, choice));
        }

        // A nonterminal move survives at least to the opponent's turn.
        // With no direct win, the earliest possible win is three plies away.
        if -WIN + ply as i32 + 2 >= beta {
            return Some((-WIN + ply as i32 + 2, choice));
        }
        if WIN - ply as i32 - 3 <= alpha {
            return Some((WIN - ply as i32 - 3, choice));
        }

        // A failed proof can evict the root entry. Compare the incumbent
        // first even then. Terminal alternatives were scored above.
        if ply == 0 && !self.full_width {
            if let Some((_, incumbent, _)) = self.leader {
                hash_move = incumbent;
            }
        }
        let [killer, second] = self.killers[ply];
        let reply = if adaptive {
            self.replies[pos.us as usize][pos.them as usize]
        } else {
            Action::NONE
        };
        let preferred = [hash_move, reply, killer, second];
        let mut visited = [Action::NONE; 100];
        let mut ordered = [0i32; 100];
        let mut count = 0;
        let mut tried = 0;
        // Try refutations before paying for static ordering. At depth one
        // each child is examined directly, without a second evaluation.
        #[cfg(feature = "strategy")]
        let mut immediate_losses = 0;
        #[cfg(feature = "strategy")]
        let pressure = self.study.policy == strategy::Policy::Pressure
            && !self.full_width
            && (depth >= 9 || (ply == 0 && depth >= 3));
        #[cfg(not(feature = "strategy"))]
        let pressure = false;
        #[cfg(feature = "strategy")]
        let few = self.study.policy == strategy::Policy::Sparse
            && depth >= 3
            && actions.0.iter().map(|m| m.count_ones()).sum::<u32>() <= 10;
        for phase in 0..2 {
            if phase == 0 {
                for mv in preferred {
                    if actions.remove(mv) {
                        ordered[count] = i32::from(mv.0);
                        count += 1;
                    }
                }
            } else {
                count = 0;
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                if depth > 1
                    && ply > 0
                    && !pressure
                    && (cfg!(feature = "paired-eval") || (adaptive && depth < 4))
                {
                    let pack = |mv: Action, score: i32| {
                        let bonus = if adaptive { self.bonus(ply, mv) } else { 0 };
                        ((score - bonus) << 8) | i32::from(mv.0)
                    };
                    while let Some(a) = actions.next() {
                        if let Some(b) = actions.next() {
                            let [x, y] = pos.play(a).evaluate_pair(pos.play(b));
                            ordered[count] = pack(a, x);
                            ordered[count + 1] = pack(b, y);
                            count += 2;
                        } else {
                            ordered[count] = pack(a, pos.play(a).evaluate());
                            count += 1;
                        }
                    }
                }
                for mv in actions.by_ref() {
                    let key = if depth == 1 {
                        0
                    } else if learned && depth >= 4 {
                        // The policy was trained on the opponent-to-move
                        // child, with lower logits for the preferred action.
                        let child = pos.play(mv);
                        weights::POLICY.score(child.race(self.layout.bridges(child)), 175)
                    } else {
                        pos.play(mv).evaluate()
                    };
                    // Compute the exact number of losing replies only for
                    // deep nodes or the root. Never fold it into a cached leaf.
                    #[cfg(feature = "strategy")]
                    let key = if pressure {
                        key + pos.play(mv).safety(self.layout)
                    } else {
                        key
                    };
                    // The incumbent is tried first. Prioritize alternatives
                    // that were expensive to refute in the preceding iteration.
                    // One doubling is worth 70 ordering units. Lower keys go first.
                    let key = if ply == 0 {
                        let work = self.root_work[mv.0 as usize];
                        key - 70 * (work + 1).ilog2() as i32
                    } else if adaptive {
                        key - self.bonus(ply, mv)
                    } else {
                        key
                    };
                    ordered[count] = (key << 8) | i32::from(mv.0);
                    count += 1;
                }
                if depth > 1 || (adaptive && ply > 0) {
                    ordered[..count].sort_unstable();
                }
            }
            for &key in &ordered[..count] {
                let rank = tried;
                #[cfg(feature = "strategy")]
                let rank = rank - immediate_losses;
                // Skip the tail only at shallow interior nodes with a
                // non-losing alternative. Never prune our way to a forced
                // loss. The root and small endgames keep every candidate.
                // A wide window is resolving the actual score of a line.
                // Restrict v8's tail pruning to yes/no cutoff probes.
                let allow_skip = !self.full_width && (!adaptive || beta == alpha + 1);
                #[cfg(feature = "strategy")]
                let allow_skip = allow_skip && self.study.policy != strategy::Policy::NoTail;
                // At the final interior ply history ranks the remaining
                // replies. Keep looking if all moves lose by force.
                if adaptive
                    && allow_skip
                    && phase == 1
                    && ply > 0
                    && depth == 1
                    && rank >= 6
                    && best.abs() < WIN - MAX_PLY as i32
                {
                    break;
                }
                if phase == 1
                    && allow_skip
                    && ply > 0
                    && (2..=6).contains(&depth)
                    && rank >= (depth as usize + 1)
                    && best.abs() < WIN - MAX_PLY as i32
                    && ((key >> 8) - (ordered[0] >> 8) > 50 * i32::from(depth) - 15
                        || rank >= (depth as usize * depth as usize + 2))
                {
                    break;
                }
                let mv = Action(key as u8);
                let child = pos.play(mv);
                let before = self.nodes;
                #[cfg(feature = "strategy")]
                if ply == 0 {
                    if let Some(events) = &mut self.study.trace {
                        events.push((
                            depth,
                            mv.0,
                            tried + 1,
                            0,
                            alpha,
                            beta,
                            before,
                            false,
                            None,
                            None,
                        ));
                    }
                }
                let mut value;
                if tried == 0 {
                    value = -self
                        .negamax(child, depth - 1, ply + 1, INF, -beta, -alpha)?
                        .0;
                } else {
                    // Reduce in pairs: evaluations at odd and even horizons
                    // differ substantially because the last mover can run
                    // three steps. Recheck improvements at full depth.
                    // Search more root alternatives at full depth. Inside
                    // the tree spend the saved nodes on the leading lines.
                    let rank = if ply == 0 {
                        rank.saturating_sub(4)
                    } else if adaptive && beta > alpha + 1 {
                        // Give two more alternatives full depth when
                        // resolving the principal variation.
                        rank.saturating_sub(2)
                    } else {
                        rank
                    };
                    let allow_reduction = !self.full_width;
                    #[cfg(feature = "strategy")]
                    let allow_reduction =
                        allow_reduction && self.study.policy != strategy::Policy::NoReduction;
                    let reduction: u8 = if !allow_reduction {
                        0
                    } else if rank >= 10 && depth >= 7 {
                        6
                    } else if rank >= 5 && depth >= 5 {
                        4
                    } else if rank >= 2 && depth >= 3 {
                        2
                    } else {
                        0
                    };
                    #[cfg(feature = "strategy")]
                    let reduction = if reduction > 0 {
                        use strategy::Policy;
                        match self.study.policy {
                            Policy::Sparse if few => 0,
                            Policy::Bound
                                if (best <= -WIN + MAX_PLY as i32
                                    || (beta == alpha + 1
                                        && alpha.abs() >= WIN - MAX_PLY as i32)) =>
                            {
                                0
                            }
                            Policy::Contour
                                if phase == 1
                                    && depth >= 4
                                    && ply > 0
                                    && (key >> 8) - (ordered[0] >> 8) <= 45 =>
                            {
                                reduction - 2
                            }
                            Policy::Contact if depth >= 4 => {
                                let new = self.layout.bridges(child);
                                let next = Position {
                                    us: child.them,
                                    them: child.us,
                                    ..child
                                };
                                if next
                                    .actions((new.0 & !bridges.0, new.1 & !bridges.1))
                                    .any(|a| next.play(a).terminal(1).is_some_and(|v| v < 0))
                                {
                                    reduction - 2
                                } else {
                                    reduction
                                }
                            }
                            _ => reduction,
                        }
                    } else {
                        0
                    };
                    #[cfg(feature = "strategy")]
                    if ply == 0 {
                        if let Some(events) = &mut self.study.trace {
                            events.last_mut().unwrap().3 = reduction;
                        }
                    }
                    // Only phase 1 at non-root depth > 1 has an unadjusted
                    // static score. Reuse it if reduction reaches the horizon.
                    let hint = if cfg!(feature = "paired-eval")
                        && phase == 1
                        && depth > 1
                        && !pressure
                        && ply > 0
                    {
                        key >> 8
                    } else {
                        INF
                    };
                    value = -self
                        .negamax(
                            child,
                            depth - 1 - reduction,
                            ply + 1,
                            hint,
                            -alpha - 1,
                            -alpha,
                        )?
                        .0;
                    if reduction != 0 && value > alpha {
                        #[cfg(feature = "strategy")]
                        if ply == 0 {
                            if let Some(events) = &mut self.study.trace {
                                events.last_mut().unwrap().7 = true;
                            }
                        }
                        value = -self
                            .negamax(child, depth - 1, ply + 1, INF, -alpha - 1, -alpha)?
                            .0;
                    }
                    if value > alpha && value < beta {
                        value = -self
                            .negamax(child, depth - 1, ply + 1, INF, -beta, -alpha)?
                            .0;
                    }
                }
                #[cfg(feature = "strategy")]
                if self.study.policy == strategy::Policy::Shield
                    && !self.full_width
                    && value <= -WIN + ply as i32 + 2
                {
                    // Do not spend the full-depth quota on a move that
                    // immediately loses. Only adjust heuristic ranks.
                    immediate_losses += 1;
                }
                if ply == 0 {
                    #[cfg(feature = "strategy")]
                    if let Some(events) = &mut self.study.trace {
                        let event = events.last_mut().unwrap();
                        event.8 = Some(value);
                        event.9 = Some(self.nodes - before);
                    }
                    self.root_work[mv.0 as usize] = self.nodes - before;
                    #[cfg(feature = "strategy")]
                    if tried == 0 && value <= -WIN + 10 {
                        self.insure(pos, mv, value, depth);
                    }
                }
                if adaptive {
                    visited[tried] = mv;
                }
                tried += 1;
                if value > best {
                    best = value;
                    choice = mv;
                }
                // Only a finished comparison can replace the incumbent.
                // An immediate draw may itself be either contender. A losing
                // line cannot establish a loss before all replies are in.
                if ply == 0
                    && !self.full_width
                    && hash_move != Action::NONE
                    && choice != hash_move
                    && best > -WIN + MAX_PLY as i32
                {
                    self.leader = Some((best, choice, depth));
                }
                alpha = alpha.max(best);
                if alpha >= beta {
                    if adaptive {
                        self.remember(pos, ply, depth, &visited[..tried]);
                    }
                    if mv != killer {
                        self.killers[ply] = [mv, killer];
                    }
                    break;
                }
            }
            if alpha >= beta {
                break;
            }
        }
        let bound = if best <= original {
            Bound::Upper
        } else if best >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        // Preserve expensive deep entries against shallow bound collisions.
        if self.table[slot].depth <= depth + 2 || matches!(bound, Bound::Exact) {
            self.table[slot] = Entry {
                pos,
                action: choice,
                score: best as i16,
                depth,
                bound,
            };
        }
        Some((best, choice))
    }
}

fn root(game: &Game, limit: u64) -> Result<(Search, Position, u8, i32), &'static str> {
    if !(2..=7).contains(&game.width) || !(2..=7).contains(&game.height) {
        return Err("Search supports boards with 2 to 7 rows and columns");
    }
    if limit < 1024 {
        return Err("Search requires at least 1024 nodes");
    }
    let (layout, pos) = Layout::from_game(game);
    let active = pos.flood(1 << pos.us);
    if active & (1 << pos.them) == 0 {
        return Err("Game already over");
    }
    // Edges in empty pockets are permanently unreachable. Close endgames
    // use full-width search, with the same deterministic budget.
    let remaining = ((active & pos.right).count_ones() + (active & pos.down).count_ones()) as u8;
    let cycles = pos.cycles(active);
    let search = Search {
        #[cfg(feature = "strategy")]
        study: strategy::Study::default(),
        deadline: None,
        root_work: [0; 7 * 8 * 4],
        leader: None,
        full_width: remaining <= 12,
        layout,
        table: vec![
            Entry::default();
            (limit.clamp(1024, 1 << 22) as usize).next_power_of_two() / 4
        ],
        killers: [[Action::NONE; 2]; MAX_PLY + 1],
        history: [[0; 7 * 8 * 4]; 2],
        replies: [[Action::NONE; 7 * 8]; 7 * 8],
        nodes: 0,
        limit,
    };
    Ok((search, pos, remaining, cycles))
}

// Each turn removes at least one active edge. At this depth every path
// ends at a terminal, so heuristics only order moves. A narrow window
// proves W/D/L without optimizing mate distances. The table must contain
// no bounds from a selective search.
pub(super) fn solve(
    game: &Game,
    limit: u64,
    switch_turn: bool,
    distance: bool,
) -> Result<Option<(Move, i32, u64, Option<u8>)>, &'static str> {
    let (mut search, mut pos, remaining, _) = root(game, limit)?;
    if switch_turn {
        std::mem::swap(&mut pos.us, &mut pos.them);
    }
    search.full_width = true;
    let bound = if distance { INF } else { 1 };
    let answer = search.negamax(pos, remaining, 0, INF, -bound, bound);
    Ok(answer.map(|(score, action)| {
        let plies = (distance && score != 0).then(|| (WIN - score.abs()) as u8);
        (action.to_move(), score.signum(), search.nodes, plies)
    }))
}

// Decide a bounded tactical question using a fresh full-width search. The
// final ply is already handled by the immediate-cut scan at depth zero.
// Nonterminal evaluations are strictly inside the mate band and cannot
// satisfy this window. A negative answer says nothing beyond the horizon.
pub(super) fn can_force_win(
    game: &Game,
    limit: u64,
    plies: u8,
    opponent: bool,
) -> Result<Option<(bool, u64)>, &'static str> {
    if !(1..=MAX_PLY as u8).contains(&plies) {
        return Err("Expected a horizon of 1 to 84 plies");
    }
    let (mut search, pos, remaining, _) = root(game, limit)?;
    search.full_width = true;
    let horizon = plies.min(remaining);
    let threshold = WIN - i32::from(horizon);
    let alpha = if opponent { -threshold } else { threshold - 1 };
    let result = search.negamax(pos, horizon - 1, 0, INF, alpha, alpha + 1);
    Ok(result.map(|(score, _)| {
        let forced = if opponent {
            score <= alpha
        } else {
            score > alpha
        };
        (forced, search.nodes)
    }))
}

pub(super) fn analyse(game: &Game, limit: u64) -> Result<Analysis, &'static str> {
    run(game, limit, None).map(|(answer, _)| answer)
}

pub(super) fn run(
    game: &Game,
    limit: u64,
    clock: Option<(std::time::Instant, std::time::Duration)>,
) -> Result<(Analysis, u8), &'static str> {
    let (mut search, pos, remaining, cycles) = root(game, limit)?;
    deepen(&mut search, pos, remaining, cycles, clock)
}

fn deepen(
    search: &mut Search,
    pos: Position,
    remaining: u8,
    cycles: i32,
    clock: Option<(std::time::Instant, std::time::Duration)>,
) -> Result<(Analysis, u8), &'static str> {
    let limit = search.limit;
    // A timed search uses the same table capacity as the 4M reference.
    // There is no node ceiling. Always finish the tiny first iteration.
    let end = clock.map(|(start, span)| start + span);
    let ceiling = if end.is_some() { u64::MAX } else { limit };
    search.limit = ceiling;
    search.deadline = end;
    let mut completed = 0;
    for depth in 1..=remaining {
        if depth > 1 && end.is_some_and(|t| std::time::Instant::now() >= t) {
            break;
        }
        // Depth one has no selective pruning and provides a fallback.
        // Try a direct proof with a fraction of the same node budget.
        if depth == 2 && limit >= 10_000 && (remaining <= 36 || cycles <= 3) {
            search.full_width = true;
            search.limit = if end.is_some() { ceiling } else { limit / 4 };
            search.deadline = clock.map(|(start, span)| start + span / 4);
            let proof = search.negamax(pos, remaining, 0, INF, -INF, INF);
            search.limit = ceiling;
            search.deadline = end;
            search.full_width = remaining <= 12;
            if let Some((score, action)) = proof {
                completed = remaining;
                search.leader = Some((score, action, remaining));
                break;
            }
        }
        let Some((score, action)) = search.negamax(pos, depth, 0, INF, -INF, INF) else {
            // A verified short-loss escape is a fallback for this interrupted
            // iteration only. Its static estimate is not a mate or draw claim.
            #[cfg(feature = "strategy")]
            if let (Some((_, held, previous)), Some((refuted, spare, checked, horizon))) =
                (search.leader, search.study.alternative)
            {
                if held == refuted && checked == depth && previous < depth {
                    search.study.activation = Some((refuted, spare, horizon));
                    search.leader = Some((-pos.play(spare).evaluate(), spare, previous));
                }
            }
            // A completed head-to-head comparison may have improved the
            // last iteration. Unfinished siblings never enter the table.
            break;
        };
        search.leader = Some((score, action, depth));
        completed = depth;
        if score.abs() >= WIN - MAX_PLY as i32 {
            break;
        }
    }
    let (score, action, depth) = search.leader.ok_or("No completed iteration")?;
    Ok((
        Analysis {
            mv: action.to_move(),
            score,
            depth,
            nodes: search.nodes,
        },
        completed,
    ))
}
