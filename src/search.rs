//! Deterministic search for the desktop board. Each row has a spare bit so that
//! the squares and the vertices of the wall lattice share the same stride.
use super::{Coordinate, Direction, Game, Move};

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

    fn evaluate(self) -> i32 {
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
        // A junction has at least three open incident edges. Count it
        // only for the player who can reach it a whole turn earlier.
        let (l, r) = (self.right << 1, self.right);
        let (u, d) = (self.down << 8, self.down);
        let junctions = (l & r & (u | d)) | (u & d & (l | r));
        let mut score = 40 * balance(a & junctions, b & junctions);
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
            let gates = turn & junctions;
            score += 40 * balance(x3 & gates, y3 & gates);
            score += 20 * balance(x3 & turn, y3 & turn) + 12 * (x3 & y3 & turn).count_ones() as i32;
            if done {
                break;
            }
            claimed = x3 | y3;
        }
        // The union stops growing before each player has explored their
        // whole side. Finish the two floods with the opposing token blocked.
        // The difference is exactly the net size of the pockets behind the
        // occupied articulation points. Discount that apparent territory:
        // leaving the bottleneck can expose the whole pocket in one turn.
        while x != px {
            px = x;
            x = self.expand(x) & !b;
        }
        while y != py {
            py = y;
            y = self.expand(y) & !a;
        }
        score -= 20 * balance(x, y);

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
    layout: Layout,
    full_width: bool,
    table: Vec<Entry>,
    killers: [[Action; 2]; MAX_PLY + 1],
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
    // Stop on a fixed node count, propagating cancellation without storing
    // incomplete bounds or replacing the last completed root iteration.
    fn negamax(
        &mut self,
        pos: Position,
        depth: u8,
        ply: usize,
        mut alpha: i32,
        beta: i32,
    ) -> Option<(i32, Action)> {
        if self.nodes >= self.limit {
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

        let eval = if depth == 0 {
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
            let score = pos.evaluate();
            if score >= beta {
                return Some((score, Action::NONE));
            }
            score
        } else {
            0
        };
        let bridges = self.layout.bridges(pos);
        if depth == 0 && bridges == (0, 0) {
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
            return Some((best.max(eval), choice));
        }

        // A nonterminal move survives at least to the opponent's turn.
        // With no direct win, the earliest possible win is three plies away.
        if -WIN + ply as i32 + 2 >= beta {
            return Some((-WIN + ply as i32 + 2, choice));
        }
        if WIN - ply as i32 - 3 <= alpha {
            return Some((WIN - ply as i32 - 3, choice));
        }

        let [killer, second] = self.killers[ply];
        let preferred = [hash_move, killer, second];
        let mut ordered = [0i32; 100];
        let mut count = 0;
        let mut tried = 0;
        // Try refutations before paying for static ordering. At depth one
        // each child is examined directly, without a second evaluation.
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
                for mv in actions.by_ref() {
                    let key = if depth == 1 {
                        0
                    } else {
                        pos.play(mv).evaluate()
                    };
                    ordered[count] = (key << 8) | i32::from(mv.0);
                    count += 1;
                }
                if depth > 1 {
                    ordered[..count].sort_unstable();
                }
            }
            for &key in &ordered[..count] {
                // Skip the tail only at shallow interior nodes with a
                // non-losing alternative. Never prune our way to a forced
                // loss. The root and small endgames keep every candidate.
                if phase == 1
                    && !self.full_width
                    && ply > 0
                    && (2..=6).contains(&depth)
                    && tried >= (depth as usize + 1)
                    && best.abs() < WIN - MAX_PLY as i32
                    && ((key >> 8) - (ordered[0] >> 8) > 50 * i32::from(depth) - 15
                        || tried >= (depth as usize * depth as usize + 2))
                {
                    break;
                }
                let mv = Action(key as u8);
                let child = pos.play(mv);
                let mut value;
                if tried == 0 {
                    value = -self.negamax(child, depth - 1, ply + 1, -beta, -alpha)?.0;
                } else {
                    // Reduce in pairs: evaluations at odd and even horizons
                    // differ substantially because the last mover can run
                    // three steps. Recheck improvements at full depth.
                    let reduction = if self.full_width {
                        0
                    } else if tried >= 9 && depth >= 5 {
                        4
                    } else if tried >= 3 && depth >= 3 {
                        2
                    } else {
                        0
                    };
                    value = -self
                        .negamax(child, depth - 1 - reduction, ply + 1, -alpha - 1, -alpha)?
                        .0;
                    if reduction != 0 && value > alpha {
                        value = -self
                            .negamax(child, depth - 1, ply + 1, -alpha - 1, -alpha)?
                            .0;
                    }
                    if value > alpha && value < beta {
                        value = -self.negamax(child, depth - 1, ply + 1, -beta, -alpha)?.0;
                    }
                }
                tried += 1;
                if value > best {
                    best = value;
                    choice = mv;
                }
                alpha = alpha.max(best);
                if alpha >= beta {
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
    let search = Search {
        full_width: remaining <= 12,
        layout,
        table: vec![
            Entry::default();
            (limit.clamp(1024, 1 << 22) as usize).next_power_of_two() / 4
        ],
        killers: [[Action::NONE; 2]; MAX_PLY + 1],
        nodes: 0,
        limit,
    };
    Ok((search, pos, remaining, pos.cycles(active)))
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
    let answer = search.negamax(pos, remaining, 0, -bound, bound);
    Ok(answer.map(|(score, action)| {
        let plies = (distance && score != 0).then(|| (WIN - score.abs()) as u8);
        (action.to_move(), score.signum(), search.nodes, plies)
    }))
}

pub(super) fn analyse(game: &Game, limit: u64) -> Result<Analysis, &'static str> {
    let (mut search, pos, remaining, cycles) = root(game, limit)?;
    let mut result = None;
    for depth in 1..=remaining {
        // Depth one has no selective pruning and provides a fallback.
        // Try a direct proof with a fraction of the same node budget.
        if depth == 2 && limit >= 10_000 && (remaining <= 36 || cycles <= 3) {
            search.full_width = true;
            search.limit = limit / 4;
            let proof = search.negamax(pos, remaining, 0, -INF, INF);
            search.limit = limit;
            search.full_width = remaining <= 12;
            if let Some((score, action)) = proof {
                result = Some((score, action, remaining));
                break;
            }
        }
        let Some((score, action)) = search.negamax(pos, depth, 0, -INF, INF) else {
            break;
        };
        result = Some((score, action, depth));
        if score.abs() >= WIN - MAX_PLY as i32 {
            break;
        }
    }
    let (score, action, depth) = result.ok_or("No completed iteration")?;
    Ok(Analysis {
        mv: action.to_move(),
        score,
        depth,
        nodes: search.nodes,
    })
}
