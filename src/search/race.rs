//! Board features for the 7x7 evaluator. All masks are from the current
//! position. Each player gets the same measurements, in mover-first order.
use super::Position;

#[derive(Default)]
struct Race {
    token: u64,
    reached: u64,
    prev: u64,
    older: u64,
    lead: [u64; 4],
    near: [u64; 3],
    early: u64,
    six: u64,
}

impl Race {
    fn new(at: u8) -> Self {
        let token = 1 << at;
        Self {
            token,
            reached: token,
            early: token,
            lead: [token, 0, 0, 0],
            ..Self::default()
        }
    }

    #[inline(always)]
    fn step(&mut self, next: u64, other: u64) {
        // Compare this flood and its last three layers with the other
        // player's new layer. Accumulate the leads seen before both floods
        // settle. Permanently blocked squares also have their own feature.
        self.lead[0] |= next & !other;
        self.lead[1] |= self.reached & !other;
        self.lead[2] |= self.prev & !other;
        self.lead[3] |= self.older & !other;
        self.older = self.prev;
        self.prev = self.reached;
        self.reached = next;
    }

    #[inline(always)]
    fn features(
        &self,
        them: &Self,
        pos: Position,
        solid: Position,
        active: u64,
        home: u64,
    ) -> [i32; 32] {
        let count = |set: u64| set.count_ones() as i32;
        let [one, two, three] = self.near;
        let [own, lead2, lead3, lead4] = self.lead;
        // Include tied arrivals in these two masks. A full turn is three steps.
        let shared = active & !them.lead[0];
        let first = active & !them.early;
        let stable = solid.right | (solid.right << 1) | solid.down | (solid.down << 8);
        let free = |set| {
            count(set & solid.right)
                + count(set & (solid.right << 1))
                + count(set & solid.down)
                + count(set & (solid.down << 8))
        };
        let edge = pos.expand(them.lead[0]) & own;
        let local = pos.expand(pos.expand(pos.expand(self.token)));
        // Feature order is part of the model. For possibly disconnected
        // masks, cycles() is the signed edge surplus E - V + 1.
        [
            count(one),
            count(two),
            count(three),
            count(self.six),
            count(own),
            count(lead2),
            count(lead3),
            count(lead4),
            count(self.early),
            count(own & them.near[2]),
            count(own & three),
            count(own & !them.six),
            pos.cycles(own),
            pos.cycles(shared),
            pos.cycles(lead2),
            pos.cycles(lead3),
            pos.cycles(self.early),
            pos.cycles(first),
            pos.cycles(three),
            pos.cycles(self.six),
            count(own & stable),
            count(three & stable),
            count(self.token & stable),
            free(three),
            count(home),
            count(home & three),
            count(home & own),
            count(home & edge),
            count(edge),
            count(local & !three),
            count(self.reached & !them.reached),
            count(three & !them.near[2]),
        ]
    }
}

impl Position {
    pub(super) fn race(self, bridges: (u64, u64)) -> [[i32; 32]; 2] {
        let mut a = Race::new(self.us);
        let mut b = Race::new(self.them);
        let mut n = 0;
        let active = loop {
            for i in 0..3 {
                let x = self.expand(a.reached) & !b.token;
                let y = self.expand(b.reached) & !a.token;
                a.step(x, y);
                b.step(y, x);
                if n == 0 {
                    a.near[i] = x;
                    b.near[i] = y;
                }
            }
            n += 1;
            if n == 2 {
                a.six = a.reached;
                b.six = b.reached;
            }
            a.early |= a.reached & !b.reached;
            b.early |= b.reached & !a.reached;
            if a.reached == a.prev && b.reached == b.prev && n >= 2 {
                break a.reached | b.reached;
            }
        };
        let solid = Position {
            right: self.right & !bridges.0,
            down: self.down & !bridges.1,
            ..self
        };
        // Removing every bridge leaves regions that cannot be split by
        // a single wall. Most of the time both tokens share a region.
        let ours = if bridges == (0, 0) {
            active
        } else {
            solid.flood(a.token)
        };
        let theirs = if ours & b.token != 0 {
            ours
        } else {
            solid.flood(b.token)
        };
        [
            a.features(&b, self, solid, active, ours),
            b.features(&a, self, solid, active, theirs),
        ]
    }
}
