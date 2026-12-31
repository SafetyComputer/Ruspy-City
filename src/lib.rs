use pyo3::prelude::*;
use std::cmp::PartialEq;
use std::collections::VecDeque;
use std::fmt;
use std::ops::Add;

mod search;

#[derive(Clone)]
#[pyclass(name = "Move")]
struct PyMove {
    #[pyo3(get)]
    destination: (i32, i32),
    #[pyo3(get)]
    place_wall: String,
}

#[pymethods]
impl PyMove {
    #[new]
    fn new(destination: (i32, i32), place_wall: String) -> Self {
        PyMove {
            destination,
            place_wall,
        }
    }

    #[staticmethod]
    fn from_notation(notation: &str) -> PyResult<PyMove> {
        let mv = Move::from_notation(notation)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;
        let dest = mv.destination;
        let dir = match mv.place_wall {
            Direction::Up => "U",
            Direction::Down => "D",
            Direction::Left => "L",
            Direction::Right => "R",
        }
        .to_string();
        Ok(PyMove::new((dest.x, dest.y), dir))
    }
}

fn pos_to_action(pos: (i32, i32)) -> i32 {
    let rev = (pos.1, pos.0);
    match rev {
        (-3, 0) => 0,
        (-2, -1) => 1,
        (-2, 0) => 2,
        (-2, 1) => 3,
        (-1, -2) => 4,
        (-1, -1) => 5,
        (-1, 0) => 6,
        (-1, 1) => 7,
        (-1, 2) => 8,
        (0, -3) => 9,
        (0, -2) => 10,
        (0, -1) => 11,
        (0, 0) => 12,
        (0, 1) => 13,
        (0, 2) => 14,
        (0, 3) => 15,
        (1, -2) => 16,
        (1, -1) => 17,
        (1, 0) => 18,
        (1, 1) => 19,
        (1, 2) => 20,
        (2, -1) => 21,
        (2, 0) => 22,
        (2, 1) => 23,
        (3, 0) => 24,
        _ => panic!("pos out of range"),
    }
}

fn action_to_pos(action: i32) -> (i32, i32) {
    let result = match action {
        0 => (-3, 0),
        1 => (-2, -1),
        2 => (-2, 0),
        3 => (-2, 1),
        4 => (-1, -2),
        5 => (-1, -1),
        6 => (-1, 0),
        7 => (-1, 1),
        8 => (-1, 2),
        9 => (0, -3),
        10 => (0, -2),
        11 => (0, -1),
        12 => (0, 0),
        13 => (0, 1),
        14 => (0, 2),
        15 => (0, 3),
        16 => (1, -2),
        17 => (1, -1),
        18 => (1, 0),
        19 => (1, 1),
        20 => (1, 2),
        21 => (2, -1),
        22 => (2, 0),
        23 => (2, 1),
        24 => (3, 0),
        _ => panic!("action out of range"),
    };
    (result.1, result.0)
}

#[pyclass(name = "Game")]
struct PyGame {
    inner: Game,
}

#[pymethods]
impl PyGame {
    #[new]
    fn new(width: i32, height: i32) -> Self {
        PyGame {
            inner: Game::new(width, height),
        }
    }

    /// Start an interactive game loop (blocks).
    #[staticmethod]
    fn play(width: i32, height: i32) {
        Game::play(width, height);
    }

    /// Return all legal moves as a list of PyMove.
    fn possible_moves(&mut self) -> Vec<PyMove> {
        self.inner
            .possible_moves()
            .iter()
            .map(|mv| {
                let c = mv.destination;
                let dir = match mv.place_wall {
                    Direction::Up => "U",
                    Direction::Down => "D",
                    Direction::Left => "L",
                    Direction::Right => "R",
                }
                .to_string();
                PyMove::new((c.x, c.y), dir)
            })
            .collect()
    }

    /// Attempt to make a move. `place_wall` should be "U", "D", "L" or "R".
    fn make_move(&mut self, mv: PyMove, safe: bool) -> PyResult<bool> {
        let destination = Coordinate::new(mv.destination.0, mv.destination.1);
        let place_wall = match mv.place_wall.as_str() {
            "U" => Direction::Up,
            "D" => Direction::Down,
            "L" => Direction::Left,
            "R" => Direction::Right,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Invalid wall direction",
                ))
            }
        };
        let move_obj = Move::new(destination, place_wall);
        Ok(self.inner.make_move(move_obj, safe))
    }

    /// Check whether the game is over.
    fn game_over(&mut self) -> bool {
        self.inner.game_over()
    }

    fn get_state_planes(&self) -> Vec<Vec<Vec<bool>>> {
        let mut planes = Vec::new();

        // Blue position plane
        let mut blue_plane = Board::new(self.inner.width, self.inner.height, false);
        blue_plane.set(self.inner.blue_position, true);
        planes.push(blue_plane.board_matrix);

        // Green position plane
        let mut green_plane = Board::new(self.inner.width, self.inner.height, false);
        green_plane.set(self.inner.green_position, true);
        planes.push(green_plane.board_matrix);

        // Horizontal walls plane
        let mut horizontal_walls_plane = Board::new(self.inner.width, self.inner.height, false);
        for x in 0..self.inner.width {
            for y in 0..self.inner.height - 1 {
                horizontal_walls_plane.set(
                    Coordinate::new(x, y),
                    !self
                        .inner
                        .horizontal_walls
                        .get(Coordinate::new(x, y))
                        .is_empty(),
                );
            }
        }
        planes.push(horizontal_walls_plane.board_matrix);

        // Vertical walls plane
        let mut vertical_walls_plane = Board::new(self.inner.width, self.inner.height, false);
        for x in 0..self.inner.width - 1 {
            for y in 0..self.inner.height {
                vertical_walls_plane.set(
                    Coordinate::new(x, y),
                    !self
                        .inner
                        .vertical_walls
                        .get(Coordinate::new(x, y))
                        .is_empty(),
                );
            }
        }
        planes.push(vertical_walls_plane.board_matrix);

        let turn_indicator_plane = match self.inner.blue_turn {
            true => Board::new(self.inner.width, self.inner.height, true),
            false => Board::new(self.inner.width, self.inner.height, false),
        };
        planes.push(turn_indicator_plane.board_matrix);

        planes
    }

    /// Return (winner, (blue_score, green_score))
    fn game_result(&mut self) -> (String, (i32, i32)) {
        let (winner, score) = self.inner.game_result();
        let w = match winner {
            Winner::Blue => "Blue",
            Winner::Green => "Green",
            Winner::Draw => "Draw",
        }
        .to_string();
        (w, (score.blue, score.green))
    }

    fn print(&self) {
        self.inner.print();
    }

    fn clear_board(&mut self) {
        while self.inner.history.len() > 0 {
            self.inner.undo_move();
        }
    }

    fn do_action(&mut self, action: i32, safe: bool) -> bool {
        if !(0..100).contains(&action) {
            return false;
        }
        let start = if self.inner.blue_turn {
            self.inner.blue_position
        } else {
            self.inner.green_position
        };
        let mv = action / 4;
        let wall = action % 4;
        let place_wall = match wall {
            0 => Direction::Up,
            2 => Direction::Down,
            1 => Direction::Left,
            3 => Direction::Right,
            _ => panic!("impossible"),
        };
        let relative = action_to_pos(mv);
        let destination = Coordinate::new(start.x + relative.0, start.y + relative.1);
        let move_obj = Move::new(destination, place_wall);
        self.inner.make_move(move_obj, safe)
    }

    fn is_game_over(&mut self) -> (bool, Option<i32>) {
        if self.inner.game_over() {
            let (winner, _) = self.inner.game_result();
            match winner {
                Winner::Blue => (true, Option::Some(0)),
                Winner::Green => (true, Option::Some(1)),
                Winner::Draw => (true, Option::None),
            }
        } else {
            (false, Option::Some(-1))
        }
    }

    fn is_game_over_(&mut self) -> (bool, Option<Vec<(i32, i32)>>, Option<Vec<(i32, i32)>>) {
        if self.inner.game_over() {
            let blue_territory = self.inner.blue_reachable_cache.to_cor();
            self.inner.reachable_with_cache(
                self.inner.green_position,
                self.inner.width * self.inner.height,
                true,
            );
            let green_territory = self.inner.green_reachable_cache.to_cor();
            (
                true,
                Option::Some(blue_territory),
                Option::Some(green_territory),
            )
        } else {
            (false, Option::None, Option::None)
        }
    }

    fn get_player_pos(&mut self) -> ((i32, i32), (i32, i32)) {
        let blue_position = (self.inner.blue_position.y, self.inner.blue_position.x);
        let green_position = (self.inner.green_position.y, self.inner.green_position.x);
        (blue_position, green_position)
    }

    fn get_available_actions(&mut self) -> Vec<i32> {
        self.inner
            .possible_moves()
            .iter()
            .map(|&mv| self.inner.action_for(mv, self.inner.blue_turn))
            .collect()
    }

    #[cfg(feature = "training")]
    fn training_rows(&mut self) -> PyResult<Vec<(i32, Vec<i32>)>> {
        if (self.inner.width, self.inner.height) != (7, 7) || self.inner.game_over() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Expected a live 7x7 position",
            ));
        }
        Ok(search::training_rows(&self.inner))
    }

    /// (action, score for the side to move, selected move depth, nodes visited)
    /// The final comparison can finish before all root siblings are searched.
    #[pyo3(signature = (nodes=4_000_000))]
    fn search_analysis(&self, py: Python, nodes: u64) -> PyResult<(i32, i32, u8, u64)> {
        let result = py
            .allow_threads(|| search::analyse(&self.inner, nodes))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let action = self.inner.action_for(result.mv, self.inner.blue_turn);
        Ok((action, result.score, result.depth, result.nodes))
    }

    /// Exact (action, mover outcome, visited nodes, decisive plies) or None if the
    /// budget is exhausted. switch_turn asks a counterfactual without
    /// changing the board. Passing is never legal in an actual game.
    /// distance=true optimizes for shortest win / longest resistance.
    /// The last field is None in a draw or if distances were not requested.
    #[pyo3(signature = (nodes=4_000_000, switch_turn=false, distance=false))]
    fn solve_endgame(
        &self,
        py: Python,
        nodes: u64,
        switch_turn: bool,
        distance: bool,
    ) -> PyResult<Option<(i32, i32, u64, Option<u8>)>> {
        let solution = py
            .allow_threads(|| search::solve(&self.inner, nodes, switch_turn, distance))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(solution.map(|(mv, outcome, used, plies)| {
            (
                self.inner
                    .action_for(mv, self.inner.blue_turn ^ switch_turn),
                outcome,
                used,
                plies,
            )
        }))
    }

    #[pyo3(signature = (nodes=4_000_000))]
    fn search_best_move(&self, py: Python, nodes: u64) -> PyResult<i32> {
        self.search_analysis(py, nodes).map(|result| result.0)
    }

    /// Can the mover (or opponent, without switching turns) force a win in
    /// at most plies half-moves? Returns (answer, nodes), or None on budget exhaustion.
    /// False excludes a win within this horizon only. It does not prove a draw.
    #[pyo3(signature = (plies, nodes=4_000_000, opponent=false))]
    fn can_force_win(
        &self,
        py: Python,
        plies: u8,
        nodes: u64,
        opponent: bool,
    ) -> PyResult<Option<(bool, u64)>> {
        py.allow_threads(|| search::can_force_win(&self.inner, nodes, plies, opponent))
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// (action, score, selected depth, nodes, fully completed depth).
    fn search_timed(&self, py: Python, nanoseconds: u64) -> PyResult<(i32, i32, u8, u64, u8)> {
        if !(1..=86_400_000_000_000).contains(&nanoseconds) {
            return Err(pyo3::exceptions::PyValueError::new_err("Invalid duration"));
        }
        let timer = (
            std::time::Instant::now(),
            std::time::Duration::from_nanos(nanoseconds),
        );
        let (result, completed) = py
            .allow_threads(|| search::run(&self.inner, 4_000_000, Some(timer)))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let action = self.inner.action_for(result.mv, self.inner.blue_turn);
        Ok((action, result.score, result.depth, result.nodes, completed))
    }

    #[cfg(feature = "strategy")]
    fn strategy_features(&self) -> PyResult<(i32, i32, i32)> {
        search::strategy::features(&self.inner).map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[cfg(feature = "strategy")]
    #[pyo3(signature = (depth, nodes, full, policy, trace, clock_table=false))]
    fn strategy_probe(
        &self,
        py: Python,
        depth: u8,
        nodes: u64,
        full: bool,
        policy: &str,
        trace: bool,
        clock_table: bool,
    ) -> PyResult<search::strategy::Probe> {
        use search::strategy::{inspect, Policy};
        let mode = Policy::parse(policy).map_err(pyo3::exceptions::PyValueError::new_err)?;
        py.allow_threads(|| inspect(&self.inner, depth, nodes, full, mode, trace, clock_table))
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[cfg(feature = "strategy")]
    fn strategy_escape(
        &self,
        py: Python,
        nodes: u64,
        late: bool,
    ) -> PyResult<search::strategy::EscapeReview> {
        py.allow_threads(|| search::strategy::review_escape(&self.inner, nodes, late))
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[cfg(feature = "strategy")]
    fn strategy_timed(
        &self,
        py: Python,
        ns: u64,
        policy: &str,
    ) -> PyResult<(i32, i32, u8, u64, u8)> {
        use search::strategy::{timed, Policy};
        let start = std::time::Instant::now();
        let mode = Policy::parse(policy).map_err(pyo3::exceptions::PyValueError::new_err)?;
        let (a, completed) = py
            .allow_threads(|| timed(&self.inner, ns, mode, start))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok((
            self.inner.action_for(a.mv, self.inner.blue_turn),
            a.score,
            a.depth,
            a.nodes,
            completed,
        ))
    }

    fn clone(&self) -> PyGame {
        PyGame {
            inner: self.inner.clone(),
        }
    }
}

#[pymodule]
fn ruspy_city(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let version = if search::V8 {
        "expert-v8"
    } else if search::USE_MODELS {
        "expert-v7"
    } else {
        "expert-v6"
    };
    m.add("ENGINE_VERSION", version)?;
    m.add_class::<PyGame>()?;
    m.add_class::<PyMove>()?;
    Ok(())
}

#[derive(Clone, Copy)]
enum Cell {
    Empty,
    Blue,
    Green,
}

impl Cell {
    fn is_empty(&self) -> bool {
        match self {
            Cell::Empty => true,
            _ => false,
        }
    }
}

impl fmt::Debug for Cell {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Cell::Empty => write!(f, " "),
            Cell::Blue | Cell::Green => write!(f, "■"),
        }
    }
}
#[derive(Clone)]
struct Board<T> {
    board_matrix: Vec<Vec<T>>,
}

impl<T: Copy> Board<T> {
    fn new(width: i32, height: i32, default: T) -> Board<T> {
        Board {
            board_matrix: vec![vec![default; width as usize]; height as usize],
        }
    }

    fn get(&self, coordinate: Coordinate) -> &T {
        unsafe {
            self.board_matrix
                .get_unchecked(coordinate.y as usize)
                .get_unchecked(coordinate.x as usize)
        }
    }

    fn set(&mut self, coordinate: Coordinate, value: T) {
        self.board_matrix[coordinate.y as usize][coordinate.x as usize] = value;
    }
}

impl Board<bool> {
    fn total(&self) -> usize {
        self.board_matrix.iter().flatten().filter(|&&x| x).count()
    }
    fn to_cor(&self) -> Vec<(i32, i32)> {
        let mut result = Vec::<(i32, i32)>::new();
        for y in 0..self.board_matrix.len() {
            for x in 0..self.board_matrix[y].len() {
                unsafe {
                    if *self.board_matrix.get_unchecked(y).get_unchecked(x) {
                        result.push((y as i32, x as i32));
                    }
                }
            }
        }
        result
    }
    fn clean(&mut self) {
        for i in self.board_matrix.iter_mut() {
            i.fill(false);
        }
    }
}

#[derive(Copy, Clone, PartialEq)]
enum Direction {
    Up,
    Down,
    Left,
    Right,
}

const DIRECION_VALUES: [Direction; 4] = [
    Direction::Up,
    Direction::Down,
    Direction::Left,
    Direction::Right,
];

impl Direction {
    fn relative_position(self) -> Coordinate {
        match self {
            Direction::Up => Coordinate::new(0, -1),
            Direction::Down => Coordinate::new(0, 1),
            Direction::Left => Coordinate::new(-1, 0),
            Direction::Right => Coordinate::new(1, 0),
        }
    }
}

// implement debug for Direction
impl fmt::Debug for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Direction::Up => write!(f, "U"),
            Direction::Down => write!(f, "D"),
            Direction::Left => write!(f, "L"),
            Direction::Right => write!(f, "R"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Coordinate {
    x: i32,
    y: i32,
}

impl Coordinate {
    fn new(x: i32, y: i32) -> Coordinate {
        Coordinate { x, y }
    }

    fn inside(self, width: i32, height: i32) -> bool {
        self.x >= 0 && self.x < width && self.y >= 0 && self.y < height
    }

    fn move_to(self, direction: Direction) -> Coordinate {
        self + direction.relative_position()
    }
}

impl PartialEq for Coordinate {
    fn eq(&self, other: &Coordinate) -> bool {
        self.x == other.x && self.y == other.y
    }
}

impl Add<Coordinate> for Coordinate {
    type Output = Coordinate;

    fn add(self, other: Coordinate) -> Coordinate {
        Coordinate::new(self.x + other.x, self.y + other.y)
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Move {
    destination: Coordinate,
    place_wall: Direction,
}

impl Move {
    fn new(destination: Coordinate, place_wall: Direction) -> Move {
        Move {
            destination,
            place_wall,
        }
    }

    fn from_notation(notation: &str) -> Result<Move, &'static str> {
        let x = notation.chars().nth(0).ok_or("Invalid Notation")?;
        let y = notation.chars().nth(1).ok_or("Invalid Notation")?;
        if !x.is_ascii_lowercase() || !('1'..='9').contains(&y) {
            return Err("Invalid Notation");
        }
        let destination = Coordinate::new(x as i32 - 'a' as i32, y as i32 - '1' as i32);
        let place_wall = match notation.chars().nth(2).ok_or("Invalid Notation")? {
            'U' => Direction::Up,
            'D' => Direction::Down,
            'L' => Direction::Left,
            'R' => Direction::Right,
            _ => return Err("Invalid Notation"),
        };

        Ok(Move::new(destination, place_wall))
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{}{}{:?}",
            (b'a' + self.destination.x as u8) as char,
            (b'1' + self.destination.y as u8) as char,
            self.place_wall
        )
    }
}

#[derive(Debug)]
struct Score {
    blue: i32,
    green: i32,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Winner {
    Blue,
    Green,
    Draw,
}

#[derive(Clone)]
pub struct Game {
    width: i32,
    height: i32,

    blue_position: Coordinate,
    green_position: Coordinate,

    horizontal_walls: Board<Cell>, // 0 for no wall, 1 for blue wall, 2 for green wall
    vertical_walls: Board<Cell>,

    blue_turn: bool, // true for blue, false for green

    history: Vec<Move>, // history of moves
    blue_reachable_cache: Board<bool>,
    green_reachable_cache: Board<bool>,
}

impl Game {
    fn action_for(&self, mv: Move, blue: bool) -> i32 {
        let start = if blue {
            self.blue_position
        } else {
            self.green_position
        };
        let dir = match mv.place_wall {
            Direction::Up => 0,
            Direction::Left => 1,
            Direction::Down => 2,
            Direction::Right => 3,
        };
        let relative = (mv.destination.x - start.x, mv.destination.y - start.y);
        pos_to_action(relative) * 4 + dir
    }

    fn new(width: i32, height: i32) -> Game {
        Game {
            width,
            height,
            blue_position: Coordinate::new(0, 0), // the top-left corner
            green_position: Coordinate::new(width - 1, height - 1), // bottom-right corner
            horizontal_walls: Board::new(width, height - 1, Cell::Empty),
            vertical_walls: Board::new(width - 1, height, Cell::Empty),
            blue_turn: true,
            history: Vec::new(),
            blue_reachable_cache: Board::new(width, height, false),
            green_reachable_cache: Board::new(width, height, false),
        }
    }

    fn reachable_with_cache(&mut self, start: Coordinate, step: i32, ignore_other_player: bool) {
        let reachable = if start == self.blue_position {
            self.blue_reachable_cache.clean();
            &mut self.blue_reachable_cache
        } else {
            self.green_reachable_cache.clean();
            &mut self.green_reachable_cache
        };
        let mut queue = VecDeque::new();
        queue.push_back((start, 0));
        reachable.set(start, true);

        // determine the "other" player so we don't move over them
        let other_player = if start == self.blue_position {
            self.green_position
        } else {
            self.blue_position
        };

        while !queue.is_empty() {
            let (current, current_step) = queue.pop_front().unwrap();
            if current_step == step {
                continue;
            }

            for direction in DIRECION_VALUES {
                let next = current.move_to(direction);
                if !next.inside(self.width, self.height) {
                    continue;
                }
                // don't move over the other player's pawn
                if next == other_player && !ignore_other_player {
                    continue;
                }
                if *reachable.get(next) {
                    continue;
                }
                // check walls
                if (direction == Direction::Right && self.vertical_walls.get(current).is_empty())
                    || (direction == Direction::Left && self.vertical_walls.get(next).is_empty())
                    || (direction == Direction::Down
                        && self.horizontal_walls.get(current).is_empty())
                    || (direction == Direction::Up && self.horizontal_walls.get(next).is_empty())
                {
                    reachable.set(next, true);
                    queue.push_back((next, current_step + 1));
                }
            }
        }
    }

    fn possible_moves(&mut self) -> Vec<Move> {
        let mut moves = Vec::new();
        let start = if self.blue_turn {
            self.blue_position
        } else {
            self.green_position
        };
        self.reachable_with_cache(start, 3, false);
        let reachable = if self.blue_turn {
            &mut self.blue_reachable_cache
        } else {
            &mut self.green_reachable_cache
        };

        // get all possible moves
        // the wall placement is possible if the wall is not placed and the edge is not on the border

        for y in 0..self.height {
            for x in 0..self.width {
                if !reachable.get(Coordinate::new(x, y)) {
                    continue;
                }

                let current = Coordinate::new(x, y);
                for direction in DIRECION_VALUES {
                    let next = current.move_to(direction);
                    if !next.inside(self.width, self.height) {
                        continue;
                    }

                    if direction == Direction::Right && self.vertical_walls.get(current).is_empty()
                        || direction == Direction::Left && self.vertical_walls.get(next).is_empty()
                        || direction == Direction::Down
                            && self.horizontal_walls.get(current).is_empty()
                        || direction == Direction::Up && self.horizontal_walls.get(next).is_empty()
                    {
                        moves.push(Move {
                            destination: current,
                            place_wall: direction,
                        });
                    }
                }
            }
        }

        moves
    }

    fn make_move(&mut self, mv: Move, safe: bool) -> bool {
        // make the move
        // if mv is in possible_moves, then make the move and place

        // return true if the move is made, false otherwise

        if safe && !self.possible_moves().contains(&mv) {
            return false;
        }

        if self.blue_turn {
            self.blue_position = mv.destination;
        } else {
            self.green_position = mv.destination;
        }

        let cell = if self.blue_turn {
            Cell::Blue
        } else {
            Cell::Green
        };

        match mv.place_wall {
            Direction::Up => self
                .horizontal_walls
                .set(mv.destination.move_to(Direction::Up), cell),
            Direction::Down => self.horizontal_walls.set(mv.destination, cell),
            Direction::Left => self
                .vertical_walls
                .set(mv.destination.move_to(Direction::Left), cell),
            Direction::Right => self.vertical_walls.set(mv.destination, cell),
        }

        self.blue_turn = !self.blue_turn;
        self.history.push(mv);
        true
    }

    fn undo_move(&mut self) {
        let last_move = self.history.pop().expect("No moves to undo");

        let last_position = match self.history.len() {
            0 => Coordinate { x: 0, y: 0 }, // if no moves left, reset to start
            1 => Coordinate {
                x: self.width - 1,
                y: self.height - 1,
            }, // if only one move left, reset to green position
            _ => {
                let second_last_move = self.history[self.history.len() - 2];
                second_last_move.destination
            }
        };

        // remove the wall
        match last_move.place_wall {
            Direction::Up => self
                .horizontal_walls
                .set(last_move.destination.move_to(Direction::Up), Cell::Empty),
            Direction::Down => self
                .horizontal_walls
                .set(last_move.destination, Cell::Empty),
            Direction::Left => self
                .vertical_walls
                .set(last_move.destination.move_to(Direction::Left), Cell::Empty),
            Direction::Right => self.vertical_walls.set(last_move.destination, Cell::Empty),
        }

        // reset the position
        if self.blue_turn {
            self.green_position = last_position;
        } else {
            self.blue_position = last_position;
        }

        self.blue_turn = !self.blue_turn;
    }

    fn game_over(&mut self) -> bool {
        //     the game is over when the green player can't reach the blue player
        self.reachable_with_cache(self.blue_position, self.width * self.height, true);
        let blue_reachable = &mut self.blue_reachable_cache;

        if !blue_reachable.get(self.green_position) {
            return true;
        }
        false
    }

    fn game_result(&mut self) -> (Winner, Score) {
        // the score is the area of the player can reach
        self.reachable_with_cache(self.blue_position, self.width * self.height, true);
        self.reachable_with_cache(self.green_position, self.width * self.height, true);
        let blue_reachable = &mut self.blue_reachable_cache;
        let green_reachable = &mut self.green_reachable_cache;

        let blue_score = blue_reachable.total() as i32;
        let green_score = green_reachable.total() as i32;

        let score = Score {
            blue: blue_score,
            green: green_score,
        };

        match blue_score.cmp(&green_score) {
            std::cmp::Ordering::Greater => (Winner::Blue, score),
            std::cmp::Ordering::Less => (Winner::Green, score),
            std::cmp::Ordering::Equal => (Winner::Draw, score),
        }
    }

    fn play(width: i32, height: i32) {
        let mut game = Game::new(width, height);

        loop {
            println!("===============================");
            println!("     Welcome to Rusty City! ");
            println!("===============================");

            game.print();
            println!(
                "Now it's {}'s turn",
                if game.blue_turn { "Blue" } else { "Green" }
            );

            loop {
                println!("Enter your move: ");
                let mut input = String::new();
                std::io::stdin().read_line(&mut input).unwrap();

                if input.trim() == "exit" || input.trim() == "quit" {
                    println!("Exiting the game.");
                    return;
                }

                if input.trim() == "undo" {
                    if !game.history.is_empty() {
                        game.undo_move();
                    }
                    break;
                }

                let mv = Move::from_notation(input.trim());
                if mv.is_err() {
                    println!("Invalid move format, try again.");
                    continue;
                }
                let mv = mv.unwrap();
                let res = game.make_move(mv, true);
                if res {
                    break;
                }
                println!("Invalid move");
            }

            if game.game_over() {
                game.print();
                let (winner, score) = game.game_result();
                println!("Game over, {:?} wins!", winner);
                println!("{0} - {1}", score.blue, score.green);

                break;
            }
        }
    }

    fn print(&self) {
        // print the cells and walls
        // use table characters

        print!("  ┌");
        for x in 0..self.width {
            if x != 0 {
                print!("┬");
            }
            print!("───");
        }
        println!("┐");

        for y in 0..self.height {
            print!("{} │ ", y + 1);

            for x in 0..self.width {
                let cell_coordinate = Coordinate::new(x, y);

                if self.blue_position == cell_coordinate {
                    print!("B");
                } else if self.green_position == cell_coordinate {
                    print!("G");
                } else {
                    print!(" ");
                }

                if x < self.width - 1 {
                    if self.vertical_walls.get(cell_coordinate).is_empty() {
                        print!("   ");
                    } else {
                        print!(" ┃ ");
                    }
                }
            }

            print!(" │");
            println!();

            if y < self.height - 1 {
                print!("  ├");
                for x in 0..self.width {
                    let cell_coordinate = Coordinate::new(x, y);

                    if x != 0 {
                        print!("┼");
                    }
                    if self.horizontal_walls.get(cell_coordinate).is_empty() {
                        print!("   ");
                    } else {
                        print!("━━━");
                    }
                }
                println!("┤");
            }
        }

        print!("  └");
        for x in 0..self.width {
            if x != 0 {
                print!("┴");
            }
            print!("───");
        }
        println!("┘");

        print!("    ");
        for x in 0..self.width {
            print!("{}   ", (b'a' + x as u8) as char);
        }
        println!();
    }
}
