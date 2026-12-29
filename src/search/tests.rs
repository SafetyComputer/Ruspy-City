use super::*;
use rand::{rngs::StdRng, Rng, SeedableRng};

// Use the original game, including its independent queue-based flood fills,
// for all reference moves, connectivity checks and scoring.
fn outcome(game: &mut Game) -> i32 {
    let (_, score) = game.game_result();
    let diff = score.blue - score.green;
    if game.blue_turn {
        diff.signum()
    } else {
        -diff.signum()
    }
}

#[test]
fn differential_playouts() {
    let mut rng = StdRng::seed_from_u64(1357);
    let (mut states, mut checked, mut pockets, mut wins) = (0, 0, 0, 0);
    for _ in 0..128 {
        let mut game = Game::new(7, 7);
        while !game.game_over() {
            let (layout, pos) = Layout::from_game(&game);
            let moves = game.possible_moves();
            let bridges = layout.bridges(pos);
            let mut has_win = false;
            let actions = pos.actions((pos.right, pos.down));
            let mut count = 0;
            for action in actions {
                count += 1;
                let mv = action.to_move();
                assert!(moves.contains(&mv));
                game.make_move(mv, false);
                let child = pos.play(action);
                assert_eq!(child, Layout::from_game(&game).1);
                let (r, d) = action.edge();
                let bridge = (bridges.0 & r) | (bridges.1 & d) != 0;
                let split = child.flood(1 << child.them) != pos.flood(1 << pos.us);
                assert_eq!(bridge, split);
                if game.game_over() {
                    let value = outcome(&mut game);
                    assert_eq!(child.terminal(1), Some(value * (WIN - 1)));
                    assert!(bridge);
                    has_win |= value < 0;
                } else {
                    assert_eq!(child.terminal(1), None);
                    if bridge {
                        pockets += 1;
                    }
                }
                game.undo_move();
            }
            assert_eq!(count, moves.len());
            if has_win {
                let answer = analyse(&game, 1024).unwrap();
                assert_eq!(answer.score, WIN - 1);
                assert!(game.make_move(answer.mv, true));
                assert!(game.game_over());
                assert_eq!(outcome(&mut game), -1);
                game.undo_move();
                wins += 1;
            }
            states += 1;
            checked += count;
            game.make_move(moves[rng.random_range(0..count)], false);
        }
        assert!(analyse(&game, 1024).is_err());
    }
    assert!(pockets > 0 && wins > 0);
    println!("{states} positions, {checked} actions, {pockets} empty cuts, {wins} wins in one");
}

// No bitboards, alpha-beta, transposition table or heuristic cutoffs.
fn brute_score(game: &mut Game, ply: i32) -> i32 {
    if game.game_over() {
        return outcome(game) * (WIN - ply);
    }
    let mut best = -INF;
    for mv in game.possible_moves() {
        // undo_move reconstructs positions from alternating history.
        // A counterfactual switched turn has no such history.
        let mut child = game.clone();
        child.make_move(mv, false);
        best = best.max(-brute_score(&mut child, ply + 1));
    }
    best
}

#[test]
fn proofs_for_both_turns_and_mate_distance() {
    let mut rng = StdRng::seed_from_u64(61205);
    let mut counts = [0; 3];
    for _ in 0..128 {
        let mut game = Game::new(3, 3);
        while !game.game_over() && game.history.len() < 6 {
            let moves = game.possible_moves();
            game.make_move(moves[rng.random_range(0..moves.len())], false);
        }
        if game.game_over() {
            continue;
        }
        for switch in [false, true] {
            let mut reference = game.clone();
            reference.blue_turn ^= switch;
            let expected = brute_score(&mut reference, 0);
            counts[(expected.signum() + 1) as usize] += 1;
            for distance in [false, true] {
                let (mv, result, nodes, plies) =
                    solve(&game, 100_000, switch, distance).unwrap().unwrap();
                assert_eq!(result, expected.signum());
                assert!((1..=100_000).contains(&nodes));
                let mut child = reference.clone();
                assert!(child.make_move(mv, true));
                let actual = -brute_score(&mut child, 1);
                assert_eq!(actual.signum(), result);
                if distance && result != 0 {
                    assert_eq!(actual, expected);
                    assert_eq!(plies, Some((WIN - expected.abs()) as u8));
                } else {
                    assert_eq!(plies, None);
                }
            }
        }
    }
    assert!(counts.iter().all(|&n| n > 0));
    println!("Exact distance L/D/W: {counts:?}");
}

fn brute_force(game: &mut Game) -> i32 {
    if game.game_over() {
        return outcome(game);
    }
    let mut best = -1;
    for mv in game.possible_moves() {
        game.make_move(mv, false);
        best = best.max(-brute_force(game));
        game.undo_move();
        if best == 1 {
            break;
        }
    }
    best
}

#[test]
fn compare_to_small_endgame_oracle() {
    let mut rng = StdRng::seed_from_u64(718);
    let mut checked = [0; 3];
    while checked.iter().sum::<u32>() < 128 {
        let mut game = Game::new(3, 3);
        for _ in 0..6 {
            let moves = game.possible_moves();
            game.make_move(moves[rng.random_range(0..moves.len())], false);
            if game.game_over() {
                break;
            }
        }
        if game.game_over() {
            continue;
        }
        let truth = brute_force(&mut game);
        let answer = analyse(&game, 100_000).unwrap();
        assert!(game.make_move(answer.mv, true));
        assert_eq!(-brute_force(&mut game), truth);
        assert_eq!(answer.score.signum(), truth);
        checked[(truth + 1) as usize] += 1;
    }
    assert!(checked.iter().all(|&n| n > 0));
    println!("3x3 oracle L/D/W: {checked:?}");
}

#[test]
fn compare_to_desktop_endgame_oracle() {
    // Sample legal 7x7 games, avoiding terminal moves to reach small active
    // components. Skip immediate wins, which are tested separately above.
    let mut rng = StdRng::seed_from_u64(6138);
    let mut checked = [0; 3];
    for _ in 0..1024 {
        let mut game = Game::new(7, 7);
        loop {
            let mut moves = game.possible_moves();
            let (_, pos) = Layout::from_game(&game);
            let active = pos.flood(1 << pos.us);
            let edges = (active & pos.right).count_ones() + (active & pos.down).count_ones();
            if edges <= 7 {
                if edges >= 5
                    && !moves.iter().any(|&mv| {
                        game.make_move(mv, false);
                        let win = game.game_over() && outcome(&mut game) < 0;
                        game.undo_move();
                        win
                    })
                {
                    let truth = brute_force(&mut game);
                    let (mv, value, _, _) = solve(&game, 100_000, false, false).unwrap().unwrap();
                    assert_eq!(value, truth);
                    assert!(game.make_move(mv, true));
                    assert_eq!(-brute_force(&mut game), truth);
                    game.undo_move();
                    let answer = analyse(&game, 100_000).unwrap();
                    assert!(game.make_move(answer.mv, true));
                    assert_eq!(-brute_force(&mut game), truth);
                    assert_eq!(answer.score.signum(), truth);
                    checked[(truth + 1) as usize] += 1;
                }
                break;
            }
            while !moves.is_empty() {
                let mv = moves.swap_remove(rng.random_range(0..moves.len()));
                game.make_move(mv, false);
                if !game.game_over() {
                    break;
                }
                game.undo_move();
            }
            if moves.is_empty() {
                break;
            }
        }
        if checked.iter().sum::<u32>() == 128 {
            break;
        }
    }
    println!("7x7 oracle L/D/W: {checked:?}");
    assert_eq!(checked.iter().sum::<u32>(), 128);
}

#[test]
fn deterministic_node_limit() {
    let game = Game::new(7, 7);
    let a = analyse(&game, 50_000).unwrap();
    let b = analyse(&game, 50_000).unwrap();
    assert_eq!(
        (a.mv, a.score, a.depth, a.nodes),
        (b.mv, b.score, b.depth, b.nodes)
    );
    assert_eq!(a.nodes, 50_000);
    assert!(a.depth > 1);
    assert!(analyse(&game, 0).is_err());
    assert!(analyse(&Game::new(8, 8), 50_000).is_err());
}

// Reference implementation of the evaluation in ordinary square distances.
// In particular, a tie in turns is different from a tie in steps.
fn distances(pos: Position, start: u8, obstacle: u8) -> [i32; 64] {
    let mut distance = [100; 64];
    let mut queue = std::collections::VecDeque::from([start as usize]);
    distance[start as usize] = 0;
    while let Some(sq) = queue.pop_front() {
        let bit = 1u64 << sq;
        for (edge, to) in [
            (pos.right & bit, sq + 1),
            (pos.right & (bit >> 1), sq.wrapping_sub(1)),
            (pos.down & bit, sq + 8),
            (pos.down & (bit >> 8), sq.wrapping_sub(8)),
        ] {
            if edge != 0 && to != obstacle as usize && distance[to] == 100 {
                distance[to] = distance[sq] + 1;
                queue.push_back(to);
            }
        }
    }
    distance
}

fn reference_eval(pos: Position) -> i32 {
    let a = distances(pos, pos.us, pos.them);
    let b = distances(pos, pos.them, pos.us);
    let mut total = 0;
    // Count all four incident directions independently of the packed masks.
    for (ours, theirs, sign) in [(a, b, 1), (b, a, -1)] {
        let mut cells = 0;
        let mut degrees = 0;
        for sq in 0..64 {
            if ours[sq] >= theirs[sq] {
                continue;
            }
            cells += 1;
            let neighbours = pos.expand(1u64 << sq) & !(1u64 << sq);
            for to in 0..64 {
                if neighbours & (1u64 << to) != 0 && ours[to] < theirs[to] {
                    degrees += 1;
                }
            }
        }
        total += sign * 90 * (degrees / 2 - cells + 1);
    }
    for (sq, (us, them)) in a.into_iter().zip(b).enumerate() {
        if us == 100 && them == 100 {
            continue;
        }
        // Count the squares that can only be reached through a token.
        total -= 20 * (i32::from(us < 100) - i32::from(them < 100));
        let lead = them - us;
        total += lead.signum() * [0, 11, 21, 35][lead.unsigned_abs().min(3) as usize];
        let turns = (them + 2) / 3 - (us + 2) / 3;
        let degree = pos.expand(1u64 << sq).count_ones() - 1;
        if degree >= 3 {
            total += 40 * turns.signum();
        }
        total += if turns == 0 { 12 } else { 20 * turns.signum() };
        for (d, w) in [(1, 4), (2, 4), (3, 6)] {
            total += w * (i32::from(us <= d) - i32::from(them <= d));
        }
    }
    total
}

#[test]
fn turn_races_and_leaf_bounds() {
    let mut rng = StdRng::seed_from_u64(73_501);
    let mut count = 0;
    for (w, h) in [(2, 2), (3, 7), (7, 4), (7, 7)] {
        for _ in 0..64 {
            let mut game = Game::new(w, h);
            while !game.game_over() {
                let (layout, pos) = Layout::from_game(&game);
                let eval = pos.evaluate();
                assert_eq!(eval, reference_eval(pos));
                let horizon = pos
                    .actions((pos.right, pos.down))
                    .map(|mv| pos.play(mv).terminal(1).map_or(eval, |score| -score))
                    .max()
                    .unwrap();
                let mut search = Search {
                    layout,
                    full_width: false,
                    table: vec![Entry::default(); 16],
                    killers: [[Action::NONE; 2]; MAX_PLY + 1],
                    nodes: 0,
                    limit: 100,
                };
                for beta in [eval, eval + 1, 0, INF] {
                    let actual = search.negamax(pos, 0, 0, -INF, beta).unwrap().0;
                    if actual < beta {
                        assert_eq!(actual, horizon);
                    } else {
                        assert!(horizon >= actual);
                    }
                }
                count += 1;
                let legal = game.possible_moves();
                game.make_move(legal[rng.random_range(0..legal.len())], false);
            }
        }
    }
    println!("{count} turn races and horizon bounds checked");
}

#[test]
fn territory_resilience_distinguishes_equal_area() {
    let (_, open) = Layout::from_game(&Game::new(7, 7));
    assert_eq!(open.cycles(0b1111), 0);
    assert_eq!(open.cycles(0x0303), 1);
    assert_eq!(open.cycles(0x070707), 4);
    let cut = Position {
        right: open.right & !1,
        ..open
    };
    assert_eq!(cut.cycles(0x0303), 0);
}
