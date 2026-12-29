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
