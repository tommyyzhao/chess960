// Entry points. Run from the repo root:
//   baml run main                                          # demo: Random vs Stockfish-960 L0, position 518
//   baml run main -- --position_id 0                       # same, from Chess960 position 0
//   baml run eval.run_llm_suite -- --model "muse/muse-ember-1.0(low)" --positions_csv "518,0,959"
//   baml run leaderboard.export_leaderboard                # rebuild leaderboard/ from results/

function main(position_id: int = 518, force: bool = false) -> string throws root.game.GameError {
    let game_log = root.eval.play_and_save(
        position_id,
        root.game.RandomPlayer { seed: 7 },
        root.game.EnginePlayer.new(0, movetime_ms = 100),
        force = force,
    );
    `${game_log.white_name} vs ${game_log.black_name} from Chess960 #${position_id}: winner=${game_log.winner} reason=${game_log.reason} plies=${game_log.plies_played} duration=${game_log.duration_ms}ms (saved to results/)`
}
