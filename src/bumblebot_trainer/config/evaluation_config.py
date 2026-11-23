from dataclasses import dataclass


DEFAULT_T91_VALID_GAMES = 500


@dataclass
class EvaluationConfig:
    every: int
    batch_size: int
    num_workers: int
    elo_min: float
    elo_max: float
    elo_step: float
    prior_elo_mean: float
    prior_elo_std: float
    # Held-out T91 split used by T91Evaluator: the last `t91_valid_games` game
    # indices of the full T91 train split; every position of those games is
    # served (~100 positions/game, so 500 games is ~50k evaluated positions).
    t91_valid_games: int = DEFAULT_T91_VALID_GAMES
