from __future__ import annotations


WINS_AGAINST: dict[str, str] = {
    "rock": "scissors",
    "paper": "rock",
    "scissors": "paper",
}


class GameLogic:
    """Tracks scores and round results for a Rock-Paper-Scissors game.

    The game runs indefinitely.  Call start_game() to reset everything,
    register_round() after each round, and reset() to zero the scores at
    any time.
    """

    def __init__(self) -> None:
        self.scores: list[int] = [0, 0]
        self.round_number: int = 0
        self.active: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_game(self) -> None:
        """Reset all state and start a fresh game."""
        self.reset()
        self.active = True

    def register_round(self, left: str, right: str) -> dict | None:
        """Evaluate one round and update scores.

        Parameters
        ----------
        left:  gesture of the left player  ("rock" | "paper" | "scissors")
        right: gesture of the right player ("rock" | "paper" | "scissors")

        Returns
        -------
        dict with keys:
            left        – left player's gesture
            right       – right player's gesture
            winner      – "left" | "right" | "draw"
            scores      – [left_score, right_score]
            round_number – current round index (1-based)
        Returns None if the game has not been started yet.
        """
        if not self.active:
            return None

        self.round_number += 1

        if left == right:
            winner = "draw"
        elif WINS_AGAINST.get(left) == right:
            winner = "left"
            self.scores[0] += 1
        else:
            winner = "right"
            self.scores[1] += 1

        return {
            "left": left,
            "right": right,
            "winner": winner,
            "scores": list(self.scores),
            "round_number": self.round_number,
        }

    def reset(self) -> None:
        """Zero all scores and round counter, and deactivate the game."""
        self.scores = [0, 0]
        self.round_number = 0
        self.active = False
