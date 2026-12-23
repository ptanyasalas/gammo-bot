"""Play a game of chess against Gammo Bot in the terminal.

The human player may choose White or Black and may enter moves in either
UCI (e2e4, e7e8q) or SAN (Nf3, O-O, e4) notation. After every turn the board
is rendered in ASCII and Gammo Bot's value-head evaluation is printed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import chess
import torch

from model import GammoNet

DEFAULT_MODEL_PATH = Path("gammo_bot.pth")
BANNER_WIDTH = 62


def make_banner() -> str:
    """Build the ASCII welcome banner for Gammo Bot."""
    lines = [
        "+" + "=" * BANNER_WIDTH + "+",
        "|" + " " * BANNER_WIDTH + "|",
        "|" + "GAMMO BOT".center(BANNER_WIDTH) + "|",
        "|" + "A compact PyTorch chess engine".center(BANNER_WIDTH) + "|",
        "|" + " " * BANNER_WIDTH + "|",
        "+" + "=" * BANNER_WIDTH + "+",
    ]
    return "\n".join(lines)


BANNER = make_banner()


def side_name(color: chess.Color) -> str:
    """Return the human-readable name of a chess color."""
    return "White" if color == chess.WHITE else "Black"


def render_board(board: chess.Board) -> str:
    """Render a position as a clear ASCII board with ranks and files."""
    separator = "    +---+---+---+---+---+---+---+---+"
    lines = [separator]
    for rank in range(7, -1, -1):
        symbols = []
        for file in range(8):
            piece = board.piece_at(chess.square(file, rank))
            symbols.append(piece.symbol() if piece is not None else ".")
        lines.append(f" {rank + 1}  | " + " | ".join(symbols) + " |")
        lines.append(separator)
    lines.append("      a   b   c   d   e   f   g   h")
    return "\n".join(lines)


def load_model(model_path: Path) -> GammoNet:
    """Load trained weights when available, or return an untrained model."""
    model = GammoNet()

    if not model_path.is_file():
        print()
        print("Warning: no trained model file was found at:")
        print(f"  {model_path}")
        print("Gammo Bot is untrained: it will play legal moves from random weights,")
        print("so its moves and evaluations are not meaningful yet.")
        print("To train it first, run: python prepare_data.py and then python train.py")
        model.eval()
        return model

    try:
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
    except Exception as exc:
        print()
        print(f"Warning: could not load a trained model from {model_path}: {exc}")
        print("Gammo Bot will play with untrained weights instead.")
        model.eval()
        return model

    print()
    print(f"Loaded trained model weights from: {model_path}")
    model.eval()
    return model


def print_evaluation(model: GammoNet, board: chess.Board) -> float:
    """Print Gammo Bot's value-head evaluation from White's perspective."""
    _, value = model.evaluate_position(board)
    if value > 0.05:
        assessment = "White is ahead"
    elif value < -0.05:
        assessment = "Black is ahead"
    else:
        assessment = "roughly equal"
    print(
        f"Gammo Bot evaluation (value): {value:+.3f} - {assessment} "
        "(from White's perspective)"
    )
    return value


def display_position(model: GammoNet, board: chess.Board) -> None:
    """Render the board, indicate whose turn it is, and print the evaluation."""
    print()
    print(render_board(board))
    if not board.is_game_over(claim_draw=True):
        check_text = " (check)" if board.is_check() else ""
        print(f"{side_name(board.turn)} to move{check_text}.")
    print_evaluation(model, board)


def parse_move(board: chess.Board, text: str) -> chess.Move:
    """Parse a legal move from either UCI or SAN notation."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("No move was entered.")

    # Try UCI first, for example e2e4, e7e8q, or e1g1.
    uci_text = cleaned.replace(" ", "").lower()
    try:
        move = board.parse_uci(uci_text)
        if board.is_legal(move):
            return move
    except ValueError:
        pass

    # Then try SAN, for example Nf3, O-O, or e4. Accept zeros for castling.
    san_text = (
        cleaned.replace("0-0-0", "O-O-O")
        .replace("0-0", "O-O")
        .replace("o-o-o", "O-O-O")
        .replace("o-o", "O-O")
    )
    try:
        move = board.parse_san(san_text)
        if board.is_legal(move):
            return move
    except ValueError:
        pass

    raise ValueError(
        f"'{cleaned}' is not a legal move. "
        "Use UCI (e2e4) or SAN (Nf3, O-O, e4)."
    )


def prompt_for_move(board: chess.Board) -> chess.Move:
    """Ask for a legal human move until one is entered."""
    while True:
        text = input("Your move (UCI or SAN): ")
        if not text.strip():
            print("Please enter a move, for example e2e4 or Nf3.")
            continue
        try:
            return parse_move(board, text)
        except ValueError as exc:
            print(exc)


def choose_human_color(choice: str | None) -> chess.Color:
    """Use the command-line color if given, otherwise ask the player."""
    if choice is not None:
        normalized = choice.strip().lower()
        if normalized in ("white", "w"):
            return chess.WHITE
        if normalized in ("black", "b"):
            return chess.BLACK
        raise ValueError("Color must be white or black.")

    print()
    while True:
        answer = input("Choose your side - [1] White or [2] Black: ").strip().lower()
        if answer in ("1", "white", "w"):
            return chess.WHITE
        if answer in ("2", "black", "b"):
            return chess.BLACK
        print("Please enter 1 for White or 2 for Black.")


def print_game_result(board: chess.Board, human_color: chess.Color) -> None:
    """Print the game result and termination reason."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        print("The game is not over.")
        return

    termination = outcome.termination.name.replace("_", " ").lower()
    print()
    print("-" * 64)
    print(f"Game over ({termination}). Result: {outcome.result()}")
    if outcome.winner is None:
        print("The game is a draw.")
    elif outcome.winner == human_color:
        print("You win! Well played.")
    else:
        print("Gammo Bot wins. Better luck next time!")
    print("-" * 64)


def play_game(model: GammoNet, human_color: chess.Color) -> None:
    """Play a complete game between the human and Gammo Bot."""
    board = chess.Board()
    bot_color = not human_color

    print()
    print(
        f"You are playing {side_name(human_color)}; "
        f"Gammo Bot is playing {side_name(bot_color)}."
    )
    print("Enter moves in UCI (e2e4) or SAN (Nf3, O-O, e4) format.")
    print(
        "Evaluations are shown from White's perspective "
        "(+ favors White, - favors Black)."
    )
    display_position(model, board)

    while not board.is_game_over(claim_draw=True):
        if board.turn == human_color:
            move = prompt_for_move(board)
            san = board.san(move)
            board.push(move)
            print()
            print(f"You play: {san} ({move.uci()})")
        else:
            move = model.select_best_move(board)
            san = board.san(move)
            board.push(move)
            print()
            print(f"Gammo Bot plays: {san} ({move.uci()})")
        display_position(model, board)

    print_game_result(board, human_color)


def main(argv: list[str] | None = None) -> int:
    """Run the terminal game from the command line."""
    parser = argparse.ArgumentParser(
        description="Play chess against Gammo Bot in the terminal."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=(
            "Path to model weights "
            f"(default: {DEFAULT_MODEL_PATH.name} in the current directory)."
        ),
    )
    parser.add_argument(
        "--color",
        choices=("white", "black", "w", "b"),
        default=None,
        help="Your side. If omitted, you will be asked to choose.",
    )
    args = parser.parse_args(argv)

    print(BANNER)
    model = load_model(args.model)

    try:
        human_color = choose_human_color(args.color)
        play_game(model, human_color)
    except (EOFError, KeyboardInterrupt):
        print()
        print("Game interrupted. Goodbye!")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
