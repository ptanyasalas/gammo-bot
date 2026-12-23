"""Prepare the Gammo Bot training dataset.

The script reads standard chess games from games.pgn or games.pgn.zst, keeps
games where both players are rated strictly above 2000 Elo, skips the first
six plies of each game, and stores (board_tensor, move_index, game_result)
samples in a compressed NumPy archive named gammo_dataset.npz.

If no PGN file is available, the script prints download instructions and
generates a small synthetic sample dataset so the pipeline can be tested.
"""

from __future__ import annotations

import argparse
import io
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, TextIO

import chess
import chess.pgn
import numpy as np

from model import (
    BOARD_SIZE,
    INPUT_CHANNELS,
    POLICY_SIZE,
    board_to_tensor,
    encode_move,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_PATH = Path("gammo_dataset.npz")
DEFAULT_LIMIT = 50_000
OPENING_PLIES = 6
MIN_ELO_EXCLUSIVE = 2000
SAMPLE_POSITIONS = 1000
SAMPLE_MAX_PLIES = 40
DEFAULT_SEED = 42

# Game results are always stored from White's point of view.
RESULT_VALUES: dict[str, float] = {
    "1-0": 1.0,
    "0-1": -1.0,
    "1/2-1/2": 0.0,
}

_PIECE_VALUES: dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


@contextmanager
def open_pgn(path: Path) -> Iterator[TextIO]:
    """Open a plain .pgn or zstd-compressed .pgn.zst file as a text stream."""
    raw_file = path.open("rb")
    text_stream: TextIO | None = None
    try:
        if path.suffix.lower() == ".zst":
            try:
                import zstandard
            except ImportError as exc:
                raise RuntimeError(
                    "Reading .pgn.zst files requires the 'zstandard' package. "
                    "Install it with: pip install zstandard"
                ) from exc

            zstd_reader = zstandard.ZstdDecompressor().stream_reader(
                raw_file,
                read_across_frames=True,
            )
            text_stream = io.TextIOWrapper(
                zstd_reader,
                encoding="utf-8",
                errors="replace",
            )
        else:
            text_stream = io.TextIOWrapper(
                raw_file,
                encoding="utf-8",
                errors="replace",
            )
        yield text_stream
    finally:
        try:
            if text_stream is not None:
                text_stream.close()
        finally:
            raw_file.close()


def parse_elo(value: str | None) -> int | None:
    """Parse an Elo header value, returning None if it is missing or invalid."""
    if value is None:
        return None
    try:
        return int(value.strip())
    except (TypeError, ValueError):
        return None


def _is_standard_variant(game: chess.pgn.Game) -> bool:
    """Return True when the PGN game uses standard chess rules."""
    variant = (game.headers.get("Variant") or "standard").strip().lower()
    return variant in {"", "standard", "chess", "from position", "normal"}


def _allocate_buffers(capacity: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate pre-sized arrays for boards, move indices, and results."""
    boards = np.empty(
        (capacity, INPUT_CHANNELS, BOARD_SIZE, BOARD_SIZE),
        dtype=np.float32,
    )
    move_indices = np.empty(capacity, dtype=np.int64)
    results = np.empty(capacity, dtype=np.float32)
    return boards, move_indices, results


def find_pgn_file(directory: Path) -> Path | None:
    """Return games.pgn or games.pgn.zst from a directory, if one exists."""
    for filename in ("games.pgn", "games.pgn.zst"):
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


def find_default_pgn() -> Path | None:
    """Look for a default PGN in the current directory, then next to this script."""
    search_directories = [Path.cwd()]
    if BASE_DIR != Path.cwd():
        search_directories.append(BASE_DIR)
    for directory in search_directories:
        found = find_pgn_file(directory)
        if found is not None:
            return found
    return None


def print_pgn_instructions(directory: Path) -> None:
    """Print clear instructions for downloading a real PGN database."""
    print("No games.pgn or games.pgn.zst file was found in:")
    print(f"  {directory}")
    print()
    print("To train on real games, download a standard rated PGN database from Lichess:")
    print("  https://database.lichess.org/")
    print("Save the downloaded file in that directory as either:")
    print("  games.pgn.zst  (recommended; stays compressed)")
    print("  games.pgn      (uncompressed)")
    print("Then run: python prepare_data.py")
    print()


def extract_positions_from_pgn(
    stream: TextIO,
    limit: int,
    boards: np.ndarray,
    move_indices: np.ndarray,
    results: np.ndarray,
    progress_every: int = 1000,
) -> tuple[int, dict[str, int]]:
    """Extract positions from a PGN text stream into preallocated arrays.

    Games are kept only when both players have an Elo rating strictly above
    2000, the result is decisive or drawn, and the variant is standard chess.
    The first six plies of every game are skipped. Extraction stops as soon as
    ``limit`` positions have been written.
    """
    count = 0
    stats = {"games_scanned": 0, "games_used": 0, "games_skipped": 0}

    while count < limit:
        game = chess.pgn.read_game(stream)
        if game is None:
            break

        stats["games_scanned"] += 1
        if progress_every > 0 and stats["games_scanned"] % progress_every == 0:
            print(
                f"  Scanned {stats['games_scanned']:,} games; "
                f"collected {count:,} positions...",
                flush=True,
            )

        white_elo = parse_elo(game.headers.get("WhiteElo"))
        black_elo = parse_elo(game.headers.get("BlackElo"))
        result_text = (game.headers.get("Result") or "").strip()
        result_value = RESULT_VALUES.get(result_text)

        if (
            white_elo is None
            or black_elo is None
            or white_elo <= MIN_ELO_EXCLUSIVE
            or black_elo <= MIN_ELO_EXCLUSIVE
            or result_value is None
            or not _is_standard_variant(game)
        ):
            stats["games_skipped"] += 1
            continue

        board = game.board()
        game_start_count = count
        ply = 0
        try:
            for move in game.mainline_moves():
                if not board.is_legal(move):
                    raise ValueError(f"Illegal move in PGN: {move!r}.")
                if ply >= OPENING_PLIES:
                    boards[count] = board_to_tensor(board).numpy()
                    move_indices[count] = encode_move(move)
                    results[count] = result_value
                    count += 1
                    if count >= limit:
                        break
                board.push(move)
                ply += 1
        except (ValueError, IndexError):
            # Discard malformed or non-standard games, including any partial data.
            count = game_start_count
            stats["games_skipped"] += 1
            continue

        if count > game_start_count:
            stats["games_used"] += 1
        else:
            stats["games_skipped"] += 1

    return count, stats


def _material_balance(board: chess.Board) -> int:
    """Return White's material total minus Black's material total in pawns."""
    balance = 0
    for piece_type, value in _PIECE_VALUES.items():
        balance += value * (
            len(board.pieces(piece_type, chess.WHITE))
            - len(board.pieces(piece_type, chess.BLACK))
        )
    return balance


def _synthetic_result(board: chess.Board) -> float:
    """Return +1.0 for White, -1.0 for Black, or 0.0 for a draw."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == chess.WHITE else -1.0

    # A random playout that reaches the ply limit is adjudicated by material:
    # an edge of at least three points (a minor piece) wins; anything less is a draw.
    balance = _material_balance(board)
    if balance >= 3:
        return 1.0
    if balance <= -3:
        return -1.0
    return 0.0


def generate_sample_dataset(
    target: int,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic sample positions from random legal playouts.

    This fallback exists only to test the complete pipeline without a PGN
    file. Each playout starts from the standard initial position, skips the
    first six plies, and lasts at most SAMPLE_MAX_PLIES plies. A playout that
    does not end naturally is adjudicated by material (at least three points).
    """
    boards, move_indices, results = _allocate_buffers(target)
    count = 0
    game_number = 0

    while count < target:
        rng = random.Random(seed + game_number)
        game_number += 1
        board = chess.Board()
        game_start_count = count

        for ply in range(SAMPLE_MAX_PLIES):
            if count >= target or board.is_game_over(claim_draw=True):
                break
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break

            move = rng.choice(legal_moves)
            if ply >= OPENING_PLIES:
                boards[count] = board_to_tensor(board).numpy()
                move_indices[count] = encode_move(move)
                count += 1
            board.push(move)

        result_value = _synthetic_result(board)
        results[game_start_count:count] = result_value

    return boards, move_indices, results


def save_dataset(
    path: Path,
    boards: np.ndarray,
    move_indices: np.ndarray,
    results: np.ndarray,
) -> None:
    """Save dataset arrays to a compressed .npz file at the exact given path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output_file:
        np.savez_compressed(
            output_file,
            boards=np.asarray(boards, dtype=np.float32),
            move_indices=np.asarray(move_indices, dtype=np.int64),
            results=np.asarray(results, dtype=np.float32),
        )


def _format_result_distribution(results: np.ndarray) -> str:
    """Format the counts of White wins, Black wins, and draws."""
    labels = (
        ("1-0", 1.0),
        ("0-1", -1.0),
        ("1/2-1/2", 0.0),
    )
    return ", ".join(
        f"{label}: {int(np.count_nonzero(results == value))}"
        for label, value in labels
    )


def main(argv: list[str] | None = None) -> int:
    """Run dataset preparation from the command line."""
    parser = argparse.ArgumentParser(
        description="Prepare gammo_dataset.npz for Gammo Bot training."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Maximum number of positions to save (default: {DEFAULT_LIMIT:,}).",
    )
    parser.add_argument(
        "--pgn",
        type=Path,
        default=None,
        help=(
            "Path to a .pgn or .pgn.zst file. By default, games.pgn and "
            "games.pgn.zst next to this script are checked."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=(
            "Output dataset path "
            f"(default: {DEFAULT_OUTPUT_PATH.name} in the current directory)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for synthetic samples (default: {DEFAULT_SEED}).",
    )
    args = parser.parse_args(argv)

    if args.limit <= 0:
        parser.error("--limit must be a positive integer.")

    pgn_path = args.pgn
    if pgn_path is not None:
        if not pgn_path.is_file():
            parser.error(f"PGN file not found: {pgn_path}")
    else:
        pgn_path = find_default_pgn()

    if pgn_path is None:
        print_pgn_instructions(Path.cwd())
        sample_target = min(SAMPLE_POSITIONS, args.limit)
        print(
            f"Generating {sample_target:,} synthetic sample positions "
            "so the pipeline can be tested immediately."
        )
        print(
            "Note: these samples come from random legal playouts and are not "
            "real high-Elo games."
        )
        boards, move_indices, results = generate_sample_dataset(
            sample_target,
            seed=args.seed,
        )
        count = sample_target
        source_description = "synthetic sample (random legal playouts)"
    else:
        print(f"Reading PGN games from: {pgn_path}")
        print(
            f"Filtering for standard games with both players rated above "
            f"{MIN_ELO_EXCLUSIVE} Elo."
        )
        print(
            f"Opening plies skipped: {OPENING_PLIES}; "
            f"position limit: {args.limit:,}."
        )
        boards, move_indices, results = _allocate_buffers(args.limit)
        try:
            with open_pgn(pgn_path) as stream:
                count, stats = extract_positions_from_pgn(
                    stream,
                    args.limit,
                    boards,
                    move_indices,
                    results,
                )
        except Exception as exc:
            print(f"Error while reading PGN file: {exc}")
            return 1

        print(
            f"Scanned {stats['games_scanned']:,} games; "
            f"used {stats['games_used']:,}; "
            f"skipped {stats['games_skipped']:,}; "
            f"collected {count:,} positions."
        )
        boards = boards[:count]
        move_indices = move_indices[:count]
        results = results[:count]
        source_description = str(pgn_path)

        if count == 0:
            print("No qualifying positions were found; the dataset was not saved.")
            print(
                "Check that the PGN file contains standard games with "
                "WhiteElo and BlackElo above 2000 and a valid Result header."
            )
            return 1

    output_path = args.output
    try:
        save_dataset(output_path, boards, move_indices, results)
    except OSError as exc:
        print(f"Error while saving dataset: {exc}")
        return 1

    size_bytes = output_path.stat().st_size
    if size_bytes >= 1024 * 1024:
        size_text = f"{size_bytes / (1024 * 1024):.2f} MB"
    else:
        size_text = f"{size_bytes / 1024:.1f} KB"
    print()
    print(f"Saved {count:,} positions to: {output_path}")
    print(f"Source: {source_description}")
    print(f"Compressed size: {size_text}")
    print(f"Result distribution: {_format_result_distribution(results)}")
    print(
        f"Move index range: {int(move_indices.min())} to "
        f"{int(move_indices.max())} (policy size: {POLICY_SIZE})"
    )
    print("Next step: python train.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
