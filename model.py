"""Gammo Bot neural network, board encoding, and move encoding.

GammoNet is a compact residual network designed for CPU training and
inference. Positions are encoded as (18, 8, 8) float32 tensors, and moves
are mapped to the 4,672 outputs of an AlphaZero-style policy layout
(64 from-squares x 73 move planes).
"""

from __future__ import annotations

import random

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_CHANNELS = 18
BOARD_SIZE = 8
BOARD_SQUARES = BOARD_SIZE * BOARD_SIZE
NUM_MOVE_PLANES = 73
POLICY_SIZE = BOARD_SQUARES * NUM_MOVE_PLANES
UNDER_PROMOTION_PLANE_START = 64

# Channel layout for board_to_tensor:
#   0-5   : white pawn, knight, bishop, rook, queen, king
#   6-11  : black pawn, knight, bishop, rook, queen, king
#   12    : side to move (1.0 for White, 0.0 for Black)
#   13-16 : castling rights (white kingside, white queenside,
#           black kingside, black queenside)
#   17    : half-move clock normalized by 100 and clipped to [0, 1]
_PIECE_CHANNEL: dict[tuple[bool, int], int] = {
    (chess.WHITE, chess.PAWN): 0,
    (chess.WHITE, chess.KNIGHT): 1,
    (chess.WHITE, chess.BISHOP): 2,
    (chess.WHITE, chess.ROOK): 3,
    (chess.WHITE, chess.QUEEN): 4,
    (chess.WHITE, chess.KING): 5,
    (chess.BLACK, chess.PAWN): 6,
    (chess.BLACK, chess.KNIGHT): 7,
    (chess.BLACK, chess.BISHOP): 8,
    (chess.BLACK, chess.ROOK): 9,
    (chess.BLACK, chess.QUEEN): 10,
    (chess.BLACK, chess.KING): 11,
}

# Queen-like directions in (file delta, rank delta) order:
# north, northeast, east, southeast, south, southwest, west, northwest.
# Planes 0-55 use 8 directions x 7 distances (plane = direction * 7 + distance - 1).
_QUEEN_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
)
_QUEEN_DIRECTION_TO_INDEX = {
    direction: index for index, direction in enumerate(_QUEEN_DIRECTIONS)
}

# Knight moves use planes 56-63.
_KNIGHT_DELTAS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
)
_KNIGHT_DELTA_TO_INDEX = {
    delta: index for index, delta in enumerate(_KNIGHT_DELTAS)
}

# Underpromotions use planes 64-72:
#   64 + direction * 3 + piece
# where direction is 0 (left capture), 1 (forward push), 2 (right capture)
# from the moving side's point of view, and piece is knight, bishop, or rook.
_UNDER_PROMOTION_PIECES: tuple[int, ...] = (
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
)
_UNDER_PROMOTION_DIRECTIONS: dict[bool, tuple[tuple[int, int], ...]] = {
    chess.WHITE: ((-1, 1), (0, 1), (1, 1)),
    chess.BLACK: ((1, -1), (0, -1), (-1, -1)),
}

_KNIGHT_PLANE_START = 56
_UNDER_PROMOTION_DIRECTION_COUNT = 3


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    """Convert any chess position into a float32 tensor of shape (18, 8, 8).

    The tensor encodes 12 piece planes, the side to move, four castling
    rights, and the half-move clock normalized by 100 for the fifty-move rule.
    """
    tensor = np.zeros((INPUT_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    for square, piece in board.piece_map().items():
        channel = _PIECE_CHANNEL[(piece.color, piece.piece_type)]
        rank = chess.square_rank(square)
        file = chess.square_file(square)
        tensor[channel, rank, file] = 1.0

    if board.turn == chess.WHITE:
        tensor[12, :, :] = 1.0

    tensor[13, :, :] = float(board.has_kingside_castling_rights(chess.WHITE))
    tensor[14, :, :] = float(board.has_queenside_castling_rights(chess.WHITE))
    tensor[15, :, :] = float(board.has_kingside_castling_rights(chess.BLACK))
    tensor[16, :, :] = float(board.has_queenside_castling_rights(chess.BLACK))

    halfmove_clock = max(0, min(int(board.halfmove_clock), 100))
    tensor[17, :, :] = halfmove_clock / 100.0

    return torch.from_numpy(tensor)


def encode_move(move: chess.Move) -> int:
    """Map any legal chess move (including underpromotions) to 0..4671.

    Each move is identified by its from-square and one of 73 planes:
      0-55  : queen-like moves (8 directions x 7 distances; includes queen
              promotions and castling, which are ordinary king moves)
      56-63 : knight moves
      64-72 : underpromotions to knight, bishop, or rook (left capture,
              forward push, or right capture)
    """
    from_square = move.from_square
    to_square = move.to_square
    if from_square is None or to_square is None:
        raise ValueError("Null moves do not have a policy index.")
    if not (0 <= from_square < BOARD_SQUARES and 0 <= to_square < BOARD_SQUARES):
        raise ValueError(f"Move has invalid squares: {move!r}.")

    file_delta = chess.square_file(to_square) - chess.square_file(from_square)
    rank_delta = chess.square_rank(to_square) - chess.square_rank(from_square)
    promotion = move.promotion

    if promotion in _UNDER_PROMOTION_PIECES:
        # A legal underpromotion always lands on the opponent's back rank,
        # which identifies the moving side without needing the board.
        to_rank = chess.square_rank(to_square)
        if to_rank == 7:
            moving_color = chess.WHITE
        elif to_rank == 0:
            moving_color = chess.BLACK
        else:
            raise ValueError(
                f"Underpromotion does not land on a back rank: {move!r}."
            )

        directions = _UNDER_PROMOTION_DIRECTIONS[moving_color]
        try:
            direction_index = directions.index((file_delta, rank_delta))
        except ValueError as exc:
            raise ValueError(
                f"Invalid underpromotion geometry for move: {move!r}."
            ) from exc

        piece_index = _UNDER_PROMOTION_PIECES.index(promotion)
        plane = (
            UNDER_PROMOTION_PLANE_START
            + direction_index * _UNDER_PROMOTION_DIRECTION_COUNT
            + piece_index
        )
        return from_square * NUM_MOVE_PLANES + plane

    if promotion is None or promotion == chess.QUEEN:
        knight_plane = _KNIGHT_DELTA_TO_INDEX.get((file_delta, rank_delta))
        if knight_plane is not None:
            plane = _KNIGHT_PLANE_START + knight_plane
            return from_square * NUM_MOVE_PLANES + plane

        distance = max(abs(file_delta), abs(rank_delta))
        if distance == 0 or distance > 7:
            raise ValueError(f"Move is not a valid queen or knight move: {move!r}.")
        if file_delta % distance != 0 or rank_delta % distance != 0:
            raise ValueError(f"Move is not a valid queen or knight move: {move!r}.")

        unit_direction = (file_delta // distance, rank_delta // distance)
        direction_index = _QUEEN_DIRECTION_TO_INDEX.get(unit_direction)
        if direction_index is None:
            raise ValueError(f"Move is not a valid queen or knight move: {move!r}.")

        plane = direction_index * 7 + (distance - 1)
        return from_square * NUM_MOVE_PLANES + plane

    raise ValueError(f"Unsupported promotion piece in move: {move!r}.")


class ResidualBlock(nn.Module):
    """A standard two-convolution residual block with batch normalization."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class GammoNet(nn.Module):
    """Compact policy-and-value ResNet for Gammo Bot.

    The default architecture has 6 residual blocks with 128 channels and
    about 2.86 million parameters. The policy head produces 4,672 logits
    (from-square x 73 move planes), and the value head produces one tanh
    scalar in [-1, 1] from White's point of view.
    """

    def __init__(
        self,
        num_res_blocks: int = 6,
        channels: int = 128,
        value_hidden: int = 512,
    ) -> None:
        super().__init__()
        self.num_res_blocks = num_res_blocks
        self.channels = channels
        self.value_hidden = value_hidden

        self.stem = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.residual_blocks = nn.Sequential(
            *(ResidualBlock(channels) for _ in range(num_res_blocks))
        )

        # Policy head: one logit plane per move plane at every from-square.
        # Converting [B, 73, 8, 8] to [B, 8, 8, 73] before flattening makes
        # the output index equal to from_square * 73 + move_plane.
        self.policy_conv = nn.Conv2d(channels, NUM_MOVE_PLANES, kernel_size=1)

        # Value head: a small convolutional stem followed by a two-layer MLP.
        self.value_conv = nn.Conv2d(channels, 32, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * BOARD_SQUARES, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (policy logits of shape [B, 4672], value of shape [B, 1])."""
        batch_size = x.size(0)

        features = self.stem(x)
        features = self.residual_blocks(features)

        policy = self.policy_conv(features)
        policy = policy.permute(0, 2, 3, 1).contiguous()
        policy = policy.view(batch_size, POLICY_SIZE)

        value = F.relu(self.value_bn(self.value_conv(features)))
        value = value.reshape(batch_size, -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value

    @torch.no_grad()
    def evaluate_position(self, board: chess.Board) -> tuple[torch.Tensor, float]:
        """Evaluate a position, returning policy probabilities and a value.

        The value is always from White's perspective: +1 favors White and
        -1 favors Black. The network's training/eval mode is preserved.
        """
        was_training = self.training
        self.eval()
        try:
            device = next(self.parameters()).device
            inputs = board_to_tensor(board).unsqueeze(0).to(device)
            policy_logits, value = self.forward(inputs)
            policy_probabilities = torch.softmax(policy_logits, dim=1).squeeze(0)
            value_scalar = float(value.reshape(-1)[0].item())
            return policy_probabilities, value_scalar
        finally:
            self.train(was_training)

    def select_best_move(self, board: chess.Board) -> chess.Move:
        """Return the legal move with the highest policy-head probability."""
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("Cannot select a move: the position has no legal moves.")

        policy_probabilities, _ = self.evaluate_position(board)
        move_indices = [encode_move(move) for move in legal_moves]
        if len(set(move_indices)) != len(move_indices):
            raise RuntimeError("Move encoding produced duplicate indices for legal moves.")

        index_tensor = torch.tensor(
            move_indices,
            dtype=torch.long,
            device=policy_probabilities.device,
        )
        legal_probabilities = policy_probabilities.index_select(0, index_tensor)
        best_index = int(torch.argmax(legal_probabilities).item())
        return legal_moves[best_index]


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in a model."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _run_sanity_check(model: GammoNet) -> None:
    """Run quick consistency checks on encoding, heads, and legal move choice."""
    model.eval()
    board = chess.Board()

    tensor = board_to_tensor(board)
    if tensor.shape != (INPUT_CHANNELS, BOARD_SIZE, BOARD_SIZE):
        raise AssertionError(f"Unexpected board tensor shape: {tuple(tensor.shape)}.")
    if tensor.dtype != torch.float32:
        raise AssertionError(f"Unexpected board tensor dtype: {tensor.dtype}.")
    if float(tensor[0].sum()) != 8.0 or float(tensor[6].sum()) != 8.0:
        raise AssertionError("Starting pawn planes are incorrect.")
    if not torch.all(tensor[12] == 1.0):
        raise AssertionError("Side-to-move plane is incorrect for White to move.")
    if not torch.all(tensor[13:17] == 1.0):
        raise AssertionError("Castling-rights planes are incorrect for the start position.")
    if float(tensor[17].sum()) != 0.0:
        raise AssertionError("Half-move clock plane is incorrect for the start position.")

    clock_board = chess.Board("8/8/8/8/8/8/8/K6k w - - 50 75")
    clock_tensor = board_to_tensor(clock_board)
    if abs(float(clock_tensor[17, 0, 0]) - 0.5) > 1e-6:
        raise AssertionError("Half-move clock normalization is incorrect.")
    clock_board.halfmove_clock = 150
    if float(board_to_tensor(clock_board)[17, 0, 0]) != 1.0:
        raise AssertionError("Half-move clock clipping is incorrect.")

    legal_moves = list(board.legal_moves)
    legal_indices = [encode_move(move) for move in legal_moves]
    if len(set(legal_indices)) != len(legal_moves):
        raise AssertionError("Move encoding is not unique in the start position.")
    if any(not 0 <= index < POLICY_SIZE for index in legal_indices):
        raise AssertionError("A move index is outside the policy range.")

    underpromotion_count = 0
    for fen in (
        "1r5k/P7/8/8/8/8/8/K7 w - - 0 1",
        "k7/8/8/8/8/8/p7/1R5K b - - 0 1",
    ):
        promotion_board = chess.Board(fen)
        underpromotions = [
            move
            for move in promotion_board.legal_moves
            if move.promotion in _UNDER_PROMOTION_PIECES
        ]
        if len(underpromotions) != 6:
            raise AssertionError("Expected six legal underpromotions in the test position.")
        underpromotion_indices = [encode_move(move) for move in underpromotions]
        if len(set(underpromotion_indices)) != len(underpromotions):
            raise AssertionError("Underpromotion encoding is not unique.")
        underpromotion_count += len(underpromotions)

    rng = random.Random(2024)
    positions_checked = 0
    moves_checked = 0
    for _ in range(8):
        random_board = chess.Board()
        for _ in range(60):
            if random_board.is_game_over():
                break
            moves = list(random_board.legal_moves)
            indices = [encode_move(move) for move in moves]
            if len(set(indices)) != len(moves):
                raise AssertionError("Move encoding is not unique in a random position.")
            if any(not 0 <= index < POLICY_SIZE for index in indices):
                raise AssertionError("A legal move encoded outside the policy range.")
            positions_checked += 1
            moves_checked += len(moves)
            random_board.push(rng.choice(moves))

    with torch.no_grad():
        policy_logits, value = model(tensor.unsqueeze(0))
    if policy_logits.shape != (1, POLICY_SIZE):
        raise AssertionError(f"Unexpected policy shape: {tuple(policy_logits.shape)}.")
    if value.shape != (1, 1):
        raise AssertionError(f"Unexpected value shape: {tuple(value.shape)}.")
    if not bool(torch.isfinite(policy_logits).all()):
        raise AssertionError("Policy logits contain non-finite values.")
    value_scalar = float(value.item())
    if not -1.0 <= value_scalar <= 1.0:
        raise AssertionError("Value output is outside [-1, 1].")

    best_move = model.select_best_move(board)
    if not board.is_legal(best_move):
        raise AssertionError("select_best_move returned an illegal move.")

    print(f"Board tensor: shape {tuple(tensor.shape)}, dtype {tensor.dtype}")
    print(f"Start position: {len(legal_moves)} legal moves encoded uniquely")
    print(f"Underpromotions: {underpromotion_count} underpromotions encoded uniquely")
    print(
        f"Random-position check: {moves_checked:,} legal moves across "
        f"{positions_checked} positions"
    )
    print(
        f"Policy output: shape {tuple(policy_logits.shape)}; "
        f"value output: {value_scalar:+.4f} (tanh bounded)"
    )
    print(f"Selected opening move: {best_move.uci()} (legal)")
    print("Sanity check passed.")


if __name__ == "__main__":
    gammo_model = GammoNet()
    print(f"Gammo Bot parameter count: {count_parameters(gammo_model):,}")
    _run_sanity_check(gammo_model)
