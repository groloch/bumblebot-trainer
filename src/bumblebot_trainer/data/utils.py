import regex as re
from dataclasses import dataclass

import torch
import chess
from huggingface_hub import list_repo_tree
import numpy as np

from ..utils import eval_to_playerwinpercent, get_move_id, ChessConstants

from typing import Literal, Optional

@dataclass
class VariationNode:
    """Helper for distributional policy targets.
    Any one of cp, mate, expected_result or probability should be provided.
    See process_item for more details on how these are used.
    """
    move: str
    cp: Optional[int] = None
    mate: Optional[int] = None
    expected_result: Optional[float] = None
    probability: Optional[float] = None


class WdlDataset:
    """Utility function for datasets that have wdl value annotations
    """
    def __init__(self):
        pass

    def _get_nodes(self, board: chess.Board, game, position_idx: int):
        legal_moves = sorted(move.uci() for move in board.legal_moves)
        policy = game['policies'][position_idx]

        if len(legal_moves) != len(policy):
            raise ValueError('Policy length does not match the number of legal moves')

        return [
            VariationNode(move=move, probability=percentage/100.0)
            for move, percentage in zip(legal_moves, policy)
        ]

    def _get_nearest_pair(self, values_a, values_b, position_idx: int) -> tuple[float, float]:
        """Get nearest q, d values from a game where there may be missing q or d values.
        This is a very rare occurence but still needs to be adressed.
        """
        for distance in range(len(values_a)):
            for candidate_idx in (position_idx - distance, position_idx + distance):
                if 0 <= candidate_idx < len(values_a) and candidate_idx < len(values_b):
                    value_a = values_a[candidate_idx]
                    value_b = values_b[candidate_idx]
                    if (value_a is not None and value_b is not None
                            and np.isfinite(value_a) and np.isfinite(value_b)):
                        return float(value_a), float(value_b)
        return 0.5, 0.5

    def _get_wdl_and_q(self, game, turn, position_idx: int) -> torch.Tensor:
        """Convert lc0's expected score and draw probability to side-to-move WDL targets.
        """
        value, dvalue = self._get_nearest_pair(
            game['qvalues'], game['dvalues'], position_idx
        )

        if turn == chess.BLACK:
            value = -value

        win = (1+value-dvalue)/2.0
        loss = (1-value-dvalue)/2.0
        wdl = torch.as_tensor([win, dvalue, loss], dtype=torch.float)
        q_value = torch.tensor(value)
        return wdl, q_value


def san_to_uci(movetext: str, start_fen: str = chess.STARTING_FEN, chess960: bool = True) -> list[str]:
    """Convert a san movetext string to a list of uci moves.
    chess960 should be set to true to get king->rook castling moves encodings
    """
    movetext = re.sub(r'\{[^}]*\}', '', movetext)
    board = chess.Board(start_fen, chess960=chess960)
    uci_moves = []
    for token in movetext.split():
        if token.endswith('.') or token in ('1-0', '0-1', '1/2-1/2', '*'):
            continue
        token = token.rstrip('?!')
        move = board.parse_san(token)
        uci_moves.append(move.uci())
        board.push(move)
    return uci_moves


def _encode_history(board: chess.Board, planes: torch.Tensor, *, include_current: bool) -> None:
    """Walk the original stack and encode each position from the root player's perspective."""
    position = board.copy()
    root_turn = board.turn
    for offset in range(0, planes.shape[1], 13):
        if offset or not include_current:
            if not position.move_stack:
                break
            position.pop()

        if position.is_repetition(2):
            planes[:, offset + 12] = 1.0

        for square, piece in position.piece_map().items():
            if root_turn == chess.BLACK:
                square = chess.square_mirror(square)
            color_offset = 0 if piece.color == root_turn else 6
            planes[square, offset + color_offset + piece.piece_type - 1] = 1.0


def encode_board(
        board: chess.Board,
        encoding_type: Literal['simplified', 'lc0', 'legal', 'custom_history'] = 'simplified',
        *,
        include_legal_move_mask: bool = False,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Encodes a board state into tokens for the specified encoding type.
    Supports:
    - lc0 encoding: 112 planes, 8-plies move history with information on repetitions
    - simplified: 18 planes, only current position information
    - legal: 18+64 planes, same as simplified but also contains information over legal moves
    - custom_history: simplified tokens with seven historical positions in extra['history']
    All encodings return a legal from-square/to-square matrix in extra['legal'].
    The optional policy mask distinguishes all promotion types.
    """
    original_board = board
    black_turn = board.turn == chess.BLACK
    if black_turn:
        board = board.mirror()

    legal = torch.zeros(64, 64, dtype=torch.float32)
    legal_move_ids = []
    for move in board.legal_moves:
        legal[move.from_square, move.to_square] = 1.0
        if include_legal_move_mask:
            legal_move_ids.append(get_move_id(move, board.turn))

    extra = {'legal': legal}
    if include_legal_move_mask:
        legal_move_mask = torch.zeros(ChessConstants.NUM_POLICY_CLASSES, dtype=torch.bool)
        legal_move_mask[legal_move_ids] = True
        extra['legal_move_mask'] = legal_move_mask

    attacks = torch.zeros(64, 64, dtype=torch.float32)
    for to_square in range(64):
        for from_square in board.attackers(not board.turn, to_square):
            attacks[to_square, from_square] = 1.0 # opponents attakcs: shifted perspective

    extra['attacks'] = attacks


    if encoding_type == 'lc0':
        tokens = torch.zeros((64, 112), dtype=torch.float32)
        _encode_history(original_board, tokens[:, :104], include_current=True)
        extra['history'] = tokens[:, 13:104]

        if board.has_queenside_castling_rights(chess.WHITE):
            tokens[:, 104] = 1.0
        if board.has_kingside_castling_rights(chess.WHITE):
            tokens[:, 105] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            tokens[:, 106] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            tokens[:, 107] = 1.0

        if black_turn:
            tokens[:, 108] = 1.0

        tokens[:, 109] = board.halfmove_clock / 100.0
        if board.ep_square is not None:
            tokens[board.ep_square, 110] = 1.0

        # plane 111 is unused

        return tokens, extra

    if encoding_type == 'simplified':
        tokens = torch.zeros((64, 18), dtype=torch.float32)
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is not None:
                piece_type = piece.piece_type - 1
                color_offset = 0 if piece.color == chess.WHITE else 6
                tokens[square, piece_type + color_offset] = 1.0
        if board.has_kingside_castling_rights(chess.WHITE):
            tokens[:, 12] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            tokens[:, 13] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            tokens[:, 14] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            tokens[:, 15] = 1.0
        tokens[:, 16] = board.halfmove_clock / 100.0
        if board.ep_square is not None:
            tokens[board.ep_square, 17] = 1.0

        return tokens, extra

    if encoding_type == 'legal':
        tokens = torch.zeros((64, 18+64), dtype=torch.float32)
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is not None:
                piece_type = piece.piece_type - 1
                color_offset = 0 if piece.color == chess.WHITE else 6
                tokens[square, piece_type + color_offset] = 1.0
        if board.has_kingside_castling_rights(chess.WHITE):
            tokens[:, 12] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            tokens[:, 13] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            tokens[:, 14] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            tokens[:, 15] = 1.0
        tokens[:, 16] = board.halfmove_clock / 100.0
        if board.ep_square is not None:
            tokens[board.ep_square, 17] = 1.0

        tokens[:, 18:] = legal
        return tokens, extra

    if encoding_type == 'custom_history':
        tokens = torch.zeros((64, 18), dtype=torch.float32)
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is not None:
                piece_type = piece.piece_type - 1
                color_offset = 0 if piece.color == chess.WHITE else 6
                tokens[square, piece_type + color_offset] = 1.0
        if board.has_kingside_castling_rights(chess.WHITE):
            tokens[:, 12] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            tokens[:, 13] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            tokens[:, 14] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            tokens[:, 15] = 1.0
        tokens[:, 16] = board.halfmove_clock / 100.0
        if board.ep_square is not None:
            tokens[board.ep_square, 17] = 1.0

        history = torch.zeros((64, 13 * 7), dtype=torch.float32)
        _encode_history(original_board, history, include_current=False)
        extra['history'] = history
        return tokens, extra

    raise ValueError(f"Unknown encoding type: {encoding_type}")
    return None

def process_item(
        board: chess.Board,
        nodes: list[VariationNode],
        encoding: str,
        temperature: float = 0.1,
        value: Optional[float | torch.Tensor] = None,
        qvalue: Optional[float | torch.Tensor] = None,
        policy_valid: bool | None = None,
        value_valid: bool | None = None,
        qvalue_valid: bool | None = None,
        **kwargs):
    """Utility function for datasets that converts chess position
    into batchable model inputs.
    """
    tokens, extra = encode_board(board, encoding, include_legal_move_mask=True)

    indices = torch.zeros((len(nodes),), dtype=torch.long)
    evals = torch.zeros((len(nodes),), dtype=torch.float)

    does_reweight = all(node.probability is None for node in nodes)

    for i, node in enumerate(nodes):
        if node.probability is not None:
            expected_result = node.probability
        elif node.expected_result is not None:
            expected_result = node.expected_result
        else:
            winpercent = eval_to_playerwinpercent(node.cp, node.mate)
            if board.turn == chess.BLACK and winpercent != -100:
                winpercent = 100.0 - winpercent
            expected_result = winpercent / 100.0

        move = chess.Move.from_uci(node.move)
        if board.is_castling(move):
            # Annotations may use either UCI castling notation.
            move = chess.Move.from_uci(board.uci(move))
        indices[i] = get_move_id(move, board.turn)
        evals[i] = expected_result

    policy_target = torch.full((ChessConstants.NUM_POLICY_CLASSES,), float('-inf'), dtype=torch.float)
    policy_target[indices] = evals

    if len(nodes) == 0:
        policy_target.zero_()
    elif does_reweight:
        policy_target = policy_target / temperature
        policy_target = torch.softmax(policy_target, dim=-1)
    else:
        policy_target = policy_target.nan_to_num(neginf=0)

    if value is not None:
        if isinstance(value, torch.Tensor):
            value_target = value
        else:
            value_target = torch.tensor(value)
    else:
        value_target = torch.zeros(3, dtype=torch.float)

    if qvalue is not None:
        if isinstance(qvalue, torch.Tensor):
            qvalue_target = qvalue.float().reshape(())
        else:
            qvalue_target = torch.tensor(qvalue, dtype=torch.float)
    else:
        qvalue_target = torch.zeros((), dtype=torch.float)

    if policy_valid is None:
        policy_valid = len(nodes) > 0
    if value_valid is None:
        value_valid = value is not None
    if qvalue_valid is None:
        qvalue_valid = qvalue is not None

    target_dict = {
        'policy': policy_target,
        'legal_move_mask': extra.pop('legal_move_mask'),
        'value': value_target,
        'qvalue': qvalue_target,
        'policy_mask': torch.tensor(policy_valid, dtype=torch.bool),
        'value_mask': torch.tensor(value_valid, dtype=torch.bool),
        'qvalue_mask': torch.tensor(qvalue_valid, dtype=torch.bool),
    }

    extra = {**extra, **kwargs}

    return (
        tokens,
        target_dict,
        extra
    )

def _backrank_sparse(board: chess.Board) -> bool:
    first_rank = 0xFF
    last_rank = 0xFF << 56

    white_pieces = board.occupied_co[chess.WHITE]
    black_pieces = board.occupied_co[chess.BLACK]

    white_backrank_count = bin(first_rank & white_pieces).count('1')
    black_backrank_count = bin(last_rank & black_pieces).count('1')

    return white_backrank_count < 4 or black_backrank_count < 4

def _majors_and_minors(board: chess.Board) -> int:
    occupied = board.occupied
    kings = board.kings
    pawns = board.pawns
    return bin(occupied & ~(kings | pawns)).count('1')

def _score(y: int, white: int, black: int) -> int:
    if white == 0 and black == 0:
        return 0

    if white == 1 and black == 0:
        return 1 + (8 - y)
    elif white == 2 and black == 0:
        return (2 + (y - 2)) if y > 2 else 0
    elif white == 3 and black == 0:
        return (3 + (y - 1)) if y > 1 else 0
    elif white == 4 and black == 0:
        return (3 + (y - 1)) if y > 1 else 0

    elif white == 0 and black == 1:
        return 1 + y
    elif white == 1 and black == 1:
        return 5 + abs(4 - y)
    elif white == 2 and black == 1:
        return 4 + (y - 1)
    elif white == 3 and black == 1:
        return 5 + (y - 1)

    elif white == 0 and black == 2:
        return (2 + (6 - y)) if y < 6 else 0
    elif white == 1 and black == 2:
        return 4 + (7 - y)
    elif white == 2 and black == 2:
        return 7

    elif white == 0 and black == 3:
        return (3 + (7 - y)) if y < 7 else 0
    elif white == 1 and black == 3:
        return 5 + (7 - y)

    elif white == 0 and black == 4:
        return (3 + (7 - y)) if y < 7 else 0

    return 0


def _mixedness(board: chess.Board) -> int:
    small_square = 0x0303

    total_score = 0
    white_pieces = board.occupied_co[chess.WHITE]
    black_pieces = board.occupied_co[chess.BLACK]

    for y in range(7):
        for x in range(7):
            region = small_square << (x + 8 * y)

            white_count = bin(white_pieces & region).count('1')
            black_count = bin(black_pieces & region).count('1')

            total_score += _score(y + 1, white_count, black_count)

    return total_score

def get_game_phase(board: chess.Board) -> str:
    """Gamephase classification, adapted from Lichess own codebase.
    """
    majors_minors = _majors_and_minors(board)

    if majors_minors <= 6:
        return 'endgame'

    is_sparse = _backrank_sparse(board)
    mix = _mixedness(board)

    if majors_minors <= 10 or is_sparse or mix > 150:
        return 'middlegame'

    return 'opening'

def parse_result(result_str: Literal['1-0', '1/2-1/2', '0-1']) -> int:
    """Parses a string result into a integer result.
    In case of: return value
    White wins: 1
    Draw: 0
    Black wins: -1

    Args:
        result_str (str): a string representing a chess game result in san notation

    Raises:
        ValueError: if the result is not parsable because of wrong format

    Returns:
        int: parsed result (1, 0, or -1)
    """
    match(result_str):
        case '1-0':
            return 1
        case '1/2-1/2':
            return 0
        case '0-1':
            return -1
        case '*':
            return 0
        case '':
            return 0
        case _:
            raise ValueError(f'Unable to parse chess game result {result_str}')

def get_lichess_files_for_year(year: int, limit: int | None = None) -> list[str]:
    """Utility function to fetch yearly data from lichess' standard chess games dataset
    """
    files = list_repo_tree(
        'Lichess/standard-chess-games',
        repo_type='dataset',
        path_in_repo=f'data/year={year}',
        recursive=True,
    )
    paths = []
    for file in files:
        if file.path.endswith('.parquet'):
            paths.append(file.path)
            if limit is not None and len(paths) >= limit:
                break
    return sorted(paths)
