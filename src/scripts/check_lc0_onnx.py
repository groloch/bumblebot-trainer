"""Validate LC0 encoding, promotion remapping and ONNX/PyTorch parity.

Run with PYTHONPATH=src .venv/bin/python src/scripts/check_lc0_onnx.py
"""
import numpy as np
import chess
from bumblebot_trainer.eval.onnx_policy import Lc0OnnxPolicyModel, encode_lc0_position
from bumblebot_trainer.utils import get_move_id


def main():
    positions = []
    for fen in [chess.STARTING_FEN,
                '7k/P7/8/8/8/8/8/7K w - - 0 1',
                '7k/8/8/8/8/8/p7/7K b - - 0 1',
                'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1']:
        board = chess.Board(fen, chess960=True)
        position = encode_lc0_position(board, 1)
        positions.append(position)
        ids = position['extra']['lc0_move_ids']
        indices = position['extra']['lc0_policy_indices']
        assert set(ids) == {get_move_id(m, board.turn) for m in board.legal_moves}
        assert len(set(indices)) == len(indices)
        for move in board.legal_moves:
            if move.promotion:
                source = indices[np.flatnonzero(ids == get_move_id(move, board.turn))[0]]
                assert (source < 1792) == (move.promotion == chess.KNIGHT)
        # Make every LC0 logit distinct to prove all legal moves are scattered
        # to the exact Bumblebot id (including all four promotions).
        fake = object.__new__(Lc0OnnxPolicyModel)
        fake.input_dtypes = {'x': np.float32}
        fake.tokens_input = 'x'
        fake.legal_input = None
        fake.fixed_batch_size = None
        fake._run = lambda tokens, extra: np.arange(1858, dtype=np.float32)[None, :]
        remapped = fake.predict_positions([position])[0]
        np.testing.assert_array_equal(remapped[ids], indices)
        assert np.isfinite(remapped).sum() == len(ids)
    # LC0 keeps history when Black is to move; python-chess mirror() clears it.
    board = chess.Board()
    board.push_uci('e2e4')
    encoded = encode_lc0_position(board, 1)['tokens']
    assert encoded[13:25].sum() == 32
    clock = chess.Board('7k/8/8/8/8/8/8/K7 w - - 37 50')
    assert np.all(encode_lc0_position(clock, 1)['tokens'][109] == 37)
    for name in ['BT3-swa-2790000', 'BT4-it332']:
        model = Lc0OnnxPolicyModel(f'external/lc0/nets/{name}.onnx', input_format=1, runtime='pytorch')
        tokens = np.stack([p['tokens'] for p in positions])
        reference = model.session.run([model.policy_output], {model.tokens_input: tokens})[0]
        actual = model._run(tokens, {})
        np.testing.assert_allclose(actual, reference, rtol=3e-3, atol=3e-3)
        for row, position in enumerate(positions):
            indices = position['extra']['lc0_policy_indices']
            assert np.argmax(actual[row, indices]) == np.argmax(reference[row, indices])
        print(name, 'passed: encoding, promotions, CPU ONNX / GPU PyTorch parity', flush=True)
        del model


if __name__ == '__main__':
    main()
