import unittest

import torch

from bumblebot_trainer.modeling import LoopedChessModel
from bumblebot_trainer.modeling.loss import PolicyLoss
from bumblebot_trainer.tracking import AccumulationBuffer, MetricLogger
from bumblebot_trainer.tracking.metric_logger import accumulate_loop_metrics, log_loop_metrics
from bumblebot_trainer.tracking.metrics import policy_accuracy_stats
from bumblebot_trainer.utils import ChessConstants, build_model_config


class LoopedTrainingTests(unittest.TestCase):
    def test_policy_accuracy_ranks_predictions_and_dense_targets_over_legal_moves(self):
        logits = torch.tensor([[2., 100., 1., 99.], [1., 100., 2., 99.], [0., 0., 0., 0.]])
        teacher_logits = torch.tensor([[4., 0., 3., 100.]]).expand_as(logits)
        legal = torch.tensor([[True, False, True, False]] * 2 + [[False] * 4])
        torch.testing.assert_close(
            policy_accuracy_stats(logits, teacher_logits, legal), torch.tensor([[1, 2], [2, 2]]),
        )
        torch.testing.assert_close(
            policy_accuracy_stats(logits, torch.tensor([0, 1, 0]), legal),
            torch.tensor([[1, 2], [1, 2]]),
        )

    def test_policy_cross_entropy_ignores_illegal_logits_and_terminal_rows(self):
        logits = torch.tensor([[1., 1000., 3.], [4., 5., 6.]], requires_grad=True)
        target = torch.tensor([[0.8, 0., 0.2], [0., 0., 0.]])
        legal = torch.tensor([[True, False, True], [False, False, False]])
        loss_fn = PolicyLoss(label_smoothing=0.2)
        restricted_logits = logits.detach()[:1, [0, 2]].requires_grad_()
        expected = torch.nn.functional.cross_entropy(
            restricted_logits, target[:1, [0, 2]], label_smoothing=0.2,
        )

        actual = loss_fn(logits, target, legal)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(logits.grad[legal], restricted_logits.grad.flatten())
        self.assertEqual(logits.grad[~legal].count_nonzero().item(), 0)

    def test_all_retained_passes_backpropagate(self):
        torch.manual_seed(7)
        config = build_model_config({
            'input_size': 18,
            'hidden_size': 16,
            'intermediate_size': 32,
            'encoder_name': 'looped',
            'encoder': {
                'num_layers': 5,
                'num_looped_layers': 3,
                'intermediate_size': 32,
                'num_heads': 2,
                'compressed_dim': 4,
                'smolgen_dim': 8,
                'gen_dim': 8,
                'layer_dropout_max': 0.0,
            },
        })
        model = LoopedChessModel(config, loops=5, loops_losses=3)
        tokens = torch.randn(2, 64, 18)
        extra = {
            'legal': torch.zeros(2, 64, 64),
            'history': torch.randn(2, 64, 91),
            'attacks': torch.zeros(2, 64, 64),
        }
        targets = {
            'policy': torch.tensor([17]),
            'legal_move_mask': torch.zeros(1, ChessConstants.NUM_POLICY_CLASSES, dtype=torch.bool),
            'value': torch.tensor([[0.6, 0.1, 0.3]]),
            'qvalue': torch.tensor([0.3]),
            'valid_policy_indices': torch.tensor([0]),
            'valid_value_indices': torch.tensor([1]),
        }
        legal_ids = [17, 42, 82]
        targets['legal_move_mask'][:, legal_ids] = True

        passes = []
        with model.encoder.latent_norm.register_forward_hook(
            lambda _module, _inputs, output: passes.append(output)
        ):
            outputs = model(tokens, target=targets, **extra)

        self.assertEqual(len(passes), 3)
        self.assertEqual(len(outputs), 3)
        layer_weight = model.encoder.core[0].ffn.gate.weight
        for latent, (logits, losses) in zip(passes, outputs, strict=True):
            expected = model.policy_head(latent[:1]).logits
            torch.testing.assert_close(logits['policy'], expected)
            torch.testing.assert_close(
                losses['policy'],
                torch.nn.functional.cross_entropy(
                    expected[:, legal_ids], torch.tensor([0]), label_smoothing=0.05,
                ),
            )
            self.assertEqual(tuple(logits['value'].shape), (1, 3))
            grad, = torch.autograd.grad(sum(losses.values()), layer_weight, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)

        with torch.no_grad():
            torch.testing.assert_close(model.embed(tokens, **extra).squares_embeddings, passes[-1])
        targets = {name: target[:0] for name, target in targets.items()}
        empty_outputs = model(tokens, target=targets, **extra)
        for logits, losses in empty_outputs:
            self.assertEqual(tuple(logits['policy'].shape), (0, ChessConstants.NUM_POLICY_CLASSES))
            self.assertEqual(tuple(logits['value'].shape), (0, 3))
            self.assertEqual(sum(losses.values()).item(), 0.0)

    def test_metrics_are_indexed_back_from_the_final_pass(self):
        buffer = AccumulationBuffer(2, torch.device('cpu'), dtype=torch.float32)
        stats = torch.zeros(3, 2, 2, dtype=torch.long)
        logger = MetricLogger(use_mlflow=False)
        weights = {'policy': 1.0, 'value': 0.5, 'qvalue': 0.25}
        legal = torch.tensor([[True, False, False, False, True, False, True, True]])
        for partial_step in range(2):
            outputs = []
            for loop in (3, 4, 5):
                policy = torch.arange(8).float().neg().roll(loop)
                loss = torch.tensor(loop + partial_step, dtype=torch.float32)
                outputs.append(({'policy': policy.unsqueeze(0)}, dict.fromkeys(weights, loss)))
            accumulate_loop_metrics(
                buffer, stats, outputs, torch.tensor([4]), weights, partial_step, legal_move_mask=legal,
            )
        log_loop_metrics(logger, buffer, stats)

        for prefix, mean, accuracy in (('', 5.5, 0), ('back1/', 4.5, 1), ('back2/', 3.5, 1)):
            for name, weight in weights.items():
                self.assertEqual(logger.metrics[f'{prefix}{name}_loss_unscaled'].get_value(), mean)
                self.assertEqual(logger.metrics[f'{prefix}{name}_loss'].get_value(), mean * weight)
            self.assertEqual(logger.metrics[f'{prefix}policy_accuracy'].get_value(), accuracy)
            self.assertEqual(logger.metrics[f'{prefix}policy_top3_accuracy'].get_value(), accuracy)
        self.assertEqual(stats.sum().item(), 0)
