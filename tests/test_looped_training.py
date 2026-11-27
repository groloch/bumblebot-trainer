import unittest

import torch

from bumblebot_trainer.modeling import LoopedChessModel
from bumblebot_trainer.tracking import AccumulationBuffer, MetricLogger
from bumblebot_trainer.tracking.metric_logger import accumulate_loop_metrics, log_loop_metrics
from bumblebot_trainer.utils import ChessConstants, build_model_config


class LoopedTrainingTests(unittest.TestCase):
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
        extra = {'legal': torch.zeros(2, 64, 64), 'history': torch.randn(2, 64, 91)}
        targets = {
            'policy': torch.tensor([17]),
            'value': torch.tensor([[0.6, 0.1, 0.3]]),
            'qvalue': torch.tensor([0.3]),
            'valid_policy_indices': torch.tensor([0]),
            'valid_value_indices': torch.tensor([1]),
        }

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
        for partial_step in range(2):
            outputs = []
            for loop in (3, 4, 5):
                policy = torch.arange(8).float().neg().roll(loop)
                loss = torch.tensor(loop + partial_step, dtype=torch.float32)
                outputs.append(({'policy': policy.unsqueeze(0)}, dict.fromkeys(weights, loss)))
            accumulate_loop_metrics(buffer, stats, outputs, torch.tensor([4]), weights, partial_step)
        log_loop_metrics(logger, buffer, stats)

        for prefix, mean, accuracy in (('', 5.5, 0), ('back1/', 4.5, 1), ('back2/', 3.5, 0)):
            for name, weight in weights.items():
                self.assertEqual(logger.metrics[f'{prefix}{name}_loss_unscaled'].get_value(), mean)
                self.assertEqual(logger.metrics[f'{prefix}{name}_loss'].get_value(), mean * weight)
            self.assertEqual(logger.metrics[f'{prefix}policy_accuracy'].get_value(), accuracy)
            self.assertIn(f'{prefix}policy_top3_accuracy', logger.metrics)
        self.assertEqual(stats.sum().item(), 0)
