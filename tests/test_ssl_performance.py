"""CPU correctness checks; set SSL_TEST_DEVICE=cuda for BF16 GPU checks too."""
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import chess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.bumblebot_trainer.benchmark_ssl import build_benchmark_trainer, synthetic_batch
from src.bumblebot_trainer.config import CFEncoderConfig, SSLPerformanceConfig
from src.bumblebot_trainer.data.ssl.utils import SSLCollator, encode_both_boards
from src.bumblebot_trainer.data.ssl.datasets import T91GamesIterableSSLDataset
from src.bumblebot_trainer.modeling.encoders.cfc import Smolgen, MHA, CFCEncoder
from src.bumblebot_trainer.modeling.heads import ValueHead
from src.bumblebot_trainer.training.ssl_performance import CompiledCrossEntropy
from src.bumblebot_trainer.training.ssl_performance import compile_callable
from src.bumblebot_trainer.training.ssl_step import SSLMetrics
from src.bumblebot_trainer.training.grouped_muon import GroupedMuon
from src.bumblebot_trainer.training.cached_ema import CachedEMA
from src.bumblebot_trainer.tracking import MetricLogger
from src.bumblebot_trainer.utils import load_config_file
from src.bumblebot_trainer.ssl_experiments import campaign_jobs, choose_candidate, quality_trial


def small_config():
    cfg = load_config_file('config/training_config.yaml')
    cfg['model']['hidden_size'] = 32
    cfg['model']['intermediate_size'] = 64
    cfg['model']['encoder'].update(num_layers=2, intermediate_size=64, num_heads=4,
                                   compressed_dim=4, gen_dim=8, smolgen_dim=8)
    cfg['predictor'].update(num_layers=1, num_heads=4, intermediate_size=64)
    cfg['training'].update(batch_size=4, num_workers=0)
    cfg['training']['performance'] = {}
    cfg['data']['max_prediction_depth'] = 2
    return cfg


def compare_gradients(test, function, params, switch, *, atol=1e-12, rtol=1e-10):
    a = function()
    ga = torch.autograd.grad(a.square().sum(), params, retain_graph=False)
    switch()
    b = function()
    gb = torch.autograd.grad(b.square().sum(), params)
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    for x, y in zip(ga, gb):
        torch.testing.assert_close(x, y, atol=atol, rtol=rtol)


class AlgebraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_value_outputs_gradients_and_checkpoint_keys(self):
        torch.manual_seed(1)
        head = ValueHead(16, nn.CrossEntropyLoss()).double()
        x = torch.randn(3, 64, 16, dtype=torch.double, requires_grad=True)
        keys = list(head.state_dict())
        compare_gradients(self, lambda: head(x).logits, [x, *head.parameters()],
                          lambda: setattr(head, 'pooled_attention', True))
        self.assertEqual(keys, list(head.state_dict()))
        self.assertIsNotNone(head.kv_proj.bias)

    def test_smolgen_outputs_and_gradients(self):
        torch.manual_seed(2)
        smolgen = Smolgen(16, 4, 8, 8, 2).double()
        shared = nn.Linear(8, 4096).double()
        x = torch.randn(3, 64, 16, dtype=torch.double, requires_grad=True)
        compare_gradients(self, lambda: smolgen(x, shared),
                          [x, *smolgen.parameters(), *shared.parameters()],
                          lambda: setattr(smolgen, 'pooled_compression', True), atol=1e-10)

    def test_attention_padding_preserves_scale_and_bias_gradient(self):
        torch.manual_seed(3)
        mha = MHA(24, 4, 4, 8, 8).double()
        shared = nn.Linear(8, 4096).double()
        x = torch.randn(2, 64, 24, dtype=torch.double, requires_grad=True)
        pos = torch.randn(64, 24, dtype=torch.double, requires_grad=True)
        compare_gradients(self, lambda: mha(x, shared, pos_embeds=pos),
                          [x, pos, *mha.parameters(), *shared.parameters()],
                          lambda: setattr(mha, 'pad_attention_heads', True), atol=1e-10)

    def test_config_validation(self):
        for values in ({'metric_every': 0}, {'loss_backend': 'typo'},
                       {'compile_components': ['all']}, {'adamw_backend': 'typo'}):
            with self.assertRaises(ValueError):
                SSLPerformanceConfig(**values)
        with self.assertRaises(ValueError):
            CFEncoderConfig(32, 2, 64, 4, 4, 8, 8, layer_dropout_max=1)

    def test_batched_layer_indices_preserve_rng_outputs_and_gradients(self):
        encoder = CFCEncoder(CFEncoderConfig(32, 2, 64, 4, 4, 8, 8)).double().train()
        for batch_size in (1, 4):
            x = torch.randn(batch_size, 64, 32, dtype=torch.double, requires_grad=True)
            for seed in (3, 42, 123):
                encoder.batched_layer_indices = False
                torch.manual_seed(seed)
                original = encoder(x, progress=0.5).squares_embeddings
                grads = torch.autograd.grad(original.square().mean(), [x, *encoder.parameters()],
                                            allow_unused=True)
                rng = torch.get_rng_state()
                encoder.batched_layer_indices = True
                torch.manual_seed(seed)
                batched = encoder(x, progress=0.5).squares_embeddings
                actual = torch.autograd.grad(batched.square().mean(), [x, *encoder.parameters()],
                                             allow_unused=True)
                torch.testing.assert_close(original, batched, atol=0, rtol=0)
                torch.testing.assert_close(rng, torch.get_rng_state(), atol=0, rtol=0)
                for a, b in zip(grads, actual):
                    if a is None or b is None:
                        self.assertIs(a, b)
                    else:
                        torch.testing.assert_close(a, b, atol=0, rtol=0)


class StepTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.trainer = build_benchmark_trainer(small_config(), 'cpu')
        self.trainer.prepare_step()
        self.batch = synthetic_batch(self.trainer, 'cpu')

    def reference(self, batch):
        """Original all-positive loop, independent of SSLStep's routing."""
        t = self.trainer
        tokens, future, target, moves, mask, extra, extra_future = batch
        with torch.no_grad():
            future_raw, target_embed = t.teacher.module.embed(future, **extra_future)
            perceptive_target = {
                'policy': t.teacher.module.policy_head(future_raw).logits.float().softmax(-1),
                'value': t.teacher.module.value_head(future_raw).logits.float().softmax(-1),
            }
        student, logits, losses = t.model(tokens, target, progress=0.5, **extra)
        raw, norm = t.predictor(student.index_select(0, target['valid_ssl_indices']), moves, mask, 0.4)
        ssl = (1 - F.cosine_similarity(norm, target_embed, dim=-1)).mean()
        _, perceptive_losses = t.teacher.module.heads_out(raw, perceptive_target)
        cfg = t.training_config
        return (ssl * cfg.ssl_loss_weight + losses['policy'] * cfg.policy_loss_weight
                + losses['value'] * cfg.value_loss_weight
                + cfg.perceptive_loss_weight * (
                    cfg.policy_loss_weight * perceptive_losses['policy']
                    + cfg.value_loss_weight * perceptive_losses['value'])) / cfg.gradient_accumulation_steps

    def test_production_step_matches_original_loss_and_gradients(self):
        torch.manual_seed(42)
        a = self.reference(self.batch)
        params = self.trainer._trainable_parameters
        ga = torch.autograd.grad(a, params, allow_unused=True)
        torch.manual_seed(42)
        b = self.trainer.step_computation(self.batch, 0.5, 0.4).loss
        gb = torch.autograd.grad(b, params, allow_unused=True)
        torch.testing.assert_close(a, b)
        for x, y in zip(ga, gb):
            if x is None or y is None:
                self.assertIs(x, y)
            else:
                torch.testing.assert_close(x, y)

    def test_independent_objective_gating_and_frozen_head_input_gradients(self):
        cfg = self.trainer.training_config
        cfg.policy_loss_weight = 1
        cfg.value_loss_weight = 0
        cfg.ssl_loss_weight = 0
        out = self.trainer.step_computation(self.batch, 0.5, 0.4, metrics=False)
        out.loss.backward()
        self.assertTrue(any(p.grad is not None for p in self.trainer.predictor.parameters()))
        self.assertTrue(all(p.grad is None for p in self.trainer.teacher.parameters()))
        self.assertTrue(all(p.grad is None for p in self.trainer.model.value_head.parameters()))

    def test_inactive_batch_does_not_update_optimizer_scheduler_or_teacher(self):
        cfg = self.trainer.training_config
        cfg.policy_loss_weight = cfg.value_loss_weight = cfg.ssl_loss_weight = 0
        out = self.trainer.step_computation(self.batch, 0.5, 0.4, metrics=False)
        self.assertIsNone(out.loss)
        before = copy.deepcopy(self.trainer.teacher.state_dict())
        epoch = self.trainer.muon_scheduler.last_epoch
        self.trainer.finish_step(active=False)
        self.assertEqual(epoch, self.trainer.muon_scheduler.last_epoch)
        self.assertFalse(self.trainer.muon_optimizer.state)
        for key, value in self.trainer.teacher.state_dict().items():
            torch.testing.assert_close(value, before[key])

    def test_empty_supervision_and_ssl(self):
        cfg = self.trainer.training_config
        tokens, future, target, moves, mask, extra, future_extra = self.batch
        for key, value in target.items():
            target[key] = value[:0]
        out = self.trainer.step_computation(
            (tokens, future[:0], target, moves[:0], mask[:0], extra, future_extra), 1, 0.4,
        )
        self.assertIsNone(out.loss)
        metrics = SSLMetrics('cpu')
        metrics.update(out)
        self.assertEqual(metrics.read()['policy_accuracy'], 0)

    def test_disabled_diagnostics_are_sampled_without_uninitialized_logits(self):
        cfg = self.trainer.training_config
        cfg.policy_loss_weight = cfg.value_loss_weight = cfg.perceptive_loss_weight = 0
        metrics = SSLMetrics('cpu')
        first = self.trainer.step_computation(self.batch, 0.5, 0.4, metrics=False)
        self.assertEqual(first.policy.shape[0], 0)
        self.assertIsNone(first.losses['policy'])
        metrics.update(first)
        self.assertEqual(metrics.loss_samples[1], 0)
        second = self.trainer.step_computation(self.batch, 0.5, 0.4, metrics=True)
        metrics.update(second)
        values = metrics.read()
        self.assertAlmostEqual(values['policy_loss_unscaled'], second.losses['policy'].item(), places=5)

    def test_training_orchestration_accumulates_and_skips_evaluation_startup(self):
        t = self.trainer
        cfg = t.training_config
        cfg.max_steps = 2
        cfg.gradient_accumulation_steps = 2
        cfg.save_every = 0
        cfg.performance.metric_every = 10
        t.eval_config.every = 0
        t.train_dataloader = [self.batch] * 4
        t.logger = MetricLogger(False)
        with patch('src.bumblebot_trainer.training.ssl.tqdm'):
            t.run()
        self.assertEqual(t.teacher.n_averaged.item(), 2)
        self.assertEqual(t.muon_scheduler.last_epoch, 2)
        self.assertFalse(hasattr(t, 'evaluator'))
        self.assertTrue(all(p.grad is None for p in t._trainable_parameters))

    def test_checkpoint_resume_preserves_ema_and_optimizer(self):
        t = self.trainer
        out = t.step_computation(self.batch, 0.5, 0.4)
        out.loss.backward()
        t.finish_step()
        state = {name: getattr(t, name).state_dict() for name in (
            'model', 'teacher', 'predictor', 'muon_optimizer', 'adamw_optimizer',
            'muon_scheduler', 'adamw_scheduler',
        )}
        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        state = torch.load(stream, weights_only=False)
        other = build_benchmark_trainer(small_config(), 'cpu')
        for name, value in state.items():
            getattr(other, name).load_state_dict(value)
        other.prepare_step()
        self.assertEqual(other.teacher.n_averaged.item(), 1)
        for a, b in zip(t.teacher.parameters(), t.model.parameters()):
            torch.testing.assert_close(a, b)  # First update copies, not blends.
        torch.manual_seed(71)
        t.step_computation(self.batch, 0.5, 0.4).loss.backward()
        t.finish_step()
        torch.manual_seed(71)
        other.step_computation(self.batch, 0.5, 0.4).loss.backward()
        other.finish_step()
        for a, b in zip(t.teacher.parameters(), other.teacher.parameters()):
            torch.testing.assert_close(a, b)


class DataTests(unittest.TestCase):
    def test_streaming_t91_uses_current_wdl_helper(self):
        dataset = T91GamesIterableSSLDataset.__new__(T91GamesIterableSSLDataset)
        dataset.min_moves = 0
        dataset.max_prediction_depth = 2
        dataset.encoding = 'lc0'
        dataset.dataset = [{'movelist': 'g1f3 g8f6 f3g1 f6g8', 'fen': None,
                            'policies': [[5] * 20], 'qvalues': [0.4] * 4, 'dvalues': [0.2] * 4}]
        with patch('src.bumblebot_trainer.data.ssl.datasets.sample_ssl_future_indices', return_value=(0, 2)):
            item = next(iter(dataset))
        torch.testing.assert_close(item[4]['value'], torch.tensor([0.6, 0.2, 0.2]))
        self.assertEqual(item[2].shape, (2, 6))

    def test_pair_fast_path_keeps_history_perspective_and_extras(self):
        for encoding in ('lc0', 'simplified', 'legal'):
            for prefix in ([], ['g1f3'], ['g1f3', 'g8f6', 'f3g1', 'f6g8']):
                board = chess.Board(chess960=True)
                for move in prefix:
                    board.push_uci(move)
                future_moves = ['g8f6', 'b1c3'] if board.turn == chess.BLACK else ['g1f3', 'g8f6']
                kwargs = dict(board=board, nodes=[], nodes_=[], encoding=encoding,
                              min_moves=0, move_idx=0, target_idx=2, movelist=future_moves)
                legacy = encode_both_boards(**kwargs)
                fast = encode_both_boards(**kwargs, include_future_targets=False)
                for i in (0, 1, 2):
                    torch.testing.assert_close(legacy[i], fast[i])
                for i in (5, 6):
                    for key in legacy[i]:
                        torch.testing.assert_close(legacy[i][key], fast[i][key])
                batch = SSLCollator(10, fixed_padding=True)([fast])
                self.assertEqual(batch[3].shape, (1, 10, 6))
                for key in fast[6]:
                    torch.testing.assert_close(batch[6][key][0], fast[6][key])


class OptimizerTests(unittest.TestCase):
    def test_cached_ema_matches_first_update_buffers_and_resume(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
        average = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999),
        )
        cached = copy.deepcopy(average)
        updater = CachedEMA(cached, model)
        for step in range(4):
            with torch.no_grad():
                for param in model.parameters():
                    param.add_(0.01 * (step + 1))
                for buffer in model.buffers():
                    buffer.add_(1)
            average.update_parameters(model)
            updater.update()
            for key, value in average.state_dict().items():
                torch.testing.assert_close(value, cached.state_dict()[key], atol=0, rtol=0)
            if step == 1:
                # Reconstructing after a load must continue EMA, not first-copy.
                updater = CachedEMA(cached, model)

    def test_grouped_muon_preserves_state_and_independent_updates(self):
        torch.manual_seed(321)
        a = [nn.Parameter(torch.randn(*shape)) for shape in ((8, 4), (8, 4), (4, 8), (8, 4))]
        b = [nn.Parameter(p.detach().clone()) for p in a]
        reference = torch.optim.Muon(a, lr=0.001, weight_decay=0.01, adjust_lr_fn='match_rms_adamw')
        grouped = GroupedMuon(b, lr=0.001, weight_decay=0.01, adjust_lr_fn='match_rms_adamw')
        for step in range(3):
            for i, (p, q) in enumerate(zip(a, b)):
                p.grad = None if step == 1 and i == 1 else torch.randn_like(p)
                q.grad = None if p.grad is None else p.grad.clone()
            reference.step()
            grouped.step()
            for p, q in zip(a, b):
                # CPU BF16 baddbmm/addmm agree; allow backend accumulation rounding.
                torch.testing.assert_close(p, q, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(reference.state[p]['momentum_buffer'],
                                           grouped.state[q]['momentum_buffer'])
        # Optimizer type does not change the saved per-parameter schema.
        grouped.load_state_dict(reference.state_dict())
        self.assertEqual(grouped.state_dict()['param_groups'], reference.state_dict()['param_groups'])
        for p, q in zip(a, b):
            torch.testing.assert_close(reference.state[p]['momentum_buffer'],
                                       grouped.state[q]['momentum_buffer'])


class CampaignTests(unittest.TestCase):
    def test_trial_budget_counts_evaluation_and_fixes_suite_seed(self):
        cfg = small_config()
        trainer = build_benchmark_trainer(cfg, 'cpu')
        batch = synthetic_batch(trainer, 'cpu')
        trainer.train_dataloader = torch.utils.data.DataLoader(
            [batch] * 100, batch_size=None, num_workers=0,
        )
        trainer._load_datasets = Mock()
        evaluation_calls = []
        def evaluate(step):
            if not evaluation_calls:
                suite_sample = int(np.random.randint(1_000_000))
                evaluation_calls.append((step, suite_sample))
            else:
                evaluation_calls.append((step, evaluation_calls[0][1]))
            return {'puzzle': {'puzzle/elo': 1500.0}, 'stockfish': {
                'stockfish/policy/accuracy': 0.3, 'stockfish/qvalue/expected_result_mae': 0.2,
            }}
        trainer._evaluate = evaluate
        np.random.seed(9876)
        clock_value = 0
        def clock():
            nonlocal clock_value
            clock_value += 1
            return clock_value
        with tempfile.TemporaryDirectory() as directory, \
                patch('src.bumblebot_trainer.ssl_experiments.build_benchmark_trainer', return_value=trainer), \
                patch('src.bumblebot_trainer.ssl_experiments.metadata', return_value={}), \
                patch('src.bumblebot_trainer.ssl_experiments._require_gpu'), \
                patch('src.bumblebot_trainer.ssl_experiments.torch.cuda.synchronize'), \
                patch('src.bumblebot_trainer.ssl_experiments.time.monotonic', side_effect=clock):
            result = quality_trial(cfg, directory, 60)
            self.assertGreater(result['completed_steps'], 0)
            self.assertLessEqual(result['total_seconds'], 60)
            self.assertEqual(len(result['evaluations']), 2)
            self.assertTrue((Path(directory) / 'student.pth').exists())
            saved = json.loads((Path(directory) / 'trial.json').read_text())
            self.assertEqual(saved['evaluation_seed'], 34657)
            self.assertEqual(evaluation_calls[0][1],
                             int(np.random.RandomState(34657).randint(1_000_000)))

    def test_screening_configs_and_quality_guardrails(self):
        cfg = small_config()
        original = copy.deepcopy(cfg)
        jobs = campaign_jobs(cfg)
        self.assertEqual(cfg, original)
        self.assertEqual(sum(job['seconds'] for job in jobs), 7200)
        def trial(elo, accuracy, error):
            return {'final_metrics': {'puzzle': {'puzzle/elo': elo}, 'stockfish': {
                'stockfish/policy/accuracy': accuracy,
                'stockfish/qvalue/expected_result_mae': error,
            }}}
        trials = {'baseline': trial(1500, 0.3, 0.2),
                  'bad_accuracy': trial(1800, 0.29, 0.2),
                  'bad_value': trial(1800, 0.3, 0.22),
                  'good': trial(1510, 0.299, 0.205)}
        self.assertEqual(choose_candidate(trials), 'good')
        del trials['good']
        self.assertIsNone(choose_candidate(trials))


class CompilerFallbackTests(unittest.TestCase):
    def test_unsupported_compile_falls_back_once(self):
        compiled = Mock(side_effect=torch._dynamo.exc.Unsupported('test unsupported operation'))
        with patch('src.bumblebot_trainer.training.ssl_performance.torch.compile', return_value=compiled):
            function = compile_callable(lambda x: x + 1)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(function(2), 3)
        self.assertEqual(function(3), 4)
        compiled.assert_called_once()

    def test_device_failure_is_never_swallowed(self):
        compiled = Mock(side_effect=torch._dynamo.exc.Unsupported('HIP error: illegal memory access'))
        with patch('src.bumblebot_trainer.training.ssl_performance.torch.compile', return_value=compiled):
            function = compile_callable(lambda x: x + 1)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            function(2)


@unittest.skipUnless(os.environ.get('SSL_TEST_DEVICE') == 'cuda', 'optional GPU validation')
class GPUChecks(unittest.TestCase):
    def test_batched_gpu_layer_indices_preserve_outputs_and_gradients(self):
        encoder = CFCEncoder(CFEncoderConfig(32, 2, 64, 4, 4, 8, 8)).cuda().train()
        x = torch.randn(4, 64, 32, device='cuda', requires_grad=True)
        torch.manual_seed(57)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            a = encoder(x, progress=0.5).squares_embeddings
        ga = torch.autograd.grad(a.float().square().mean(), [x, *encoder.parameters()])
        rng = torch.get_rng_state()
        encoder.batched_layer_indices = True
        torch.manual_seed(57)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            b = encoder(x, progress=0.5).squares_embeddings
        gb = torch.autograd.grad(b.float().square().mean(), [x, *encoder.parameters()])
        torch.testing.assert_close(rng, torch.get_rng_state(), atol=0, rtol=0)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        for first, second in zip(ga, gb):
            torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-5)

    def test_bf16_smolgen_pooling_error_envelope(self):
        torch.manual_seed(71)
        smolgen = Smolgen(384, 32, 128, 128, 16).cuda()
        shared = nn.Linear(128, 4096).cuda()
        x = torch.randn(8, 64, 384, device='cuda', requires_grad=True)
        parameters = [x, *smolgen.parameters(), *shared.parameters()]
        reference = smolgen(x, shared)
        reference_grad = torch.autograd.grad(reference.square().mean(), parameters)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            original = smolgen(x, shared)
            original_grad = torch.autograd.grad(original.float().square().mean(), parameters)
            smolgen.pooled_compression = True
            pooled = smolgen(x, shared)
            pooled_grad = torch.autograd.grad(pooled.float().square().mean(), parameters)
        def rmse(a, b):
            return float((a.detach().float() - b.detach().float()).square().mean().sqrt())
        self.assertLessEqual(rmse(pooled, reference), 3 * rmse(original, reference) + 1e-4)
        for actual, original, expected in zip(pooled_grad, original_grad, reference_grad):
            self.assertLessEqual(rmse(actual, expected), 3 * rmse(original, expected) + 1e-6)

    def test_cached_ema_preserves_gpu_counter_and_weights(self):
        model = nn.Linear(16, 8).cuda()
        average = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999),
        ).cuda()
        cached = copy.deepcopy(average)
        updater = CachedEMA(cached, model)
        for _ in range(3):
            with torch.no_grad():
                model.weight.add_(0.1)
            average.update_parameters(model)
            updater.update()
            for key, value in average.state_dict().items():
                torch.testing.assert_close(value, cached.state_dict()[key], atol=0, rtol=0)

    @unittest.skipUnless(os.environ.get('SSL_TEST_COMPILE') == '1', 'opt-in compiler validation')
    def test_compiled_heads_training_eval_and_checkpoint_keys(self):
        cfg = small_config()
        cfg['training']['performance'] = {'compile_components': ['heads'], 'pooled_value': True}
        trainer = build_benchmark_trainer(cfg, 'cuda')
        # Keep the learned temperature away from zero for the numerical test.
        with torch.no_grad():
            trainer.model.policy_head.t_proj.weight.zero_()
            trainer.model.policy_head.t_proj.bias.fill_(1)
        reference = copy.deepcopy(trainer.model).cuda()
        reference.value_head.pooled_attention = True
        keys = list(trainer.model.state_dict())
        trainer.prepare_step()
        for rows, training in ((2, True), (5, True), (3, False)):
            trainer.model.train(training)
            reference.train(training)
            for name in ('policy_head', 'value_head'):
                x = torch.randn(rows, 64, 32, device='cuda', requires_grad=True)
                with torch.set_grad_enabled(training), torch.autocast('cuda', dtype=torch.bfloat16):
                    expected = getattr(reference, name)(x).logits
                    actual = getattr(trainer.model, name)(x).logits
                torch.testing.assert_close(expected, actual, atol=0.003, rtol=0.05)
                if training:
                    ga = torch.autograd.grad(expected.float().square().mean(), x)[0]
                    gb = torch.autograd.grad(actual.float().square().mean(), x)[0]
                    torch.testing.assert_close(ga, gb, atol=0.0001, rtol=0.1)
                else:
                    self.assertFalse(actual.requires_grad)
        self.assertEqual(keys, list(trainer.model.state_dict()))
        reference.load_state_dict(trainer.model.state_dict())

    @unittest.skipUnless(os.environ.get('SSL_TEST_COMPILE') == '1', 'opt-in compiler validation')
    def test_compiled_ce_preserves_nonunit_target_mass_and_smoothing(self):
        for smoothing in (0.0, 0.2):
            loss_fn = CompiledCrossEntropy(smoothing)
            for rows in (2, 5):
                logits = (torch.randn(rows, 4288, device='cuda') * 1000).requires_grad_()
                target = torch.rand_like(logits) * (2 / 4288)
                reference = F.cross_entropy(logits, target, label_smoothing=smoothing)
                expected_grad = torch.autograd.grad(reference, logits)[0]
                actual = loss_fn(logits, target)
                actual_grad = torch.autograd.grad(actual, logits)[0]
                torch.testing.assert_close(reference, actual, atol=5e-4, rtol=1e-5)
                torch.testing.assert_close(expected_grad, actual_grad, atol=1e-6, rtol=1e-5)

    def test_bf16_pooling_output_and_gradient_errors(self):
        torch.manual_seed(17)
        head = ValueHead(384, nn.CrossEntropyLoss()).cuda()
        x = torch.randn(8, 64, 384, device='cuda', requires_grad=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            a = head(x).logits
            ga = torch.autograd.grad(a.float().square().mean(), [x, *head.parameters()])
            head.pooled_attention = True
            b = head(x).logits
            gb = torch.autograd.grad(b.float().square().mean(), [x, *head.parameters()])
        torch.testing.assert_close(a, b, atol=0.003, rtol=0.03)
        for x, y in zip(ga, gb):
            torch.testing.assert_close(x, y, atol=0.0001, rtol=0.1)


if __name__ == '__main__':
    unittest.main()
