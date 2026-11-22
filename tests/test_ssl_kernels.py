"""Run CPU dispatch tests normally; SSL_TEST_DEVICE=cuda enables actual GPU kernels."""
import copy
import os
import tempfile
from pathlib import Path
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from src.bumblebot_trainer.config.training_config import KernelConfig, SSLPerformanceConfig
from src.bumblebot_trainer.kernels.runtime import KernelRuntime


GPU = os.environ.get('SSL_TEST_DEVICE') == 'cuda' and torch.cuda.is_available()


class DispatchTests(unittest.TestCase):
    def test_config_and_reference(self):
        cfg = SSLPerformanceConfig(kernels={'backend': 'auto'})
        runtime = KernelRuntime(cfg.kernels)
        mod = nn.LayerNorm(12)
        x = torch.randn(2, 3, 12)
        torch.testing.assert_close(runtime.norm(x, mod), mod(x), atol=0, rtol=0)
        for kwargs in ({'backend': 'invalid'}, {'regions': ['invalid']}):
            with self.assertRaises(ValueError):
                KernelConfig(**kwargs)
        with self.assertRaises(ValueError):
            KernelRuntime(KernelConfig(backend='triton', strict=True)).norm(x, mod)


@unittest.skipUnless(GPU, 'set SSL_TEST_DEVICE=cuda to test actual kernels')
class GPUKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(7)

    def compare(self, actual, expected, inputs, *, atol=1e-5, rtol=1e-4):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        # A transposed tensor exercises noncontiguous upstream gradients.
        grad = torch.randn(tuple(reversed(actual.shape)), device='cuda', dtype=actual.dtype)
        grad = grad.permute(*reversed(range(actual.ndim)))
        a = torch.autograd.grad(actual, inputs, grad)
        b = torch.autograd.grad(expected, inputs, grad)
        for aa, bb in zip(a, b):
            torch.testing.assert_close(aa, bb, atol=atol, rtol=rtol)

    def test_norm_residual_activation_and_broadcast_gradients(self):
        from src.bumblebot_trainer.kernels.normalization import fused_norm
        for h in (32, 384, 2048):
            for dtype in (torch.float32, torch.bfloat16):
                for act in ('none', 'silu'):
                    x = torch.randn(2, 3, h, device='cuda', dtype=dtype, requires_grad=True)
                    add = torch.randn(3, h, device='cuda', requires_grad=True)
                    w = torch.randn(h, device='cuda', requires_grad=True)
                    b = torch.randn_like(w, requires_grad=True)
                    y, z, _, _ = fused_norm(x, w, b, 1e-5, add, act)
                    summed = x + add
                    value = summed if act == 'none' else F.silu(summed)
                    expected = F.layer_norm(value, (h,), w, b)
                    self.compare(y + z, expected + summed, (x, add, w, b),
                                 atol=0.04 if dtype == torch.bfloat16 else 3e-5,
                                 rtol=0.01 if dtype == torch.bfloat16 else 3e-4)
        # The low-precision Smolgen activation -> LayerNorm boundary.
        x = torch.randn(5, 2048, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones(2048, device='cuda', requires_grad=True)
        b = torch.zeros_like(w, requires_grad=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            self.compare(fused_norm(x, w, b, 1e-5, None, 'silu', True)[0],
                         F.layer_norm(F.silu(x), (2048,), w, b), (x, w, b), atol=.04, rtol=.02)

    def test_norm_survivor_batch_does_not_specialize_kernels(self):
        from src.bumblebot_trainer.kernels.normalization import fused_norm, _norm_fwd, _norm_dx, _norm_affine
        kernels = (_norm_fwd, _norm_dx, _norm_affine)
        w = torch.ones(32, device='cuda', requires_grad=True)
        b = torch.zeros_like(w, requires_grad=True)
        for ndim in (2, 3):
            sizes = None
            for batch in (4, 3, 5, 6, 7, 1, 16, 17):
                shape = (batch, 32) if ndim == 2 else (batch, 7, 32)
                x = torch.randn(shape, device='cuda', requires_grad=True)
                residual = None if ndim == 2 else torch.randn_like(x)
                activation = 'silu' if ndim == 2 else 'none'
                y = fused_norm(x, w, b, 1e-5, residual, activation)[0]
                torch.autograd.grad(y.sum(), (x, w, b))
                current = [len(k.device_caches[torch.cuda.current_device()][0]) for k in kernels]
                if sizes is None:
                    sizes = current
                else:
                    self.assertEqual(current, sizes, 'surviving batch size created a new Triton specialization')

    def test_activations(self):
        from src.bumblebot_trainer.kernels.pointwise import activate
        for kind, function in (('silu', F.silu), ('gelu', F.gelu)):
            x = torch.randn(3, 7, 384, device='cuda', requires_grad=True)
            self.compare(activate(x, kind), function(x), (x,))

    def test_linear_activation_rounding_and_gradients(self):
        from src.bumblebot_trainer.kernels.linear import linear_activation
        for m, k, n in ((7, 32, 64), (65, 384, 768)):
            for kind, function in (('silu', F.silu), ('gelu', F.gelu)):
                x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16, requires_grad=True)
                w = (torch.randn(n, k, device='cuda', dtype=torch.bfloat16) / k ** .5).requires_grad_()
                b = torch.randn(n, device='cuda', dtype=torch.bfloat16, requires_grad=True)
                self.compare(linear_activation(x, w, b, kind)[0], function(F.linear(x, w, b)),
                             (x, w, b), atol=.15, rtol=.025)

    def test_policy_promotions_and_temperature(self):
        from src.bumblebot_trainer.kernels.policy import policy_logits
        runtime = KernelRuntime(KernelConfig(backend='torch'))
        for dtype in (torch.float32, torch.bfloat16):
            a = torch.randn(3, 64, 64, device='cuda', dtype=dtype, requires_grad=True)
            p = torch.randn(3, 8, 4, device='cuda', dtype=dtype, requires_grad=True)
            t = torch.tensor([[.7], [-.4], [1.3]], device='cuda', dtype=dtype, requires_grad=True)
            self.compare(policy_logits(a, p, t), runtime.policy_logits(a, p, t), (a, p, t),
                         atol=.5 if dtype == torch.bfloat16 else 3e-4,
                         rtol=.025 if dtype == torch.bfloat16 else 1e-4)

    def test_predictor_move_embeddings_repeated_indices_and_masks(self):
        from src.bumblebot_trainer.config import PredictorConfig
        from src.bumblebot_trainer.modeling.ssl import PredictorEmbedding
        module = PredictorEmbedding(PredictorConfig(hidden_size=32, num_layers=1,
                                    intermediate_size=64, num_heads=4)).cuda().train()
        moves = torch.zeros(4, 2, 6, device='cuda', dtype=torch.long)
        for dropout in (0., .4, 1.):
            torch.manual_seed(12)
            expected = module(moves, dropout)
            rng = torch.cuda.get_rng_state()
            module.kernel_runtime = KernelRuntime(KernelConfig(backend='triton'))
            torch.manual_seed(12)
            actual = module(moves, dropout)
            torch.testing.assert_close(torch.cuda.get_rng_state(), rng)
            params = [p for p in module.parameters() if dropout > 0 or p is not module.mask_token_embed]
            self.compare(actual, expected, params, atol=3e-5, rtol=1e-4)
            del module.kernel_runtime

    def test_packed_projection_preserves_independent_dx_rounding(self):
        from src.bumblebot_trainer.kernels.projection import bert_projection
        leaf = torch.randn(2, 7, 32, device='cuda', requires_grad=True)
        x = leaf * 1.  # BERT input is not a leaf eligible for AMP's parameter cache.
        projections = [nn.Linear(32, 32).cuda() for _ in range(3)]
        weights = [m.weight.bfloat16() for m in projections]
        biases = [m.bias.bfloat16() for m in projections]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            actual = bert_projection(x, *weights, *biases)[0]
            expected_input = leaf * 1.
            expected = torch.cat([m(expected_input) for m in projections], -1)
        self.compare(actual, expected, [leaf, *[p for m in projections for p in m.parameters()]],
                     atol=1e-5, rtol=1e-4)

    def test_routing(self):
        from src.bumblebot_trainer.kernels.routing import scatter, gather_norm
        x = torch.randn(5, 64, 32, device='cuda', requires_grad=True)
        indices = torch.tensor([0, 2, 4], device='cuda')
        u = torch.randn(3, 64, 32, device='cuda', requires_grad=True)
        self.compare(scatter(x, indices, u), x.index_copy(0, indices, u), (x, u), atol=0, rtol=0)
        w = torch.randn(32, device='cuda', requires_grad=True)
        b = torch.randn(32, device='cuda', requires_grad=True)
        selected, normed, _, _ = gather_norm(x, indices, w, b, 1e-5)
        expected = x.index_select(0, indices)
        self.compare(selected + normed, expected + F.layer_norm(expected, (32,), w, b),
                     (x, w, b), atol=2e-5, rtol=1e-4)

    def test_full_ssl_loss_gradients_and_checkpoints(self):
        from test_ssl_performance import small_config
        from src.bumblebot_trainer.benchmark_ssl import build_benchmark_trainer, synthetic_batch
        cfg = small_config()
        cfg['training']['performance'].update(pooled_value=True, pooled_smolgen=True)
        reference = build_benchmark_trainer(cfg, 'cuda')
        reference.prepare_step()
        cfg['training']['performance']['kernels'] = {'backend': 'triton'}
        candidate = build_benchmark_trainer(cfg, 'cuda')
        candidate.prepare_step()
        # Fused BERT dropout intentionally has a different reproducible RNG stream.
        # Compare deterministic algebra here; test its masks/gradients separately.
        for trainer in (reference, candidate):
            for module in trainer.predictor.modules():
                if isinstance(module, nn.Dropout):
                    module.p = 0.
        self.assertEqual(list(reference.model.state_dict()), list(candidate.model.state_dict()))
        batch = synthetic_batch(reference, 'cuda')
        results = []
        for trainer in (reference, candidate):
            torch.manual_seed(93)
            loss = trainer.step_computation(batch, .5, .4).loss
            grads = torch.autograd.grad(loss, trainer._trainable_parameters, allow_unused=True)
            results.append((loss, grads))
        torch.testing.assert_close(results[0][0], results[1][0], atol=.02, rtol=.01)
        names = [name for module in (reference.model, reference.predictor)
                 for name, p in module.named_parameters() if p.requires_grad]
        for name, a, b in zip(names, results[0][1], results[1][1]):
            if a is None or b is None:
                self.assertIs(a, b)
            else:
                error = (a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-6)
                if name.endswith(('knorm.bias', 'attention.self.key.bias')):
                    # A shared key shift cancels in softmax. BF16 kernels have different
                    # cancellation residuals; relative error against zero is undefined.
                    self.assertLess(a.abs().max().item(), .005)
                    self.assertLess(b.abs().max().item(), .005)
                else:
                    self.assertLess(error.item(), .05, f'{name}: relative gradient error {error.item()}')
        self.assertGreater(candidate.model.kernel_runtime.calls['attention'], 0)
        self.assertGreater(candidate.model.kernel_runtime.calls['loss'], 0)
        # Teacher remains frozen while perceptive heads propagate predictor gradients.
        self.assertTrue(all(p.grad is None for p in candidate.teacher.parameters()))

    def test_cross_entropy_soft_targets_and_target_gradients(self):
        from src.bumblebot_trainer.kernels.loss import cross_entropy_rows
        for h in (3, 4288):
            for smooth in (0., .2):
                x = (torch.randn(5, h, device='cuda') * 12).requires_grad_()
                t = torch.rand_like(x).requires_grad_()  # deliberately non-unit target mass
                self.compare(cross_entropy_rows(x, t, smooth),
                             F.cross_entropy(x, t, reduction='none', label_smoothing=smooth),
                             (x, t), atol=.04, rtol=2e-5)

    def test_vector_normalization_and_cosine_epsilon_gradients(self):
        from src.bumblebot_trainer.kernels.vector import normalize, cosine_loss_rows
        for scale in (0., 1e-13, 1e-9, 1., 100.):
            x = (torch.randn(3, 7, 32, device='cuda') * scale).requires_grad_()
            t = torch.randn_like(x, requires_grad=True)
            self.compare(normalize(x, 1e-12), F.normalize(x, dim=-1), (x,), atol=.01, rtol=1e-4)
            self.compare(cosine_loss_rows(x, t, 1e-8),
                         1 - F.cosine_similarity(x, t, dim=-1, eps=1e-8),
                         (x, t), atol=.01, rtol=1e-4)

    def test_value_pool_softmax_rounding_and_all_gradients(self):
        from src.bumblebot_trainer.kernels.pooling import value_pool
        for h in (32, 384):
            x = torch.randn(3, 64, h, device='cuda', dtype=torch.bfloat16, requires_grad=True)
            s = torch.randn(3, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
            expected = (s.float().softmax(-1).bfloat16().unsqueeze(1) @ x).squeeze(1)
            self.compare(value_pool(x, s), expected, (x, s), atol=.04, rtol=.02)

    def test_dropout_residual_norm_regeneration_and_statistics(self):
        from src.bumblebot_trainer.kernels.normalization import fused_norm, dropout_backward
        x = torch.randn(4, 64, 384, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        residual = torch.randn(4, 64, 384, device='cuda', requires_grad=True)
        w = torch.randn(384, device='cuda', requires_grad=True)
        b = torch.randn_like(w, requires_grad=True)
        seed = torch.tensor(1234, device='cuda', dtype=torch.int64)
        mask = dropout_backward(torch.ones_like(x, dtype=torch.float32), seed, .1) != 0
        self.assertLess(abs(mask.float().mean().item() - .9), .01)
        dropped = torch.where(mask, x.float() / .9, 0.).bfloat16()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y, z, _, _ = fused_norm(x, w, b, 1e-5, residual, 'none', True, .1, seed)
            expected_residual = dropped + residual
            self.compare(y + z, F.layer_norm(expected_residual, (384,), w, b) + expected_residual,
                         (x, residual, w, b), atol=.1, rtol=.01)
        torch.testing.assert_close(z, expected_residual, atol=0, rtol=0)

    def test_attention_all_gradients(self):
        from src.bumblebot_trainer.kernels.attention import attention
        for d in (8, 24, 32, 48):
            q, k, v = (torch.randn(2, 3, 64, d, device='cuda', dtype=torch.bfloat16,
                                  requires_grad=True) for _ in range(3))
            g = torch.randn(2, 3, 64, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
            actual = attention(q, k, v, g, d ** -.5)[0]
            expected = F.scaled_dot_product_attention(q, k, v, attn_mask=g, scale=d ** -.5)
            self.compare(actual, expected, (q, k, v, g), atol=.04, rtol=.025)

    def test_attention_vjp_against_fp64_oracle(self):
        from src.bumblebot_trainer.kernels.attention import attention
        inputs = [torch.randn(1, 2, 64, n, device='cuda', dtype=torch.bfloat16, requires_grad=True)
                  for n in (24, 24, 24, 64)]
        q, k, v, g = inputs
        grad = torch.randn_like(q)
        actual = attention(*inputs, 24 ** -.5)[0]
        eager = F.scaled_dot_product_attention(q, k, v, attn_mask=g, scale=24 ** -.5)
        oracle_inputs = [x.detach().cpu().double().requires_grad_() for x in inputs]
        oq, ok, ov, og = oracle_inputs
        oracle = ((oq @ ok.transpose(-2, -1)) * 24 ** -.5 + og).softmax(-1) @ ov
        ga = torch.autograd.grad(actual, inputs, grad)
        ge = torch.autograd.grad(eager, inputs, grad)
        go = torch.autograd.grad(oracle, oracle_inputs, grad.cpu().double())
        for candidate, native, truth in zip(ga, ge, go):
            candidate, native = candidate.cpu().double(), native.cpu().double()
            error = (candidate - truth).norm()
            native_error = (native - truth).norm()
            ulp = truth.norm() * torch.finfo(torch.bfloat16).eps
            self.assertLess((error / truth.norm()).item(), .01)
            self.assertLessEqual(error.item(), (2 * native_error + ulp).item())

    def test_rng_checkpoint_resume_and_empty_objectives(self):
        from test_ssl_performance import small_config
        from src.bumblebot_trainer.benchmark_ssl import build_benchmark_trainer, synthetic_batch
        cfg = small_config()
        cfg['training']['performance']['kernels'] = {'backend': 'triton', 'regions': ['norm', 'predictor']}
        trainer = build_benchmark_trainer(cfg, 'cuda')
        trainer.prepare_step()
        batch = synthetic_batch(trainer, 'cuda')
        with tempfile.TemporaryDirectory() as directory:
            trainer.logdir = directory
            trainer.ckpt(step=1, additional_modules={'predictor': trainer.predictor, 'teacher': trainer.teacher})
            expected = trainer.step_computation(batch, .5, .4).loss.detach()
            cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            cfg['training']['checkpoint'] = str(Path(directory) / f'{trainer.training_config.name}_step1.pth')
            resumed = build_benchmark_trainer(cfg, 'cuda')
            resumed.prepare_step()
            actual = resumed.step_computation(batch, .5, .4).loss.detach()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(torch.get_rng_state(), cpu_rng, atol=0, rtol=0)
            torch.testing.assert_close(torch.cuda.get_rng_state(), gpu_rng, atol=0, rtol=0)
        tokens, future, targets, moves, mask, extra, future_extra = batch
        targets = dict(targets)
        for name in ('policy', 'value'):
            targets[name] = targets[name][:0]
            targets[f'valid_{name}_indices'] = targets[f'valid_{name}_indices'][:0]
        targets['valid_ssl_indices'] = targets['valid_ssl_indices'][:0]
        empty = (tokens, future[:0], targets, moves[:0], mask[:0], extra, future_extra)
        result = trainer.step_computation(empty, .5, .4, metrics=False)
        self.assertIsNone(result.loss)
        count = trainer.teacher.n_averaged.clone()
        trainer.finish_step(active=False)
        torch.testing.assert_close(trainer.teacher.n_averaged, count, atol=0, rtol=0)

    def test_opcheck_and_compile(self):
        from src.bumblebot_trainer.kernels.projection import bert_projection
        from src.bumblebot_trainer.kernels.pooling import value_pool
        from src.bumblebot_trainer.kernels.linear import linear_activation
        from src.bumblebot_trainer.kernels.policy import policy_logits
        from src.bumblebot_trainer.kernels.predictor import move_embedding
        from src.bumblebot_trainer.kernels.normalization import fused_norm
        from src.bumblebot_trainer.kernels.attention import attention
        from src.bumblebot_trainer.kernels.loss import cross_entropy_rows
        from src.bumblebot_trainer.kernels.routing import scatter, gather_norm
        from src.bumblebot_trainer.kernels.pointwise import activate
        from src.bumblebot_trainer.kernels.vector import normalize, cosine_loss_rows
        x = torch.randn(4, 64, 32, device='cuda', requires_grad=True)
        w = torch.ones(32, device='cuda', requires_grad=True)
        b = torch.zeros_like(w, requires_grad=True)
        q = torch.randn(1, 2, 64, 24, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(1, 2, 64, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        cases = [
            (bert_projection, (x,
                *[torch.randn(32, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True) for _ in range(3)],
                *[torch.randn(32, device='cuda', dtype=torch.bfloat16, requires_grad=True) for _ in range(3)])),
            (value_pool, (torch.randn(2, 64, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True),
                          torch.randn(2, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True))),
            (fused_norm, (x, w, b, 1e-5, x.detach().clone(), 'none', True, .1,
                          torch.tensor(42, device='cuda', dtype=torch.int64))),
            (policy_logits, (torch.randn(2, 64, 64, device='cuda', requires_grad=True),
                torch.randn(2, 8, 4, device='cuda', requires_grad=True),
                torch.ones(2, 1, device='cuda', requires_grad=True))),
            (fused_norm, (x, w, b, 1e-5, None, 'none', False)),
            (attention, (q, q.clone(), q.clone(), g, 24 ** -.5)),
            (cross_entropy_rows, (x.view(-1, 32), torch.rand_like(x).view(-1, 32), .2)),
            (activate, (x, 'silu')),
            (scatter, (x, torch.tensor([0, 3], device='cuda'), x[:2].clone())),
            (gather_norm, (x, torch.tensor([0, 3], device='cuda'), w, b, 1e-5)),
            (normalize, (x, 1e-12)),
            (cosine_loss_rows, (x, torch.rand_like(x), 1e-8)),
            (linear_activation, (x.view(-1, 32).bfloat16(), torch.randn(64, 32, device='cuda',
                dtype=torch.bfloat16, requires_grad=True), torch.randn(64, device='cuda',
                dtype=torch.bfloat16, requires_grad=True), 'silu')),
            (move_embedding, (torch.zeros(2, 2, 6, device='cuda', dtype=torch.long),
                *[torch.randn(n, 32, device='cuda', requires_grad=True) for n in (64, 7, 2, 64, 6)],
                torch.randn(32, device='cuda', requires_grad=True),
                torch.zeros(2, 2, 6, device='cuda', dtype=torch.bool))),
        ]
        for op, args in cases:
            with self.subTest(op=str(op)):
                # Schema, fake tensors and dynamic AOT autograd all run on real kernels.
                torch.library.opcheck(op, args)
        if os.environ.get('SSL_TEST_COMPILE') == '1':
            fn = torch.compile(lambda a: fused_norm(a, w, b, 1e-5, None, 'none')[0],
                               dynamic=True, mode='default')
            for batch in (2, 4, 3):
                value = x[:batch].detach().requires_grad_()
                self.compare(fn(value), F.layer_norm(value, (32,), w, b), (value, w, b))


if __name__ == '__main__':
    unittest.main()
