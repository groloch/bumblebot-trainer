import torch
from tqdm import tqdm

from ..eval.utils import autocast
from ..modeling import LoopedChessModel
from ..tracking import AccumulationBuffer
from ..tracking.metric_logger import accumulate_loop_metrics, log_loop_metrics
from .pv import PVTrainer
from .utils import build_model_config


class LoopedPVTrainer(PVTrainer):
    """Train shared policy/value heads on the final passes of a looped encoder."""
    def _make_model(self):
        self.model_config = build_model_config(self.model_config_dict)
        return LoopedChessModel(
            self.model_config,
            loops=self.training_config['loops'],
            loops_losses=self.training_config['loops_losses'],
        )

    def run(self):
        self.model.train()
        self._build_evaluators()
        self._optimizer_zero_grad(set_to_none=True)

        gradient_accumulation_steps = self.training_config['gradient_accumulation_steps']
        max_steps = self.training_config['max_steps']
        loss_weights = {
            name: self.training_config[f'{name}_loss_weight']
            for name in ('policy', 'value', 'qvalue')
        }
        acc_buffer = AccumulationBuffer(
            gradient_accumulation_steps, self.device, dtype=torch.float32,
        )
        policy_stats = torch.zeros(
            (self.model.loops_losses, 2, 2), dtype=torch.long, device=self.device,
        )

        step = self.start_step
        with tqdm(total=max_steps, initial=step, desc='Looped PV Training') as pbar:
            for partial_step, (tokens, targets, extra) in enumerate(self.train_dataloader):
                tokens = tokens.to(self.device, non_blocking=True)
                targets = {key: value.to(self.device, non_blocking=True) for key, value in targets.items()}
                extra = {key: value.to(self.device, non_blocking=True) for key, value in extra.items()}
                extra['progress'] = step / max_steps

                with autocast(self.device):
                    outputs = self.model(tokens, target=targets, **extra)
                    pass_losses = [
                        sum(losses[name] * weight for name, weight in loss_weights.items())
                        for _, losses in outputs
                    ]
                    total_loss = torch.stack(pass_losses).mean() / gradient_accumulation_steps

                total_loss.backward()
                accumulate_loop_metrics(
                    acc_buffer, policy_stats, outputs, targets['policy'], loss_weights, partial_step,
                    legal_move_mask=targets.get('legal_move_mask'),
                )

                if (partial_step + 1) % gradient_accumulation_steps != 0:
                    continue

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.training_config['max_grad_norm'],
                )
                self._optimizer_step()
                self.logger.update('lr', self.adamw_scheduler.get_last_lr()[0])
                log_loop_metrics(self.logger, acc_buffer, policy_stats)
                self._optimizer_zero_grad(set_to_none=True)
                step += 1
                pbar.update(1)

                if step % self.eval_config.every == 0:
                    self._run_evaluation(step, pbar)

                if step == self.start_step + 1 or step % 10 == 0 or step == max_steps:
                    metrics = self.logger.log(step, exclude_if_contains=['unscaled', 'back'])
                    pbar.set_description(f'Looped PV Training | {metrics}')

                if step % self.training_config['save_every'] == 0 or step == max_steps:
                    self.ckpt(step=step, training_state=True)

                if step >= max_steps:
                    break
