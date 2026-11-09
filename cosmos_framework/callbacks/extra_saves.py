# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Save a full checkpoint at a few extra iterations, on top of ``checkpoint.save_iter``.

Used for an early save (e.g. iteration 100) that a resume test can start from, without changing the run's
regular save interval or anything the training computes: it calls the trainer's own checkpointer exactly as the
trainer does at a regular save, after the iteration's optimizer step.
"""

from __future__ import annotations

from cosmos_framework.utils import log
from cosmos_framework.utils.callback import Callback


class ExtraSaves(Callback):
    def __init__(self, iterations: list[int] | None = None) -> None:
        super().__init__()
        self.iterations = sorted({int(i) for i in (iterations or [])})

    def on_training_step_end(self, model, data_batch, output_batch, loss, iteration: int = 0) -> None:
        if iteration not in self.iterations:
            return
        trainer = self.trainer
        save_iter = int(self.config.checkpoint.save_iter)
        if save_iter > 0 and iteration % save_iter == 0:
            return  # the trainer saves this one itself
        log.critical(f"ExtraSaves: saving a full checkpoint at iteration {iteration}")
        trainer.checkpointer.save(model, trainer.optimizer, trainer.scheduler, trainer.grad_scaler, iteration=iteration)
