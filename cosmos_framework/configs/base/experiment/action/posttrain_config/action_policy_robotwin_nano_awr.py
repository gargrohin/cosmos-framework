# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``action_policy_robotwin_nano_awr`` — ``action_policy_robotwin_nano`` plus a second training stream of the
policy's own rollouts (advantage-weighted fine-tuning, one round).

Everything is the base recipe except ``dataloader_train.dataloader.datasets``, which gets a second entry
``rollouts`` next to ``robotwin``. ``RankPartitionedDataLoader`` gives each dataset ranks in proportion to its
``ratio`` (1:1 -> half the ranks stream demos, half stream rollouts), so every packed batch is half demo windows
and half rollout windows. The rollout stream reads a LeRobot v2.1 dir (``ROLLOUT_ROOT``, index
``ROLLOUT_INDEX_CACHE``) with per-episode repeat counts (``ROLLOUT_REPEATS``: the advantage weights; 0 drops the
failed episodes) and the same normalizer stats as the demo stream (set both ``action_stats_path`` overrides).
"""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_policy_robotwin_nano import (
    action_policy_robotwin_nano,
)
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import get_action_robotwin_sft_dataset
from cosmos_framework.data.generator.action.datasets.robotwin_lerobot_dataset import ROBOTWIN_DEFAULT_STATS_PATH
from cosmos_framework.utils.lazy_config import LazyCall as L

cs = ConfigStore.instance()

action_policy_robotwin_nano_awr = copy.deepcopy(action_policy_robotwin_nano)
action_policy_robotwin_nano_awr.dataloader_train.dataloader.datasets.rollouts = dict(
    ratio=1,
    dataset=L(get_action_robotwin_sft_dataset)(
        root="${oc.env:ROLLOUT_ROOT}",
        index_cache_path="${oc.env:ROLLOUT_INDEX_CACHE}",
        episode_repeats_path="${oc.env:ROLLOUT_REPEATS}",
        action_stats_path=str(ROBOTWIN_DEFAULT_STATS_PATH),
        fps=15,
        chunk_length=16,
        mode="wam",
        use_state=True,
        action_normalization="quantile",
        iterable_shuffle=True,
        episode_shuffle_seed=42,
        resolution="256",
        max_action_dim="${model.config.max_action_dim}",
        cfg_dropout_rate=0.1,
        format_prompt_as_json=True,
        tokenizer_config="${model.config.vlm_config.tokenizer}",
    ),
)

cs.store(group="experiment", package="_global_", name="action_policy_robotwin_nano_awr", node=action_policy_robotwin_nano_awr)
