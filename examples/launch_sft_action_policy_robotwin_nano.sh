#!/usr/bin/env bash
# Structured-TOML launch for action_policy_robotwin_nano: Cosmos3-Nano RoboTwin 2.0
# (aloha_agilex) action-policy SFT (full SFT of the generation expert + action heads)
# on the GPUs of one node. Drives cosmos_framework.scripts.train against
# examples/toml/sft_config/action_policy_robotwin_nano.toml.
#
# Required env vars:
#   CUDA_VISIBLE_DEVICES  GPUs to train on (PCI bus order); one rank per GPU
#   ROBOTWIN_ROOT         RoboTwin LeRobot v2.1 dir, e.g. .../RoboTwin-mix200-aloha_agilex-joint
#   ROBOTWIN_INDEX_CACHE  index .npz written by tools/compute_robotwin_action_stats.py
# Optional env vars:
#   NPROC_PER_NODE        ranks; default = number of ids in CUDA_VISIBLE_DEVICES (must match it)
#   BASE_CHECKPOINT_PATH  default: examples/checkpoints/Cosmos3-Nano (convert_model_to_dcp output)
#   WAN_VAE_PATH          default: examples/checkpoints/wan22_vae/Wan2.2_VAE.pth
#   OUTPUT_ROOT           default: outputs/train (checkpoints under $OUTPUT_ROOT/<project>/<group>/<name>)
#   MAX_SAMPLES_PER_RANK  samples per rank per micro-batch (default 32)
#   GLOBAL_BATCH          target samples per optimizer step (default 2048, the LIBERO recipe).
#                         grad_accum_iter = round(GLOBAL_BATCH / (MAX_SAMPLES_PER_RANK x ranks)), so
#                         the real global batch is MAX_SAMPLES_PER_RANK x ranks x grad_accum_iter:
#                         4 GPUs 32x4x16=2048, 5 GPUs 32x5x13=2080, 6 GPUs 32x6x11=2112, 8 GPUs 32x8x8=2048
#   EXTRA_TAIL_OVERRIDES  extra Hydra overrides, e.g. "trainer.max_iter=20 checkpoint.save_iter=10"
#   MASTER_PORT           torchrun port (default 50012); change it to run two jobs on one node
#
# FSDP shards over every rank (TOML data_parallel_shard_degree = -1 = WORLD_SIZE).
#
# Usage (5 GPUs):
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
#   ROBOTWIN_ROOT=<...>/RoboTwin-mix200-aloha_agilex-joint \
#   ROBOTWIN_INDEX_CACHE=<...>/RoboTwin-mix200-aloha_agilex-joint.index.npz \
#     bash examples/launch_sft_action_policy_robotwin_nano.sh

TOML_FILE="${TOML_FILE:-examples/toml/sft_config/action_policy_robotwin_nano.toml}"   # awr: overridable
: "${BASE_CHECKPOINT_PATH:=examples/checkpoints/Cosmos3-Nano}"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the GPUs to train on}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# RoboTwinLeRobotDataset reads ${oc.env:ROBOTWIN_ROOT} / ${oc.env:ROBOTWIN_INDEX_CACHE};
# export them so torchrun (launched in this shell) inherits them.
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-}"
export ROBOTWIN_INDEX_CACHE="${ROBOTWIN_INDEX_CACHE:-}"

IFS=, read -ra _GPUS <<< "$CUDA_VISIBLE_DEVICES"
NPROC_PER_NODE="${NPROC_PER_NODE:-${#_GPUS[@]}}"
if (( NPROC_PER_NODE != ${#_GPUS[@]} )); then
    echo "ERROR: NPROC_PER_NODE=$NPROC_PER_NODE but CUDA_VISIBLE_DEVICES lists ${#_GPUS[@]} GPUs" >&2
    exit 1
fi
MAX_SAMPLES_PER_RANK="${MAX_SAMPLES_PER_RANK:-32}"
GLOBAL_BATCH="${GLOBAL_BATCH:-2048}"
_PER_MICRO_STEP=$(( MAX_SAMPLES_PER_RANK * NPROC_PER_NODE ))
# Nearest integer to GLOBAL_BATCH / _PER_MICRO_STEP, at least 1.
GRAD_ACCUM=$(( (2 * GLOBAL_BATCH + _PER_MICRO_STEP) / (2 * _PER_MICRO_STEP) ))
(( GRAD_ACCUM >= 1 )) || GRAD_ACCUM=1
echo ">>> GPUs=$CUDA_VISIBLE_DEVICES ranks=$NPROC_PER_NODE: global batch = $MAX_SAMPLES_PER_RANK samples/rank x $NPROC_PER_NODE ranks x grad_accum $GRAD_ACCUM = $(( _PER_MICRO_STEP * GRAD_ACCUM )) (target $GLOBAL_BATCH)"

EXTRA_DATASET_CHECK='[[ -f "$ROBOTWIN_ROOT/meta/info.json" ]] || { echo "ERROR: ROBOTWIN_ROOT must be a LeRobot v2.1 dir containing meta/info.json (got: '\''$ROBOTWIN_ROOT'\'')" >&2; exit 1; }
[[ -f "$ROBOTWIN_INDEX_CACHE" ]] || { echo "ERROR: ROBOTWIN_INDEX_CACHE not found (got: '\''$ROBOTWIN_INDEX_CACHE'\''); run tools/compute_robotwin_action_stats.py first" >&2; exit 1; }'

TAIL_OVERRIDES=(
    "dataloader_train.max_samples_per_batch=$MAX_SAMPLES_PER_RANK"
    "trainer.grad_accum_iter=$GRAD_ACCUM"
    ${EXTRA_TAIL_OVERRIDES:-}
)

source "$(dirname "${BASH_SOURCE[0]}")/_sft_launcher_common.sh"
