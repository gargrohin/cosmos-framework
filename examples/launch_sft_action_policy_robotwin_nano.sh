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
#   BASE_CHECKPOINT_PATH  default: examples/checkpoints/Cosmos3-Nano (convert_model_to_dcp output)
#   WAN_VAE_PATH          default: examples/checkpoints/wan22_vae/Wan2.2_VAE.pth
#   OUTPUT_ROOT           default: outputs/train (checkpoints under $OUTPUT_ROOT/<project>/<group>/<name>)
#   MAX_SAMPLES_PER_RANK  samples per rank per micro-batch (default 32)
#   GLOBAL_BATCH          samples per optimizer step (default 2048, the LIBERO recipe); the
#                         launcher sets grad_accum_iter = GLOBAL_BATCH / (MAX_SAMPLES_PER_RANK x GPUs)
#   EXTRA_TAIL_OVERRIDES  extra Hydra overrides, e.g. "trainer.max_iter=20 checkpoint.save_iter=10"
#   MASTER_PORT           torchrun port (default 50012); change it to run two jobs on one node
#
# Usage (4 GPUs):
#   CUDA_VISIBLE_DEVICES=0,1,2,3 \
#   ROBOTWIN_ROOT=<...>/RoboTwin-mix200-aloha_agilex-joint \
#   ROBOTWIN_INDEX_CACHE=<...>/RoboTwin-mix200-aloha_agilex-joint.index.npz \
#     bash examples/launch_sft_action_policy_robotwin_nano.sh

TOML_FILE="examples/toml/sft_config/action_policy_robotwin_nano.toml"
: "${BASE_CHECKPOINT_PATH:=examples/checkpoints/Cosmos3-Nano}"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the GPUs to train on}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# RoboTwinLeRobotDataset reads ${oc.env:ROBOTWIN_ROOT} / ${oc.env:ROBOTWIN_INDEX_CACHE};
# export them so torchrun (launched in this shell) inherits them.
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-}"
export ROBOTWIN_INDEX_CACHE="${ROBOTWIN_INDEX_CACHE:-}"

IFS=, read -ra _GPUS <<< "$CUDA_VISIBLE_DEVICES"
NPROC_PER_NODE="${#_GPUS[@]}"
MAX_SAMPLES_PER_RANK="${MAX_SAMPLES_PER_RANK:-32}"
GLOBAL_BATCH="${GLOBAL_BATCH:-2048}"
_PER_MICRO_STEP=$(( MAX_SAMPLES_PER_RANK * NPROC_PER_NODE ))
if (( GLOBAL_BATCH % _PER_MICRO_STEP != 0 )); then
    echo "ERROR: GLOBAL_BATCH=$GLOBAL_BATCH is not a multiple of MAX_SAMPLES_PER_RANK x GPUs = $_PER_MICRO_STEP" >&2
    exit 1
fi
GRAD_ACCUM=$(( GLOBAL_BATCH / _PER_MICRO_STEP ))
echo ">>> GPUs=$CUDA_VISIBLE_DEVICES ranks=$NPROC_PER_NODE samples/rank=$MAX_SAMPLES_PER_RANK grad_accum=$GRAD_ACCUM global_batch=$GLOBAL_BATCH"

EXTRA_DATASET_CHECK='[[ -f "$ROBOTWIN_ROOT/meta/info.json" ]] || { echo "ERROR: ROBOTWIN_ROOT must be a LeRobot v2.1 dir containing meta/info.json (got: '\''$ROBOTWIN_ROOT'\'')" >&2; exit 1; }
[[ -f "$ROBOTWIN_INDEX_CACHE" ]] || { echo "ERROR: ROBOTWIN_INDEX_CACHE not found (got: '\''$ROBOTWIN_INDEX_CACHE'\''); run tools/compute_robotwin_action_stats.py first" >&2; exit 1; }'

TAIL_OVERRIDES=(
    "dataloader_train.max_samples_per_batch=$MAX_SAMPLES_PER_RANK"
    "trainer.grad_accum_iter=$GRAD_ACCUM"
    ${EXTRA_TAIL_OVERRIDES:-}
)

source "$(dirname "${BASH_SOURCE[0]}")/_sft_launcher_common.sh"
