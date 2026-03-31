#!/usr/bin/env bash
# Usage:
#   bash scripts/run_train.sh <seq_len> <p_drop> [agent_type]
# Examples:
#   bash scripts/run_train.sh 16 0.5 s4_sac
#   bash scripts/run_train.sh 32 0.8 s4_sac
# Arguments:
#   $1: observation_seq_len (e.g. 16 or 32)
#   $2: p_drop (e.g. 0.0, 0.5, 0.8)
#   $3: agent_type (e.g. s4_sac)

set -e

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
  echo "Usage: $0 <seq_len> <p_drop> [agent_type]"
  echo "Example: $0 16 0.5 34_sac"
  exit 1
fi

SEQ_LEN=$1
P_DROP=$2
AGENT_TYPE=${3:-s4_sac}

# Optional: validate AGENT_TYPE against allowed list
ALLOWED_AGENTS=("tosrl_sac" "tosrl_td3" "lstm_td3" "lstm_sac" \
                 "s4_td3" "s4_sac" "s4c_td3" "ablation" "s4c_sac")



if [[ ! " ${ALLOWED_AGENTS[@]} " =~ " ${AGENT_TYPE} " ]]; then
  echo "ERROR: Unknown agent_type '${AGENT_TYPE}'"
  echo "Allowed: ${ALLOWED_AGENTS[*]}"
  exit 1
fi

# Ensure project root on PYTHONPATH
export PYTHONPATH="$(cd "$(dirname "$0")"/.. && pwd)"

BASE_DIR="$(cd "$(dirname "$0")"/.. && pwd)"
OUTPUT_DIR="${BASE_DIR}/results/${AGENT_TYPE}_L${SEQ_LEN}_P${P_DROP}"

echo "============================================"
echo " Training ${AGENT_TYPE} with seq_len=${SEQ_LEN}, p_drop=${P_DROP}"
echo " Output dir: ${OUTPUT_DIR}"
echo "============================================"

python3 -u "${BASE_DIR}/trainers/train.py" \
  --env_config    "${BASE_DIR}/configs/env.yaml" \
  --agent_config  "${BASE_DIR}/configs/agent.yaml" \
  --train_config  "${BASE_DIR}/configs/train.yaml" \
  --output_dir    "${OUTPUT_DIR}" \
  --seq_len       "${SEQ_LEN}" \
  --p_drop        "${P_DROP}" \
  --agent_type    "${AGENT_TYPE}"