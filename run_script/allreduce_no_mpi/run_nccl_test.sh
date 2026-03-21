#!/bin/bash
set -euo pipefail

# Usage: ./run_nccl_test.sh <rank:0|1> [uccl|nccl]

if [[ -z "${UCCL_HOME:-}" ]]; then
  echo "UCCL_HOME env var is not set"
  exit 1
fi

ulimit -l unlimited
ulimit -s unlimited

source "$UCCL_HOME/scripts/shared.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <rank:0|1> [uccl|nccl]"
  exit 1
fi

RANK="$1"
TEST="${2:-uccl}"

if [[ "$RANK" != "0" && "$RANK" != "1" ]]; then
  echo "Rank must be 0 or 1"
  exit 1
fi

NUM_PROCS=2
NUM_GPUS_PER_PROC=3

CTRL_NIC="${UCCL_TEST_OOB_IFACE:-bond0.33}"
MASTER_PORT="${UCCL_TEST_MASTER_PORT:-8282}"
STATE_TAG="${UCCL_TEST_TAG:-manual}"
STATE_DIR="${UCCL_HOME}/collective/rdma/tests/.state/${STATE_TAG}"
TIMEOUT_SEC="${UCCL_TEST_TIMEOUT_SEC:-180}"
DRY_RUN="${UCCL_TEST_DRY_RUN:-0}"
ALLOW_PXB="${UCCL_TEST_ALLOW_PXB:-1}"
DISABLE_HCA_LOOKUP="${UCCL_TEST_DISABLE_HCA_LOOKUP:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MASTER_FILE="${STATE_DIR}/master_addr.txt"
NODE_FILE="${STATE_DIR}/node_${RANK}.ip"

NCCL_PATH="${UCCL_HOME}/thirdparty/nccl/build/lib"

NUM_CHANNELS=2
P2P_NET_CHUNKSIZE=524288
BUFFSIZE=8388608
CHANNELS_NET_PEER=2
ALGO="${UCCL_TEST_NCCL_ALGO:-}"
NUM_QPS_PER_CONNECTION=2
SPLIT_DATA_ON_QPS=1

wait_for_file() {
  local path="$1"
  local waited=0
  while [[ ! -s "$path" ]]; do
    sleep 1
    waited=$((waited + 1))
    if (( waited >= TIMEOUT_SEC )); then
      echo "Timed out waiting for $path"
      exit 1
    fi
  done
}

local_ip() {
  ip -o -4 addr show dev "$1" 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}'
}

LOCAL_IP="$(local_ip "$CTRL_NIC")"
if [[ -z "$LOCAL_IP" ]]; then
  echo "Could not get IPv4 on ${CTRL_NIC}"
  exit 1
fi
if [[ ! -f "$TEMPLATE_FILE" ]]; then
  echo "Missing template file: $TEMPLATE_FILE"
  exit 1
fi

mkdir -p "$STATE_DIR"
echo "$LOCAL_IP" > "$NODE_FILE"

if [[ "$RANK" == "0" ]]; then
  echo "${LOCAL_IP}:${MASTER_PORT}" > "$MASTER_FILE"
  wait_for_file "${STATE_DIR}/node_0.ip"
  wait_for_file "${STATE_DIR}/node_1.ip"
  NODE0_IP="$(cat "${STATE_DIR}/node_0.ip")"
  NODE1_IP="$(cat "${STATE_DIR}/node_1.ip")"
fi

wait_for_file "$MASTER_FILE"
MASTER_ADDR="$(cat "$MASTER_FILE")"

# Build active HCA map: mlxX -> mlxX:port
HCA_NAMES="${UCCL_TEST_HCA_NAMES:-${NCCL_IB_HCA:-}}"

if [[ "$TEST" == "nccl" ]]; then
  PLUGIN_PATH=""
elif [[ "$TEST" == "uccl" ]]; then
  PLUGIN_PATH="uccl"
  export LD_LIBRARY_PATH="${UCCL_HOME}/collective/rdma:${LD_LIBRARY_PATH:-}"
else
  echo "Unsupported test type: $TEST"
  exit 1
fi

echo "Rank=$RANK local_ip=$LOCAL_IP master=$MASTER_ADDR"
echo "NCCL_IB_HCA=$HCA_NAMES"

export NCCL_IB_DISABLE=0
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME="$CTRL_NIC"
export NCCL_IB_HCA="$HCA_NAMES"
export NCCL_IB_QPS_PER_CONNECTION="$NUM_QPS_PER_CONNECTION"
export NCCL_IB_SPLIT_DATA_ON_QPS="$SPLIT_DATA_ON_QPS"
export NCCL_IB_PCI_RELAXED_ORDERING=1
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
export NCCL_IB_GID_INDEX=3
if [[ -n "$ALGO" ]]; then
  export NCCL_ALGO="$ALGO"
else
  unset NCCL_ALGO
fi
export NCCL_MAX_NCHANNELS="$NUM_CHANNELS"
export NCCL_MIN_NCHANNELS="$NUM_CHANNELS"
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_SOCKET_NTHREADS=2
export NCCL_NCHANNELS_PER_NET_PEER="$CHANNELS_NET_PEER"
export NCCL_P2P_NET_CHUNKSIZE="$P2P_NET_CHUNKSIZE"
export NCCL_BUFFSIZE="$BUFFSIZE"
export NCCL_DMABUF_ENABLE=1
export LD_LIBRARY_PATH="$NCCL_PATH:${LD_LIBRARY_PATH:-}"
export NCCL_IB_MERGE_NICS=0
export NCCL_NVLS_ENABLE=0
export NCCL_CROSS_NIC=2
export NCCL_PXN_DISABLE=1
if [[ -n "$PLUGIN_PATH" ]]; then
  export NCCL_NET_PLUGIN="$PLUGIN_PATH"
else
  unset NCCL_NET_PLUGIN
fi
export UCCL_PIN_TO_NUMA=0
export UCCL_NUM_ENGINES=1

NCCL_DEBUG=INFO GLOG_v=4 "${SCRIPT_DIR}/nccl_reduce_multi" \
  -m "$MASTER_ADDR" \
  -n "$NUM_GPUS_PER_PROC" \
  -N "$NUM_PROCS" \
  -r "$RANK"
