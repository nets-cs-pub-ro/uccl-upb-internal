# !/bin/bash
# Usage ./run_nccl_test.sh <rank>
#

if [ -z "$UCCL_HOME" ]; then
	echo "UCCL_HOME env var is not set"
	exit 1
fi

source "$UCCL_HOME"/scripts/shared.sh

RANK=${1}
TEST=${2:-"uccl"}
NUM_PROCS=${2:-1}
NUM_GPUS_PER_PROC=${3:-3}
PROG_OPTION=${4:-0}
PROCS_PER_NODE=${5:-1}

# Names of HCAs.
HCA_NAMES="mlx5_2:1,mlx5_3:1,mlx5_6:1"
# Name of Control NIC.
CTRL_NIC="bond0.33@bond0"
# Path of NCCL
NCCL_PATH="${UCCL_HOME}/thirdparty/nccl/build/lib"

# Number of channels.
NUM_CHANNELS=8
# Chunk size.
# 131072, 262144, 524288
P2P_NET_CHUNKSIZE=524288
# Buffer size.
BUFFSIZE=8388608
# Number of channels per NET peer.
# CHANNELS_NET_PEER=-1
CHANNELS_NET_PEER=8
# Algorithm
# TREE, RING
ALGO=-1

NCCL_PROTO=-1

NUM_QPS_PER_CONNECTION=4
SPLIT_DATA_ON_QPS=1


if [ "$PROG_OPTION" -eq 0 ]; then
    PROG_NAME=all_reduce_perf
    # We force allreduce to use Simple protocol to avoid outlier for both UCCL and NCCL.
    NCCL_PROTO="Simple"
elif [ "$PROG_OPTION" -eq 1 ]; then
    PROG_NAME=alltoall_perf
else
    PROG_NAME=sendrecv_perf
fi


if [ "$TEST" = "nccl" ]; then
    echo "Running NCCL test"
    PLUGIN_PATH=""
elif [ "$TEST" = "uccl" ]; then
    echo "Running UCCL test"
    PLUGIN_PATH="uccl"
	export LD_LIBRARY_PATH="${UCCL_HOME}/collective/rdma":${LD_LIBRARY_PATH}
    #PLUGIN_PATH=`python -c "import uccl; print(uccl.nccl_plugin_path())"`
    echo "PLUGIN_PATH: ${PLUGIN_PATH}"
    echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH}"
else
    echo "Unsupport benchmark type."
    exit 1
fi

NVLINK_ON=1
NVLINK_OFF=$((1 - NVLINK_ON))

echo "Running test: ${PROG_NAME}, ${TEST}, ${NUM_PROCS} nodes, ${NUM_GPUS_PER_PROC} GPUs per process, $((NUM_PROCS * NUM_GPUS_PER_PROC)) GPUs in total."

echo -e "Details: NCCL_NCHANNELS=${NUM_CHANNELS} \n\t NCCL_P2P_NET_CHUNKSIZE=${P2P_NET_CHUNKSIZE} \n\t NCCL_BUFFSIZE=${BUFFSIZE} \n\t NCCL_NCHANNELS_PER_NET_PEER=${CHANNELS_NET_PEER} \n\t NCCL_ALGO=${ALGO} \n\t NCCL_IB_QPS_PER_CONNECTION=${NUM_QPS_PER_CONNECTION} \n\t NCCL_IB_SPLIT_DATA_ON_QPS=${SPLIT_DATA_ON_QPS} \n\t NVLINK_ON=${NVLINK_ON} \n\t NCCL_IB_HCA=${HCA_NAMES}"

echo $NUM_PROCS
echo $PROCS_PER_NODE
export NCCL_IB_DISABLE=0
export NCCL_DEBUG=INFO
export NCCL_IB_HCA=${HCA_NAMES}
export NCCL_IB_QPS_PER_CONNECTION=${NUM_QPS_PER_CONNECTION}
export NCCL_IB_SPLIT_DATA_ON_QPS=${SPLIT_DATA_ON_QPS}
export NCCL_IB_PCI_RELAXED_ORDERING=1
export NCCL_P2P_DISABLE=${NVLINK_OFF}
export NCCL_SHM_DISABLE=${NVLINK_OFF}
export NCCL_IB_GID_INDEX=3
export NCCL_ALGO=${ALGO}
export NCCL_MAX_NCHANNELS=${NUM_CHANNELS}
export NCCL_MIN_NCHANNELS=${NUM_CHANNELS}
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_SOCKET_NTHREADS=2
export NCCL_NCHANNELS_PER_NET_PEER=${CHANNELS_NET_PEER}
export NCCL_P2P_NET_CHUNKSIZE=${P2P_NET_CHUNKSIZE}
export NCCL_BUFFSIZE=${BUFFSIZE}
export NCCL_DMABUF_ENABLE=1
export LD_LIBRARY_PATH=${NCCL_PATH}:${LD_LIBRARY_PATH}
export NCCL_IB_MERGE_NICS=0
export NCCL_NVLS_ENABLE=0
export NCCL_CROSS_NIC=2
export NCCL_PXN_DISABLE=1
export NCCL_NET_PLUGIN=${PLUGIN_PATH}
export UCCL_PIN_TO_NUMA=0
export UCCL_NUM_ENGINES=1

NCCL_DEBUG=INFO GLOG_v=1 ./nccl_reduce_multi -m 172.24.3.1:8282 -n 3 -r $1
