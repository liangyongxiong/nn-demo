#!/bin/bash

result=`ps -ef | grep torchrun | grep -v grep`
if [ ! -z "$result" ]; then
    echo "torchrun already exists"
    exit 1
fi

node_rank=$1
master_addr=21.6.90.139
master_port=7890
torchrun_bin=/root/miniconda3/bin/torchrun
accelerate_bin=/root/miniconda3/bin/accelerate

# https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
#export NCCL_SOCKET_IFNAME=eth0
#export NCCL_IB_DISABLE=1
#export NCCL_DEBUG=WARN
#export NCCL_DEBUG_SUBSYS=INT,NET,ENV

# https://pytorch.org/docs/stable/distributed.html
#export TORCH_CPP_LOG_LEVEL=INFO
#export TORCH_DISTRIBUTED_DEBUG=INFO

cd /root/workspace/nn-demo
rm -rf  core.* nohup.out
#nohup $torchrun_bin --nproc-per-node=1 --nnodes=2 --node-rank=$node_rank --master-addr=$master_addr --master-port=$master_port run_torchrun.py &> nohup.out &
nohup $accelerate_bin launch run_accelerate.py &> nohup.out &
