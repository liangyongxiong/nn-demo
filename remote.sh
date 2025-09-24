#!/bin/bash

cd $(dirname "$0")

nodes="devcloud shirleen"
directory="/root/workspace/nn-demo"
files="start.sh stop.sh run_single.py run_torchrun.py run_accelerate.py"

clean_files() {
    for node in $nodes; do
        ssh $node "cd $directory; rm -rf $files nohup.out core.*"
        echo "node [$node] clean done"
    done
}

sync_files() {
    for node in $nodes; do
        rsync -rc $files $node:$directory
        echo "node [$node] sync [$files]"
    done
}

stop_training() {
    for node in $nodes; do
        ssh $node "cd $directory; bash stop.sh"
        echo "node [$node] stop done"
    done
}

start_training() {
    rank=0
    for node in $nodes; do
        ssh $node "cd $directory; bash start.sh $rank"
        echo "node [$node] start as rank [$rank]"
        let rank=$rank+1
    done
}

exec_entry() {
    if [ $# -eq 0 ]; then
        show_usage
    elif [ "$1" = "clean" ]; then
        clean_files
    elif [ "$1" = "sync" ]; then
        sync_files
    elif [ "$1" = "stop" ]; then
        stop_training
    elif [ "$1" = "start" ]; then
        clean_files
        sync_files
        stop_training
        start_training
    else
        echo "unknown command: $1"
    fi
}

show_usage() {
    echo "remote controller"
    echo ""
    echo "usage: remote.sh [-h]"
    echo ""
    echo "options:"
    echo "  -h      show help message"
    echo "  clean   clean files on remote servers"
    echo "  sync    sync files to remote servers"
    echo "  stop    stop distributed training"
    echo "  start   start distributed training"
}

check_opts() {
    while getopts ':h' OPT; do
        case "$OPT" in
        h)
            show_usage
            exit 0
            ;;
        \?)
            show_usage
            exit 1
            ;;
        esac
    done
}

check_opts "$@"
exec_entry "$@"
