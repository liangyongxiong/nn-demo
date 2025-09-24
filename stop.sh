#!/bin/bash

#features="torchrun run_distribute.py"
features="accelerate launch run_accelerate.py"

for feature in $features; do
    result=`ps -ef | grep $feature | grep -v grep`
    if [ ! -z "$result" ]; then
        ps -ef | grep $feature | grep -v grep | awk '{print $2}' | xargs kill -9
    fi
done
