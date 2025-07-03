#!/bin/bash

ROOT_DIR=${YOUR_ROOT_DIR}
timestamp=$(date +"%Y%m%d_%H%M%S")
log_dir="${ROOT_DIR}/logs/test-logs/logs_${timestamp}"
mkdir -p ${log_dir}

SEEDS=(0 1 2 3 5 10 21 51 100 1000 2121 5151)

NUM_GPUS=4
device_counter=0

for seed in ${SEEDS[@]}
do
  for repeat in {1..3}
  do
    cuda_device=$((device_counter % NUM_GPUS))
    export CUDA_VISIBLE_DEVICES=${cuda_device}
    device_counter=$((device_counter + 1))

    logfile="${log_dir}/seed_${seed}_repeat_${repeat}.log"

    python ${ROOT_DIR}/scripts/plan_guided.py --random_seed ${seed} &> ${logfile} &
    sleep 7
  done

done

wait

echo "Summary of results:"
for seed in ${SEEDS[@]}
do
  for repeat in {1..3}
  do
    logfile="${log_dir}/seed_${seed}_repeat_${repeat}.log"
    if grep -q "Done at timestep:" ${logfile}; then
      echo "Seed ${seed}, Repeat ${repeat}: Success"
    else
      echo "Seed ${seed}, Repeat ${repeat}: Failed"
    fi
  done
done
