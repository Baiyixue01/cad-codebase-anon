#!/usr/bin/env bash
set -e

source /root/envs/jepa-cad2/bin/activate
cd /path/to/project/jepa-cad-stage2-train

export PYTHONPATH=/path/to/project/jepa-cad-stage1-clip:$PYTHONPATH
export PYTHONPATH=/path/to/project/jepa-cad-stage2-train:$PYTHONPATH

mkdir -p logs

for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i nohup python -u -m stage2_code_decoder.precompute_embeddings \
    --num-shards 8 \
    --shard-id $i \
    --mode both \
    > logs/precompute_pred_shard_${i}.log 2>&1 &
done

echo "started 8 pred embedding jobs"
