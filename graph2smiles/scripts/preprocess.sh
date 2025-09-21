#!/bin/bash


FOLD_NUM=$1


DATASET=mc_only_fold"$FOLD_NUM"
DATASET_PATH=data/CV_SPLITS/mc_only/fold"$FOLD_NUM/tokenized"
OUT_PATH=data/CV_SPLITS/mc_only/fold"$FOLD_NUM"/preprocessed/


MODEL=g2s_series_rel
TASK=reaction_prediction
REPR_START=smiles
REPR_END=smiles
N_WORKERS=12

python preprocess.py \
  --model="$MODEL" \
  --data_name="$DATASET" \
  --task="$TASK" \
  --representation_start=$REPR_START \
  --representation_end=$REPR_END \
  --train_src="$DATASET_PATH/src-train.txt" \
  --train_tgt="$DATASET_PATH/tgt-train.txt" \
  --val_src="$DATASET_PATH/src-val.txt" \
  --val_tgt="$DATASET_PATH/tgt-val.txt" \
  --test_src="$DATASET_PATH/src-test.txt" \
  --test_tgt="$DATASET_PATH/tgt-test.txt" \
  --log_file="preprocess.log" \
  --preprocess_output_path="$OUT_PATH" \
  --seed=42 \
  --max_src_len=1024 \
  --max_tgt_len=1024 \
  --num_workers="$N_WORKERS"
