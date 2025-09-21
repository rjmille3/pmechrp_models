#!/bin/bash

DATASET="mc_only_fold0"
DATASET_PATH="data/mc_fold0"
OUT_PATH=data/mc_fold0/preds
CHECKPOINT=data/mc_fold0/models/model.30000_5.pt

BS=30
T=1.0
NBEST=10
MPN_TYPE=dgat

REPR_START=smiles
REPR_END=smiles

MODEL=g2s_series_rel



python predict.py \
  --do_predict \
  --do_score \
  --model="$MODEL" \
  --data_name="$DATASET" \
  --test_bin="$DATASET_PATH/preprocessed/test_0.npz" \
  --test_tgt="$DATASET_PATH/tokenized/tgt-test.txt" \
  --vocab_file="$DATASET_PATH/preprocessed/vocab_smiles.txt" \
  --result_file="$OUT_PATH/top10.txt" \
  --load_from="$CHECKPOINT" \
  --mpn_type="$MPN_TYPE" \
  --rel_pos="$REL_POS" \
  --seed=42 \
  --batch_type=tokens \
  --predict_batch_size=4096 \
  --beam_size="$BS" \
  --n_best="$NBEST" \
  --temperature="$T" \
  --predict_min_len=1 \
  --predict_max_len=512 \
  --log_iter=100
