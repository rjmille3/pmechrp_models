#!/bin/bash

#For model path, provide the path to a pretrained checkpoint
#In the case where the pretrained checkpoint uses a different vocabulary from the fine tuning vocabulary, provide the length of the vocabulary used in pretraining with --checkpoint_vocab_length


python -m molbart.fine_tune \
  --dataset_type intermediates \
  --data_path data/mc_fold0/ \
  --model_path models/USPTO_mixed/last2.ckpt \
  --vocabulary_path vocab/pmechrp_vocab.json\
  --checkpoint_vocab_length 523 \
  --task forward_prediction \
  --n_epochs 200 \
  -lr 0.001 \
  --schedule cycle \
  --batch_size 24 \
  --acc_batches 4 \
  --augmentation_strategy all \
  --augmentation_probability 0.1 \
  --n_gpus 1
