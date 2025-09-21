#!/bin/bash

python -m t5chem.run_trainer \
    --data_dir data/mc_fold0/t5chem_split \
    --output_dir data/mc_fold0/models \
    --task_type product \
    --pretrain pretrained_model/USPTO_500_MT \
    --num_epoch 100 \
    --log_step 20
