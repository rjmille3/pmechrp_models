python -m t5chem.run_prediction \
    --data_dir data/mc_fold0/t5chem_split/test.source \
    --model_dir data/mc_fold0/models/best_cp-1234 \
    --prediction data/mc_fold0/preds/top10.txt \
    --num_beams 10 \
    --num_preds 10 \
    --batch_size 32
