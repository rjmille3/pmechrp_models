python translate.py -model data/fold0/models/average_final_3.pt \
                    -src data/fold0/custom_split_tokenized/test_src.txt \
                    -output data/fold0/preds/top10.txt \
                    -batch_size 256 -replace_unk -max_length 500 -fast \
                    -n_best 10 \
                    -gpu 0
