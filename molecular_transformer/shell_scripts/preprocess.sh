
FOLD_NUM=$1

python preprocess.py -train_src molecular_transformer/data/fold0/custom_split_tokenized/train_src.txt \
                     -train_tgt molecular_transformer/data/fold0/custom_split_tokenized/train_tgt.txt \
                     -valid_src molecular_transformer/data/fold0/custom_split_tokenized/val_src.txt \
                     -valid_tgt molecular_transformer/data/fold0/custom_split_tokenized/val_tgt.txt \
                     -save_data molecular_transformer/data/fold0/custom_split_tokenized/ \
                     -src_seq_length 1200 -tgt_seq_length 1200 \
                     -src_vocab_size 1000 -tgt_vocab_size 1000 -share_vocab
