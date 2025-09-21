#!/bin/bash

#ensemble_path is a text file containing paths of the model checkpoints to be used in the ensemble, one per line. This file can contain 1 model to perform single model prediction.
#To reproduce single model results, use n_beams 25, n_unique_beams 10. To reproduce ensemble results, use n_beams 5, n_unique_beams 5.

python -m molbart.predict_ensemble_combinatorial_score_unique_explicit_H \
  --reactants_path data/mc_fold0/custom_split/test_src.txt \
  --products_path  data/mc_fold0/preds/top10.txt \
  --ensemble_path models/ensembles/aug01.txt \
  --batch_size 256 \
  --n_beams 25 \
  --n_unique_beams  10 \
  --vocabulary_path vocab/pmechrp_vocab.json \

