
python tools/average_models.py \
  -m data/fold0/models/_step_80000.pt \
     data/fold0/models/_step_90000.pt \
     data/fold0/models/_step_100000.pt \
  -o data/fold0/models/average_final_3.pt
