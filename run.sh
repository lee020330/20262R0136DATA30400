#!/usr/bin/env bash
# Reproduces the final Kaggle submission (public LB 0.88256).
# Prerequisites: README.md, sections "Data" and "Intermediate files".
set -e

# 1) (optional, ~6.5 h GPU) train the review<->product cross-encoder.
#    Skip if outputs/listwise_ce_v252_microsoft_deberta_v3_large_f8_n18000/best_model was downloaded.
if [ "$1" = "--train" ]; then
  V252_EPOCHS=2 python 01_train_ce.py     # the submitted model was trained for 2 epochs
fi

# 2) (~11 h on an 8 GB GPU, resumable) cross-encoder scores for the top-100 candidates of every test query.
#    Skipped automatically for parts already present in outputs/test_ce_v255/parts (downloadable).
python 02_score_ce.py

# 3) (~3 min CPU) review memory + time + votes + offset + era signals + dual softmax -> outputs/final/2023100019_final.csv
python 03_final_fusion.py

# baselines of the report table (BM25, first-stage retrievers, LTR stacking): python baselines.py
