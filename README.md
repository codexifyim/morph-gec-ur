# SAGE-Urdu Morphology Aware Sequence Tagging for Urdu GEC

Run order (details in paper/main.tex, Appendix A):
1. `bash pipeline_script/01_data.sh`            data -> tags -> vocab -> clean pool
2. `SEED=10 bash pipeline_script/02_stage1.sh`  stage 1 (also seeds 11, 12 for ensemble)
3. `K=0 SEED=10 bash pipeline_script/03_fold.sh` per fold K=0..4: confusion mining, stage 2 (Gold-guided), stage 3, tuning, prediction
4. `K=0 bash pipeline_script/04_ensemble_fold.sh` ensemble (all folds)
5. `bash pipeline_script/05_collect.sh`          pooled scores, bootstrap, M2 export, paper tables

# Dataset links

[UrduGEC-Gold](https://huggingface.co/datasets/Kagura-Ahad-123/UrduGEC-Gold)

[UrduGEC-Synthetic](https://huggingface.co/datasets/Kagura-Ahad-123/UrduGEC-Synthetic)
