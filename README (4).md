# Chest X-ray classification with DenseNet121, GWSA and LCD

Does adding group-wise spatial attention (GWSA) and a label-dependency head (LCD) improve detection across 14 thoracic findings? We compared both models on the NIH ChestX-ray14 official split using 512 × 512 images, three training epochs and seed 0.

**[Open the reproduction notebook](notebooks/reproduction/gwsa_lcd_reproduction.ipynb)** · [See all 14 test results](results/test_metrics.csv) · [Explore the other experiments](#other-experiments)

## Results

| Model | Validation macro AUROC | Test macro AUROC | Test mAP |
| --- | ---: | ---: | ---: |
| A · DenseNet121 | 0.8273 | **0.8061** | **0.2525** |
| B · DenseNet121 + GWSA + LCD | **0.8288** | 0.8015 | 0.2487 |

The ranking reversed between validation and test. Model B had higher test AUROC for 4 of 14 labels, with its largest gain on pneumothorax (+0.0027). Its largest drop was on hernia (−0.0274). The baseline led by 0.0046 in test macro AUROC. This comparison covers one seed and a short training schedule.

We checked the scores against saved probabilities and binary labels for 10,594 validation images and 25,596 test images. Each label contributes equally to macro AUROC and mean average precision (mAP). The [CSV](results/test_metrics.csv) gives per-label scores and the macro mean. Only aggregate results are included here.

## Run the A/B comparison

1. Import [gwsa_lcd_reproduction.ipynb](notebooks/reproduction/gwsa_lcd_reproduction.ipynb) into a fresh Kaggle session. Attach the [NIH Chest X-rays dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data), enable internet and select two T4 GPUs.
2. Run the setup cells. They fetch the upstream implementation at commit `af8e9cb` and write the project files into the Kaggle working directory. Start with a fresh session because the setup replaces the local upstream checkout.
3. Check the model summary for GWSA module counts. The baseline should have 0 and the attention model should have 40. Run the full notebook to train both models and evaluate the complete validation and test splits.
4. Inspect `auc_comparison.csv` and the two `eval/<model>/metrics.json` files in the Kaggle output. Training uses a batch of 32 per GPU and a learning rate of 0.001 for the first two epochs, then 0.0001 for the third.

The original training session stopped partway through B's third epoch. The [recovery notebook](notebooks/reproduction/gwsa_lcd_finish_run1.ipynb) resumed B from its two-epoch checkpoint and evaluated both models. Use it only for that recovery case. A completed run of the main notebook already evaluates both models.

## Other experiments

These notebooks preserve the team’s experiment configurations. The scores above cover only the A/B run. The remaining notebooks contain code without saved execution outputs.

| Experiment | Notebook | Required Kaggle inputs |
| --- | --- | --- |
| Export features for A and B | [Feature extraction](notebooks/experiments/extract_features.ipynb) | NIH images, metadata and A/B checkpoints |
| C · Residual GWSA with LCD | [GWSA-R training](notebooks/experiments/gwsa_r_train.ipynb) | NIH images and metadata, A/B checkpoints and evaluation files |
| A · Three-epoch seed checks | [Seed 1](notebooks/experiments/member1_wave1_A_seed1.ipynb), [seed 2](notebooks/experiments/member2_wave2_A_seed2.ipynb) | NIH images and metadata only |
| D · LCD alone | [Three epochs, seed 0](notebooks/experiments/member2_wave1_D_seed0.ipynb) | NIH images and metadata only |
| E · LCD+ with an NPMI prior | [Three epochs, seed 0](notebooks/experiments/member1_wave2_E_seed0.ipynb) | NIH images and metadata only |
| A · Extended baseline | [Ten epochs, seed 0](notebooks/extended/member1_10ep_A_seed0.ipynb) | NIH images and metadata only |
| E · Extended LCD+ | [Ten epochs, seed 1](notebooks/extended/member2_10ep_E_seed1.ipynb) | NIH images and metadata only |

## Team and attribution

Saksham Chopra, Ankit Kumar Sharma and Saksham Kumar Sharma worked on this project at Netaji Subhas University of Technology. The member numbers in the notebook filenames identify run assignments. The team adapted DenseNet feature access for attention insertion, updated distributed training and checkpoint recovery, and evaluated predictions on the full splits.

The notebooks build on Xu et al., *Learning group-wise spatial attention and label dependencies for multi-task thoracic disease classification*, Neurocomputing 573 (2024). See the [upstream implementation](https://github.com/YujiaKCL/Chest-Xray14-GWSA-LCD) and the file-by-file changes documented in the reproduction notebook.
