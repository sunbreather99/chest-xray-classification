# Check the three-epoch test results

From the repository root, run `python verify_metrics.py` with Python 3.9 or newer. This uses the standard library to check the published CSV, including the 14 label differences and macro means. A difference up to 0.0000015 can arise from rounding both input scores and the difference to six decimals.

| Model | Macro AUROC | Mean average precision |
| --- | ---: | ---: |
| DenseNet121 | 0.8061 | 0.2525 |
| DenseNet121 + GWSA + LCD | 0.8015 | 0.2487 |

## Verify against the original predictions

If you have the original private evaluation archive, extract it outside the repository. The eval directory must contain A_densenet121 and B_gwsa_lcd, each with metrics.json and test_preds.npz. Use an environment with NumPy and scikit-learn.

```sh
python verify_metrics.py --eval-dir "path/to/eval"
```

This second check recomputes the per-label AUROC and average precision from the probabilities and labels for 25,596 test images. It does not load model checkpoints or train models. Fresh training runs may produce different scores.
