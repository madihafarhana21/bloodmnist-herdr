# bloodmnist-herdr

Trying three different approaches on the [BloodMNIST](https://medmnist.com/) dataset via herdr: a classical
non-deep-learning baseline, a small CNN trained from scratch, and an ImageNet-pretrained ResNet-18 fine-tuned
with `timm`. BloodMNIST is 17,092 blood-cell microscope images in 8 classes (11,959 train / 1,712 val / 3,421 test).

Each approach was developed on its own branch, is now merged into `main` in its own folder, and reports through the same evaluation contract,
[`common/evaluate.py`](common/evaluate.py). Each run picks its model on the **val** split, scores the **test**
split once, and writes `results/<name>.json` with accuracy, macro-F1, one-vs-rest AUC, training time and parameter count.

| Code (run from repo root) | Approach | Input |
|---|---|---|
| [`classical/`](classical/train.py) · `python -m classical.train` | Flatten pixels → PCA (50/100/200, whitened) → best of multinomial logistic regression or LightGBM, picked on val | 28×28 |
| [`cnn/`](cnn/train.py) · `python -m cnn.train` | 3 conv blocks (6 conv layers, 288k params), AdamW + cosine LR, flip/90° rotation augmentation, 40 epochs | 28×28 |
| [`transfer/`](transfer/train.py) · `python -m transfer.train` | `timm` ResNet-18 pretrained on ImageNet: head-only for 2 epochs, then full fine-tune; early-stopped at epoch 37 | 64×64 |

## Results

| Approach | Test accuracy | Macro-F1 | AUC (OvR) | Params | Train time (CPU) |
|---|---:|---:|---:|---:|---:|
| ResNet-18 transfer (timm) | **0.9810** | **0.9813** | **0.9989** | 11,180,616 | 94.7 min |
| Small CNN from scratch | 0.9737 | 0.9719 | 0.9987 | **288,488** | 30.9 min |
| Classical (PCA + GBDT/LogReg) | 0.8518 | 0.8326 | 0.9809 | 577,292 | **3.6 min** |

![Test accuracy against parameter count and training time for the three approaches](assets/accuracy_params_time.png)

Regenerate the table and the plot with `python make_report.py`. It reads `results/*.json` (plus
`worktrees/bake-*/results/*.json` if those worktrees are checked out). Training logs are in `logs/`.

## Which approach wins?

**ResNet-18 transfer has the highest accuracy. The small CNN gives the best accuracy for its cost.**

- **ResNet-18 transfer: best accuracy, most expensive.** It is first on every metric: 98.1% accuracy, 0.981 macro-F1.
  It makes about 65 errors on the 3,421 test images, against the CNN's 90, so roughly 28% fewer mistakes. That
  costs **39× the parameters** (11.2M vs 0.29M) and **3× the training time** (95 vs 31 min). It also needs 64×64
  input, so inference is far slower than the 28×28 models. Choose it when every point of accuracy matters and compute
  is cheap, for example with a GPU.
- **Small CNN from scratch: the practical winner.** It reaches 97.4% accuracy, 0.7 points behind ResNet-18, with
  the **fewest parameters of the three**: about half the classical model and 1/39 of ResNet-18. It trains in a
  third of ResNet-18's time. On the plot it sits in the top-left corner of the parameter panel. Unless the last
  0.7 points matter, this is the model to deploy.
- **Classical baseline: fast, but too inaccurate.** It trains in under 4 minutes, **8.6× faster than the CNN**, but
  is 12 points less accurate (85.2%) and has the lowest macro-F1 (0.833), so it struggles most with the rarer
  classes. Its AUC is still 0.981: it ranks the classes reasonably but often picks the wrong top class. Flattened
  pixels with PCA cannot capture cell shape and texture the way convolutions do. It is a useful floor for
  comparison, not a contender.

### Cost of each approach

| Approach | Accuracy vs. CNN | Params vs. CNN | Train time vs. CNN | Test errors (of 3,421) |
|---|---:|---:|---:|---:|
| Classical | −12.2 pts | 2.0× | 0.12× | ~507 |
| Small CNN | — | 1× | 1× | ~90 |
| ResNet-18 transfer | +0.7 pts | 38.8× | 3.1× | ~65 |

## Caveats

- **One seed per approach and no confidence intervals.** At n = 3,421 the standard error of each accuracy is about
  0.25 points, so the 0.7-point gap between ResNet-18 and the CNN is likely real but small. Running several seeds,
  or a McNemar test on the paired test predictions, would settle it.
- **Different input resolutions.** ResNet-18 used 64×64 images while the other two used 28×28. Part of its lead
  may come from the extra resolution rather than from pretraining. A CNN trained at 64×64 would separate the two effects.
- **All training ran on CPU.** The absolute times would drop sharply on a GPU, the deep models most of all, so
  compare the times with each other rather than reading them as absolute costs.
- **The CNN ran all 40 epochs** of its cosine schedule. Its val loss had been flat since about epoch 30, so more
  epochs alone probably would not close the gap.
- **"Params" means different things across model families.** For the classical model it counts the PCA components
  plus the learned classifier: the coefficients for logistic regression, or one value per tree node for LightGBM.
