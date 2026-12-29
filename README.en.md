# Classifying 16 types of buildings with limited training data

[日本語](README.md) · English · [中文简介](README.md#中文简介) · [Experiment notes](results/RESULTS.md) · [Classifier code](src/model.py)

With 1,120 labeled images, my early ResNet50 runs got nearly everything right in training and only about 58–60% on validation. So I froze a pretrained ConvNeXt-Large and tried several classifiers on the features it extracted.

| Model (scores from the original notebooks) | Validation accuracy on 800 images |
| --- | ---: |
| Kernel PCA and SVM | 75.38% |
| Four-model stack | 74.75% |

The SVM finished slightly ahead in these runs, but the totals don't show which images each model got wrong. I added a paired evaluation so the next run will show that.

The numbers above come from the original notebooks. I don't have an official hidden-test score. The course images aren't in this repository, and I haven't rerun the image pipeline on them.

## Try the comparison without training

The ten fictional examples below need only the Python 3.10+ standard library.

```sh
python3 -m src.compare examples/synthetic/baseline.csv examples/synthetic/candidate.csv
python3 -m unittest discover -s tests -v
```

Both models get six out of ten right, and each gets two examples right that the other misses. If every class counts equally, though, macro recall is **44.44%** for the baseline and **66.67%** for the candidate. Add `--json` for per-class recall and a count of each change in predicted label.

To exercise the classifiers, run the next two commands in a virtual environment. On macOS, LightGBM and XGBoost may also need an OpenMP runtime.

```sh
python3 -m pip install -r requirements-classifier.txt
python3 -m src.smoke
```

This fits the four-model stack on synthetic features and checks 64 paired predictions. On my machine Label Spreading hit the original 30-iteration limit, and with a cap of 200 it converged at iteration 44. I don't know whether the course images would behave the same way.

## Run with images

```sh
python3 -m pip install -r requirements.txt
python3 -m src.run --data-root ./gw_dataset --output-dir artifacts --compare-svm
```

Use a dataset you have permission to process. Put 224 × 224 PNGs in `train/`, `train-u/` and `val/` inside `gw_dataset/`. Integer labels in `y_train.npy` and `y_val.npy` must follow the sorted filenames. The original split contained 1,120 labeled training images, 80 unlabeled images and 800 validation images. The first run downloads pretrained weights.

- [Feature extraction](src/features.py) averages ConvNeXt features across ten crops of each image.
- [Training](src/model.py) keeps pseudo-labels with confidence of at least 0.85. Logistic regression combines the original features with out-of-fold predictions from Random Forest, LightGBM, XGBoost and SVM. Only the SVM branch uses kernel PCA.
- [Evaluation](src/evaluate.py) compares that fitted SVM branch with the full stack on the same held-out matrix. Look in `metrics.json` for convergence diagnostics and `paired-metrics.json` for the comparison.

The default `--label-max-iter` is 30. Use a fresh output directory or `--force-features` when the dataset changes. Row IDs only match within one run, so give the images stable IDs before you compare separate runs.

The code is available under the [MIT License](LICENSE). Dataset and model-weight terms are separate.
