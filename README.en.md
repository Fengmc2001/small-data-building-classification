# Classifying 16 types of buildings with limited training data

[日本語](README.md) · English · [Experiment notes](results/RESULTS.md) · [Classifier code](src/model.py)

With 1,120 labeled images, my early ResNet50 runs got nearly everything right in training and only about 58–60% on validation. I froze a pretrained ConvNeXt-Large and tried several classifiers on the extracted features.

| Model recorded in the original notebooks | Validation accuracy on 800 images |
| --- | ---: |
| Kernel PCA and SVM | 75.38% |
| Four-model stack | 74.75% |

The SVM finished slightly ahead in these runs. The aggregate scores tell me very little about which images each model missed. I added a paired evaluation so a future run can answer that question.

The numbers above come from the original notebooks. I have no official hidden-test score. The course images are excluded and I have not retrained the image pipeline on them here.

## Try the comparison without training

The ten fictional examples below need only the Python 3.10+ standard library.

```sh
python3 -m src.compare examples/synthetic/baseline.csv examples/synthetic/candidate.csv
python3 -m unittest discover -s tests -v
```

Both models get six out of ten right. Each gets two examples right that the other misses. Giving every class equal weight changes the comparison. Macro recall is **44.44% versus 66.67%**. Add `--json` for per-class recall and a count of each change in predicted label.

To exercise the classifiers, run the next two commands in a virtual environment. On macOS, LightGBM and XGBoost may also need an OpenMP runtime.

```sh
python3 -m pip install -r requirements-classifier.txt
python3 -m src.smoke
```

This fits the four-model stack on synthetic features and checks 64 paired predictions. On my machine Label Spreading hit the original 30-iteration limit. With a cap of 200 it converged at iteration 44 on that fixture. The result says nothing about convergence on the course images.

## Run with images

```sh
python3 -m pip install -r requirements.txt
python3 -m src.run --data-root ./gw_dataset --output-dir artifacts --compare-svm
```

Use a dataset you have permission to process. Put 224 × 224 PNGs in `train/`, `train-u/` and `val/` inside `gw_dataset/`. Integer labels in `y_train.npy` and `y_val.npy` must follow the sorted filenames. The original split contained 1,120 labeled training images, 80 unlabeled images and 800 validation images. The first run downloads pretrained weights.

- [Feature extraction](src/features.py) averages ConvNeXt features across ten crops of each image.
- [Training](src/model.py) keeps pseudo-labels with confidence of at least 0.85. Logistic regression combines the original features with out-of-fold predictions from Random Forest, LightGBM, XGBoost and SVM. Only the SVM branch uses kernel PCA.
- [Evaluation](src/evaluate.py) compares that fitted SVM branch with the full stack on the same held-out matrix. Look in `metrics.json` for convergence diagnostics and `paired-metrics.json` for the comparison.

The default `--label-max-iter` is 30. Use a fresh output directory or `--force-features` when the dataset changes. Exported row IDs are valid within one run. Supply stable image IDs before comparing separate runs.

The code is available under the [MIT License](LICENSE). Dataset and model-weight terms are separate.
