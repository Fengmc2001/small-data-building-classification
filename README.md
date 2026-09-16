# Small-Data Building Image Classification

I built this project for a 16-class building-image classification task under a deliberately small-data setting: 1,120 labeled images, 80 unlabeled images, and 800 validation images. My initial end-to-end ResNet50 fine-tuning runs reached nearly perfect training accuracy but only about 58–60% on validation. That gap pushed me away from training a large vision model as the classifier and toward a hybrid pipeline built around pretrained visual features.

The final retained implementation uses ConvNeXt-Large as a frozen feature extractor and averages features across TenCrop views at inference time. I then add high-confidence pseudo-labels with Label Spreading, reduce features with cosine-kernel PCA, and combine SVM, Random Forest, XGBoost, and LightGBM in a stacking classifier. The project reflects the practical question I wanted to answer: how can I get useful generalization from a small image dataset without pretending that a large end-to-end model has enough data?

## What I built

The repository turns the original course notebooks into a small, runnable pipeline. `src/data.py` keeps the supplied image-and-label layout intact. `src/features.py` handles TenCrop preprocessing and ConvNeXt feature extraction. `src/model.py` contains pseudo-label selection and the hybrid classifier, while `src/run.py` trains, evaluates, and writes only local artifacts.

```text
images -> ConvNeXt-Large + TenCrop -> 1536-d features
                                      |
                         Label Spreading on 80 unlabeled images
                                      |
             Kernel PCA + SVM / Random Forest / XGBoost / LightGBM
                                      |
                           Logistic-regression stacking classifier
```

## Result record

The original experiment history is not fully internally consistent, so I keep the numbers separated rather than selecting the most flattering one. The retained stacking run reports 74.75% validation accuracy, while a single SVM reports 75.38%. A later cached-model notebook records 77.00%, but its saved output refers to a now-missing local path; I have therefore not used it as the repository's headline result.

I also explored a ViT approach later and observed a validation score around 93%. I no longer have the corresponding code, configuration, or logs, so I do not present it as reproducible evidence. It is a follow-up research note, not a benchmark claim. The full record is in [results/RESULTS.md](results/RESULTS.md).

The original course used a hidden test set. I do not have an official hidden-test score, so all reported values are validation results.

## Reproducing the retained pipeline

The course dataset is not included. Put an authorized copy in a local directory with this layout:

```text
gw_dataset/
  train/*.png
  train-u/*.png
  val/*.png
  y_train.npy
  y_val.npy
```

Create an environment, install the dependencies, and run the pipeline. The first execution downloads pretrained ConvNeXt weights through `timm` and can take substantial time on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.run --data-root /path/to/gw_dataset --output-dir artifacts
```

The command saves the feature cache, model, confusion matrix, and metrics under `artifacts/`. Those outputs are ignored by Git because they are generated files and the trained models are large and version-sensitive.

## Scope and limitations

I publish my pipeline code, not the course dataset, course materials, or trained binary artifacts. The original notebooks contained several experimental branches, cached models, and duplicated downloads; this repository preserves the final engineering path rather than presenting that working directory as a polished research record. The implementation has not been rerun after this cleanup because the original dataset is excluded.

## License

The code in this repository is available under the [MIT License](LICENSE). The dataset, pretrained model weights, and third-party libraries have their own terms.
