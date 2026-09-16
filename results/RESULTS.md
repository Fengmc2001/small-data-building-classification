# Results note

I retained the result history below instead of merging different runs into one headline number.

| Run | Validation result | Status |
| --- | ---: | --- |
| Kernel PCA + SVM | 75.38% | Saved output from the original experiment notebook |
| Four-model stacking | 74.75% | Saved output from the original experiment notebook |
| ConvNeXt feature extraction with a later cached-model run | 77.00% | Recorded in a notebook, but its saved output refers to an older local `test3` path that is no longer present. I do not treat it as a clean, reproducible result in this repository. |
| ViT follow-up | about 93% | I observed this in a later experiment, but did not retain the code, configuration, or logs. I include it only as a research note and do not use it as benchmark evidence. |

The course used a separate hidden test set. I retained no official hidden-test score, so every number above is a validation result rather than a final test result.
