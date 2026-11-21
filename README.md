# Classifying Ship Types from Photographs

A deep learning model that sorts ship photos into five types: **Cargo, Military, Carrier (vehicle carriers), Cruise and Tankers**.

Individual project for MGSC 673 (Intro to AI & Deep Learning), McGill MMA, Fall 2026.

## Why it matters

Coast guards and port authorities rely on AIS to know which ships are nearby, but AIS can be switched off, falsified or missing (military vessels are not always required to transmit it). An image-based system that recognizes ship type from photos, such as those taken by survey boats or port cameras, could serve as a backup when AIS is unavailable.

## Results at a glance

| Experiment | Validation accuracy | Validation macro F1 |
|---|---|---|
| 1. Baseline CNN (from scratch) | 68.3% | 0.682 |
| 2. CNN + class weights | 65.3% | 0.668 |
| 3. CNN + data augmentation | 64.0% | 0.611 |
| 4. ResNet-18, frozen (final layer only) | 74.5% | 0.750 |
|| **5. ResNet-18, all layers unfrozen** | **77.1%** | **0.777** |

The final model (Experiment 5) reached **75.1% accuracy and 0.750 macro F1 on the held-out test set**.

![Test set confusion matrix](images/test_confusion_matrix.png)

The main weakness is **tankers being predicted as Cargo**: 109 of the 182 tanker photos in the test set were predicted as Cargo. Cruise was identified best, and Military and Carrier predictions were usually correct (precision 0.984 and 0.942).

## Key decisions

- **Macro F1 to compare models.** The classes are not balanced, and about 1/3 of the labelled photos are cargo ships. Because the model sees Cargo examples more often during training, it could learn to predict Cargo more often than the other types, so macro F1 was used to compare models fairly across classes.
- **One change per experiment.** Each experiment changes one thing and is evaluated the same way as the baseline. After each one, a decision is made about what to keep for the next experiment.
- **No class weights or augmentation in the ResNet-18 models.** Class weights raised Tankers recall (0.377 to 0.530) but dropped Cargo recall (0.723 to 0.538), so they did not fix the confusion between Cargo and Tankers, they moved it to the other side. Augmentation did worse, with Tankers recall falling to 0.158. Because neither improved the baseline CNN, they were not used in the ResNet-18 experiments.
- **Transfer learning with ResNet-18.** ResNet-18 is pre-trained on ImageNet, so its layers have already learned basic visual patterns such as edges, shapes and textures. With only a few thousand ship photos, reusing these features may work better than learning everything from scratch. Training only the final layer improved recall for every class compared with the baseline CNN.
- **Unfreezing all layers.** With the frozen model, the validation results improved only slightly after the first epoch, so Experiment 5 let every layer learn. This gave the best result of all the experiments.
- **Test set used only once.** The labelled photos were split 70/15/15 (stratified, with a fixed seed). The validation set was used to compare experiments and choose the best model, and the test set was used only on the final model to give an unbiased final score.


![Validation macro F1 by experiment](images/macro_f1_by_experiment.png)

## What else is in the notebook

- Data checks: missing values, duplicate files (found 2 duplicate pairs by image hash), class balance and image sizes
- Per-class reports and confusion matrices for every experiment
- **Grad-CAM** to see which parts of a photo the model focuses on. In some cases it looks at the water instead of the ship.
- Predictions on 2,680 unlabelled photos, including the ones the model was least sure about

## Limitations

- Tankers and Cargo remain confused, so the model should not be relied on to identify tankers.
- Experiment 5 started to overfit in its last epoch (validation loss rose while training loss fell).
- Each experiment was run once with one seed, so small differences between experiments may not be meaningful.
- Class weights and augmentation were only tested on the CNN, not on ResNet-18.
- Training was short (10 epochs for the CNN, 5 for ResNet-18) and the learning rate was not tuned.

## How to run

1. Download the [Game of Deep Learning: Ship Datasets](https://www.kaggle.com/datasets/arpitjain007/game-of-deep-learning-ship-datasets) from Kaggle and unzip it. The images are not included in this repo.
2. Put `ship_type_classification.ipynb` inside the unzipped folder.
3. Install the packages: `pip install -r requirements.txt`
4. Run the notebook from top to bottom. It takes about 25–30 minutes on a CPU. The ResNet-18 ImageNet weights download automatically.

Built with Python 3.13, PyTorch 2.14 and torchvision 0.29.

## Use of AI

AI tools (Claude) were used to help with parts of the code, debugging and editing the written explanations. I revised and edited its suggestions, and reviewed and verified all of the final work.

## Acknowledgements

The baseline CNN, training loop and evaluation code are adapted from the MGSC 673 class lab material (McGill, Prof. Sameer Borwankar).Dataset: [Game of Deep Learning: Ship Datasets](https://www.kaggle.com/datasets/arpitjain007/game-of-deep-learning-ship-datasets) on Kaggle, licensed under the [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/).
