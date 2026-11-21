# Classifying Ship Types from Photographs

A deep learning model that sorts ship photos into five types: **Cargo, Military, Carrier (vehicle carriers), Cruise and Tankers**.

Individual project for MGSC 673 (Intro to AI & Deep Learning), McGill MMA, Fall 2026.

## Why it matters

Coast guards and port authorities rely on AIS to know which ships are nearby, but AIS can be switched off, falsified or simply missing (military vessels are not always required to transmit it). A model that recognizes ship type from a photo, such as one taken by a port camera or survey boat, could serve as a backup when AIS is unavailable.

## Results at a glance

| Experiment | Validation accuracy | Validation macro F1 |
|---|---|---|
| 1. Baseline CNN (from scratch) | 68.3% | 0.682 |
| 2. CNN + class weights | 65.3% | 0.668 |
| 3. CNN + data augmentation | 64.0% | 0.611 |
| 4. ResNet-18, frozen (final layer only) | 74.5% | 0.750 |
| **5. ResNet-18, all layers fine-tuned** | **77.1%** | **0.777** |

The final model (Experiment 5) reached **75.1% accuracy and 0.750 macro F1 on the held-out test set**.

![Test set confusion matrix](images/test_confusion_matrix.png)

The main weakness is **tankers being predicted as cargo ships**: 109 of 182 test tankers were labelled Cargo. Cruise ships were identified best, and Military and Carrier predictions were usually right when made (precision 0.98 and 0.94).

## Key decisions

- **Macro F1 as the main metric.** The classes are unbalanced (Cargo is 34% of the photos), so plain accuracy would reward a model that over-predicts Cargo.
- **One change per experiment.** Each experiment changed a single thing from an earlier model so its effect could be read directly.
- **Dropped class weights and augmentation.** Class weights raised tanker recall but cut cargo recall by about the same amount, moving the confusion to the other side instead of fixing it. Augmentation made the confusion worse. Neither was carried into the ResNet-18 models.
- **Transfer learning over a bigger custom CNN.** With about 4,400 small training photos and a laptop CPU, a pre-trained ResNet-18 improved recall for every class at once.
- **A held-out test set.** The data was split 70/15/15 (stratified, fixed seed). Experiments were compared on validation only, and the test set was used once, on the final model.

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

## Acknowledgements

The baseline CNN, training loop and evaluation code are adapted from the MGSC 673 class lab material (McGill, Prof. Sameer Borwankar). Dataset: "Game of Deep Learning: Ship Datasets" on Kaggle.
