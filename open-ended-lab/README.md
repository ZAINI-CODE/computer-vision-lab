# OEL solution guide

**Course:** Computer Vision (Lab), CSE6508  
**Student:** Muhammad Zain · **Roll:** FA-23-BSCS-530 · **Section:** L  
**Instructor:** Mehmood Anwar

## Deliverables

- [Google Colab notebook](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/open-ended-lab/FA-23-BSCS-530_Muhammad_Zain_OEL.ipynb)
- [Download notebook](FA-23-BSCS-530_Muhammad_Zain_OEL.ipynb)
- [Detailed OEL solution report (PDF)](FA-23-BSCS-530_Muhammad_Zain_OEL_Report.pdf)
- [Original OEL brief](Computer_Vision_OEL_mehmood_anwar.pdf)

- [Python source with numbered task sections](smart_image_classifier.py)
- [Full output gallery](outputs/)

## Smart Image Classifier

Frozen VGG16 led the local Jupyter CPU run with 66.3% test accuracy and 0.6623 macro F1. The augmented CNN reached 62.2%, the original CNN reached 60.2%, and HOG + SVM reached 49.5%.

![Model performance on the shared test set](outputs/05-baselines.png)

## Task index

| Task | Implementation | Saved outputs |
| --- | --- | --- |
| 1 | Sample five CIFAR-10 classes and inspect contours | [Samples](outputs/01-samples.png) · [Counts](outputs/01-counts.png) · [OpenCV](outputs/01-processing.png) |
| 2 | Extract 1,764 HOG features per descriptor and fit a linear SVM | [HOG](outputs/02-hog.png) |
| 3 | Train a two-block CNN for five epochs | [Learning curves](outputs/03-cnn.png) |
| 4 | Freeze VGG16 and train its new head for three epochs | [Learning curves](outputs/04-vgg16.png) |
| 5 | Compare accuracy, macro scores and fit times | [Table](outputs/scores.png) · [Confusion matrix](outputs/05-confusion.png) · [Errors](outputs/05-errors.png) |
| 6 | Repeat the CNN run with flips and rotations | [Training](outputs/06-augmented.png) · [Before and after](outputs/06-comparison.png) |

## Results

![Baseline scores and elapsed fit times](outputs/scores.png)

VGG16 correctly identified 164 of 200 automobiles but only 99 of 200 birds. Its most frequent error was labeling 44 birds as deer. In the examples above, the car occupies little of the frame, the deer’s face is surrounded by dense foliage, and the plane’s wings resemble a bird in flight. These are plausible explanations for the predictions.

Augmentation improved accuracy from 60.2% to 62.2% and macro F1 from 0.6123 to 0.6266. It recovered 20 additional correct classifications overall. Frozen VGG16 still classified 41 more images correctly.

## Reproduction

The saved outputs come from a local Jupyter CPU run with Python 3.12.16 and TensorFlow 2.18.1. The 5,000 development images split into 4,000 fitting and 1,000 validation examples. All classifiers use the same 1,000 separate test images. Times cover fitting, including validation for the networks, and exclude HOG extraction and prediction.

Use the notebook link above, select a T4 GPU in Colab and run all cells. Keras downloads CIFAR-10 and VGG16 weights automatically. Access to this private repository is required. For local use, install the [course dependencies](../requirements.txt) plus IPython, then run `python smart_image_classifier.py` in this directory. The notebook preserves inline outputs. The Python file displays plots interactively.
