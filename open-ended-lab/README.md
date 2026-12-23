# OEL solution guide

**Course:** Computer Vision (Lab), CSE6508  
**Student:** Muhammad Zain · **Roll:** FA-23-BSCS-530 · **Section:** L  
**Instructor:** Mehmood Anwar

## Deliverables

- [Google Colab notebook](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/open-ended-lab/FA-23-BSCS-530_Muhammad_Zain_OEL.ipynb)
- [Download notebook](FA-23-BSCS-530_Muhammad_Zain_OEL.ipynb)
- [Detailed OEL solution report (PDF)](FA-23-BSCS-530_Muhammad_Zain_OEL_Report.pdf)
- [Original OEL brief](Computer_Vision_OEL_mehmood_anwar.pdf)

## What the notebook implements

1. **Data preparation and image processing:** Keras CIFAR-10 download, fixed classes airplane/automobile/bird/cat/deer, balanced subset of 1,000 train and 200 test examples per class, 2 × 5 sample grid, count plot and OpenCV grayscale/blur/Canny comparison for three images.
2. **HOG + SVM:** HOG with 9 orientations and 4 × 4 pixel cells, a feature visualization and standardized LinearSVC.
3. **Small CNN:** the specified 32- and 64-filter Conv2D blocks, max pooling, Dense(64), softmax, Adam, five epochs and a 20% validation split.
4. **VGG16 transfer learning:** frozen ImageNet VGG16 base, global average pooling, Dense(128), dropout and softmax; three epochs and validation plots.
5. **Comparison:** same held-out test images for the three baselines, accuracy, macro precision, macro recall, macro F1, training time, a best-baseline confusion matrix and three explained misclassifications.
6. **Optimization and recommendation:** horizontal flip and rotation augmentation on the custom CNN, before/after evaluation, learning curves and a six-line recommendation printed from the measured results.

## Run in Colab

1. Open the notebook link and select a T4 GPU under **Runtime → Change runtime type**.
2. Run all cells from the top. The first setup cell installs OpenCV and scikit-image; Keras downloads CIFAR-10 automatically.
3. Keep the outputs and plots visible in the submitted notebook as required by the OEL brief.

No dataset files need to be uploaded. The notebook has not been run in this environment, so no accuracy or runtime results are asserted here. Results depend on the Colab runtime and training randomness.



