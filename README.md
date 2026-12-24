# Computer Vision Lab

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![Google Colab](https://img.shields.io/badge/Run-Google_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Focus-Computer_Vision-2457A7?style=flat-square)

**Muhammad Zain** · **FA-23-BSCS-530** · **Section L**  
Computer Vision (Lab), CSE6508 · Department of Computer Science  
Lahore Garrison University · Instructor: Mehmood Anwar

This repository collects the course lab references, task-wise Colab notebooks and Word reports, four assignments, and the Computer Vision Open Ended Lab (OEL). The OEL notebook compares HOG + SVM, a custom CNN and frozen VGG16 transfer learning on the same CIFAR-10 subset.

## Contents

- [Start in Google Colab](#run-in-google-colab)
- [Lab manual index](#lab-manual-index)
- [Assignment index](#assignment-index)
- [Open Ended Lab](#open-ended-lab)
- [Technology stack](#technology-stack)
- [Repository layout](#repository-layout)
- [Outputs and reproducibility](#outputs-and-reproducibility)

## Run in Google Colab

Open the Colab link for the notebook you need. Choose **Runtime → Change runtime type** and select a GPU for CNN or VGG16 work, then choose **Runtime → Run all**. The notebooks download public datasets or use generated example images; they do not require you to upload a dataset.

The OEL notebook begins with a package setup cell and downloads CIFAR-10 through Keras. It uses a T4-compatible configuration and executes its six tasks in order. The OEL requires 5,000 training and 1,000 test images from five fixed CIFAR-10 classes, so each model uses the same data split.

## Lab manual index

| Manual | Main topic | Source material | Colab notebook | Word report |
| --- | --- | --- | --- | --- |
| 01 | Image representation, vectors, matrices and digital images | [Task 1 reference PDF](lab-manuals/Manual01/Task_1_Reference.pdf) | — | Reference PDF |
| 02 | Digitization, histograms, noise and linear filtering | [Manual PDF](lab-manuals/Manual02/Computer_Vision_Lab_Manual_02.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual02/Muhammad_Zain-530_Task_02_CV.ipynb) | [Word report](lab-manuals/Manual02/Muhammad_Zain-530_Task_02_CV.docx) |
| 03 | Edge detection | [Manual PDF](lab-manuals/Manual03/Computer_Vision_Lab_Manual_03.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual03/Muhammad_Zain-530_Task_03_CV.ipynb) | [Word report](lab-manuals/Manual03/Muhammad_Zain-530_Task_03_CV.docx) |
| 04 | Image data, features, regression and classification | [Manual PDF](lab-manuals/Manual04/Computer_Vision_Lab_Manual_04.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual04/Muhammad_Zain-530_Task_04_CV.ipynb) | [Word report](lab-manuals/Manual04/Muhammad_Zain-530_Task_04_CV.docx) |
| 05 | Perceptrons, backpropagation, MNIST and regularization | [Manual PDF](lab-manuals/Manual05/Computer_Vision_Lab_Manual_05.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual05/Muhammad_Zain-530_Task_05_CV.ipynb) | [Word report](lab-manuals/Manual05/Muhammad_Zain-530_Task_05_CV.docx) |
| 06 | CNNs and transfer learning | [Manual PDF](lab-manuals/Manual06/Computer_Vision_Lab_Manual_06.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual06/Muhammad_Zain-530_Task_06_CV.ipynb) | [Word report](lab-manuals/Manual06/Muhammad_Zain-530_Task_06_CV.docx) |
| 07 | Autoencoders, VAEs and GANs | [Manual PDF](lab-manuals/Manual07/Computer_Vision_Lab_Manual_07.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual07/Muhammad_Zain-530_Task_07_CV.ipynb) | [Word report](lab-manuals/Manual07/Muhammad_Zain-530_Task_07_CV.docx) |
| 08 | Corners, HOG and tracking | [Manual PDF](lab-manuals/Manual08/Computer_Vision_Lab_Manual_08.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual08/Muhammad_Zain-530_Task_08_CV.ipynb) | [Word report](lab-manuals/Manual08/Muhammad_Zain-530_Task_08_CV.docx) |
| 09 | Object detection, IoU, NMS and detectors | [Manual PDF](lab-manuals/Manual09/Computer_Vision_Lab_Manual_09.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual09/Muhammad_Zain-530_Task_09_CV.ipynb) | [Word report](lab-manuals/Manual09/Muhammad_Zain-530_Task_09_CV.docx) |
| 10 | RNN, GRU, LSTM and sequence learning | [Manual PDF](lab-manuals/Manual10/Computer_Vision_Lab_Manual_10.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual10/Muhammad_Zain-530_Task_10_CV.ipynb) | [Word report](lab-manuals/Manual10/Muhammad_Zain-530_Task_10_CV.docx) |
| 11 | Thresholding, region growing, clustering and superpixels | [Manual PDF](lab-manuals/Manual11/Computer_Vision_Lab_Manual_11.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual11/Muhammad_Zain-530_Task_11_CV.ipynb) | [Word report](lab-manuals/Manual11/Muhammad_Zain-530_Task_11_CV.docx) |
| 12 | Segmentation, U-Net, RoI operations and Mask R-CNN | [Manual PDF](lab-manuals/Manual12/Computer_Vision_Lab_Manual_12.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual12/Muhammad_Zain-530_Task_12_CV.ipynb) | [Word report](lab-manuals/Manual12/Muhammad_Zain-530_Task_12_CV.docx) |
| 13 | Attention, Vision Transformers and fine-tuning | [Manual PDF](lab-manuals/Manual13/Computer_Vision_Lab_Manual_13.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual13/Muhammad_Zain-530_Task_13_CV.ipynb) | [Word report](lab-manuals/Manual13/Muhammad_Zain-530_Task_13_CV.docx) |
| 14 | Evaluation, model comparison and explainability | [Manual PDF](lab-manuals/Manual14/Computer_Vision_Lab_Manual_14.pdf) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/lab-manuals/Manual14/Muhammad_Zain-530_Task_14_CV.ipynb) | [Word report](lab-manuals/Manual14/Muhammad_Zain-530_Task_14_CV.docx) |

## Assignment index

| Assignment | Scope | Brief | Colab notebook | Word answer |
| --- | --- | --- | --- | --- |
| 01 | Image matrices, noise filtering and edge detection | [Brief transcription](assignments/Assignment01/Assignment_Brief_Transcription.txt) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/assignments/Assignment01/Muhammad_Zain-530_Assignment_01_CV.ipynb) | [Word answer](assignments/Assignment01/Muhammad_Zain-530_Assignment_01_CV.docx) |
| 02 | MNIST, CIFAR-10 and denoising autoencoders | [Brief transcription](assignments/Assignment02/Assignment_Brief_Transcription.txt) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/assignments/Assignment02/Muhammad_Zain-530_Assignment_02_CV.ipynb) | [Word answer](assignments/Assignment02/Muhammad_Zain-530_Assignment_02_CV.docx) |
| 03 | Harris/HOG, IoU/NMS and sequence models | [Brief transcription](assignments/Assignment03/Assignment_Brief_Transcription.txt) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/assignments/Assignment03/Muhammad_Zain-530_Assignment_03_CV.ipynb) | [Word answer](assignments/Assignment03/Muhammad_Zain-530_Assignment_03_CV.docx) |
| 04 | Segmentation, U-Net, ViT and Grad-CAM | [Brief transcription](assignments/Assignment04/Assignment_Brief_Transcription.txt) | [Open in Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/assignments/Assignment04/Muhammad_Zain-530_Assignment_04_CV.ipynb) | [Word answer](assignments/Assignment04/Muhammad_Zain-530_Assignment_04_CV.docx) |

The original assignment PDFs were not present in the workspace when these materials were packaged, so each assignment folder contains a text transcription of the brief. The solution notebooks and Word reports are included.

## Open Ended Lab

The OEL is a six-task smart image-classifier comparison using a five-class CIFAR-10 subset.

| Task | Requirement | Included solution |
| --- | --- | --- |
| 1 | Data preparation and OpenCV image processing | Balanced train/test subset, sample grid, class chart, grayscale, Gaussian blur and Canny views |
| 2 | HOG + SVM | HOG visualization, feature extraction, LinearSVC and measured test accuracy |
| 3 | Small CNN | Specified Conv2D/MaxPool architecture, Adam, five epochs and validation plots |
| 4 | VGG16 transfer learning | Frozen ImageNet base, classification head, three training epochs and plots |
| 5 | Evaluation and comparison | Accuracy, macro precision/recall/F1, training time, confusion matrix and error examples |
| 6 | Optimization and recommendation | Data augmentation, before/after comparison and a result-based recommendation |

- [Open the OEL notebook in Google Colab](https://colab.research.google.com/github/ZAINI-CODE/computer-vision-lab/blob/main/open-ended-lab/FA-23-BSCS-530_Muhammad_Zain_OEL.ipynb)
- [Download the OEL notebook](open-ended-lab/FA-23-BSCS-530_Muhammad_Zain_OEL.ipynb)
- [Detailed OEL solution report (PDF)](open-ended-lab/FA-23-BSCS-530_Muhammad_Zain_OEL_Report.pdf)
- [OEL solution notes and run guide](open-ended-lab/README.md)
- [Original OEL brief](open-ended-lab/Computer_Vision_OEL_mehmood_anwar.pdf)

The OEL notebook selects exactly 1,000 training and 200 test images per class for airplane, automobile, bird, cat and deer. CIFAR-10 is loaded by Keras, so no dataset upload is needed. Frozen VGG16 led the local Jupyter CPU run with 66.3% test accuracy and 0.6623 macro F1. The augmented CNN reached 62.2%, the original CNN reached 60.2%, and HOG + SVM reached 49.5%.

## Technology stack

| Layer | Tools | Role in this repository |
| --- | --- | --- |
| Notebook language | Python, Jupyter notebooks | Task code, explanations, plots and runnable Colab cells |
| Image processing | OpenCV, scikit-image | Filtering, edges, HOG and feature visualization |
| Classical machine learning | scikit-learn, SciPy | SVMs, preprocessing, evaluation and metrics |
| Deep learning | TensorFlow/Keras, PyTorch, torchvision | CNNs, autoencoders, transfer learning, segmentation and model demonstrations |
| Numerical and tabular work | NumPy, pandas | Arrays, dataset selection and result tables |
| Visualization | Matplotlib | Sample grids, class distributions, learning curves and evaluation plots |
| Execution | Google Colab, optional GPU runtime | Dataset download and accelerated model training |
| Reports | Microsoft Word format (.docx), Markdown | Submission reports, task explanations and repository documentation |

### OEL dependencies

The notebook checks for and installs missing packages including OpenCV, scikit-image and scikit-learn in its first setup cell. Google Colab supplies TensorFlow/Keras and downloads CIFAR-10 automatically. A GPU runtime is recommended for the CNN and VGG16 training cells.

## Repository layout

```text
computer-vision-lab/
├── README.md
├── requirements.txt
├── docs/images/
├── lab-manuals/
│   ├── Manual01/                  # Task 1 reference PDF
│   └── Manual02–Manual14/         # Source PDF, notebook and Word report
├── assignments/
│   └── Assignment01–Assignment04/ # Brief transcription, notebook and Word report
└── open-ended-lab/
    ├── outputs/
    ├── smart_image_classifier.py
    ├── FA-23-BSCS-530_Muhammad_Zain_OEL_Report.pdf
    ├── Computer_Vision_OEL_mehmood_anwar.pdf
    ├── FA-23-BSCS-530_Muhammad_Zain_OEL.ipynb
    └── README.md
```

## Outputs and reproducibility

The [executed OEL notebook](open-ended-lab/FA-23-BSCS-530_Muhammad_Zain_OEL.ipynb) includes the original CPU outputs. See the [task gallery](open-ended-lab/outputs/) and [numbered Python source](open-ended-lab/smart_image_classifier.py). The other lab reports retain their screenshot spaces.

The OEL fixes the random seed and samples the same train/test subset for the three baseline models. Neural-network training may still vary slightly by Colab runtime, framework version and GPU. VGG16 weights download from Keras on first use.

---
**Course:** Computer Vision Lab · **Course code:** CSE6508 · **Instructor:** Mehmood Anwar
