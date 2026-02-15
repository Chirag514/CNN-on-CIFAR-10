# ResNet Grad-CAM Failure Analysis (CIFAR-10)

This repository implements a custom ResNet model for CIFAR-10 classification and performs high-confidence failure analysis using Grad-CAM visualizations.

The objective is to analyze why the model makes confident misclassifications by visualizing important regions influencing its predictions.

---

## Repository Structure

```
.
├── main.ipynb      # Main notebook (training + evaluation + Grad-CAM)
├── resnet.py           # ResNet model definition
├── residual.py         # Residual block implementation
└── README.md
```

---

## Requirements

Install required packages:

```bash
pip install torch torchvision matplotlib numpy
```

CUDA is optional but recommended.

---

## How to Run

1. Open a terminal in the project directory.
2. Launch Jupyter Notebook:

```bash
jupyter notebook
```

3. Open `main.ipynb`.
4. Run all cells sequentially using:

```
Kernel → Restart & Run All
```

---

## Reproducing the Reported Results

Running all notebook cells will:

1. Load the CIFAR-10 dataset using Pytorch.
2. Load and Train the custom ResNet model.
3. Evaluate on the test dataset.
4. Collect misclassified samples.
5. Select failure cases.
6. Generate Grad-CAM visualizations using the final convolutional layer.

The final output displays:
- Input image 
- Ground-truth label
- Predicted label
- Confidence score
- Dataset index
- Grad-CAM visualization

To reproduce results exactly:
- Run all cells in order.
- Do not change the seed value.
- Do not modify hyperparameters.

---

## Notes

- Grad-CAM is computed from the final convolutional layer of ResNet.

---
