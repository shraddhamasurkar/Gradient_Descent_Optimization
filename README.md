# Gradient Descent Optimization

An interactive NumPy demonstration of three gradient descent variants used to train a two-feature logistic regression classifier.

The notebook generates two Gaussian-distributed classes, trains a logistic regression model with each optimization method, and animates how the decision boundary evolves during training.

![Gradient Descent Comparison](logistic_regression_gd.gif)

## Notebook

Open `GradientDescentCoding.ipynb` locally with Jupyter Notebook or JupyterLab, or launch it in Google Colab:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shraddhamasurkar/Gradient_Descent_Optimization/blob/main/GradientDescentCoding.ipynb)

## Optimization Methods

| Method | Update behavior | Default settings |
| --- | --- | --- |
| Batch gradient descent | Computes the gradient from all 200 training samples in each epoch | Learning rate `0.1`, 80 epochs |
| Mini-batch gradient descent | Computes the gradient from a random sample of 32 training points in each epoch | Learning rate `0.1`, 32-sample batch, 100 epochs |
| Stochastic gradient descent (SGD) | Updates the model from one randomly selected training point at a time | Learning rate `0.05`, 100 epochs |

All methods initialize the weight vector and bias to zero, use a sigmoid activation, and minimize binary cross-entropy during optimization. The resulting animation plots the learned decision boundary alongside the data.

## Requirements

- Python 3
- NumPy
- Matplotlib
- IPython

## Run Locally

```bash
python -m pip install numpy matplotlib ipython jupyter
jupyter notebook GradientDescentCoding.ipynb
```
