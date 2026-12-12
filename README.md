<p align="center">
  <img src="docs/assets/social-preview.png" alt="handson-ml3-notes — Hands-On Machine Learning (3rd Edition) study notes" width="100%" />
</p>

<h1 align="center">handson-ml3-notes</h1>

<p align="center">
  <strong>Chapter-by-chapter study notes, runnable notebooks, figures, and validation tooling for <em>Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow</em> (3rd Edition).</strong>
</p>

<p align="center">
  <a href="https://github.com/alirezatheh/handson-ml3-notes/actions/workflows/ci.yml"><img src="https://github.com/alirezatheh/handson-ml3-notes/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/notebooks-20_chapters-f59e0b" alt="20 notebooks" />
  <img src="https://img.shields.io/badge/cells-1%2C497_notes_%2B_1%2C867_code-a78bfa" alt="3,364 cells" />
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-3776ab?logo=python&logoColor=white" alt="Python 3.11-3.14" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License" /></a>
</p>

Complete annotated Jupyter notebooks covering the Preface and all 19 chapters of Aurélien Géron's [*Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd Edition)](https://homl.info/er3) — combining distilled intuition, equations, 109 local diagrams, and executed end-to-end Scikit-Learn, Keras, and TensorFlow code cells, backed by automated notebook integrity checks.

---

## Table of Contents

### Front Matter
| #  | Notebook                              | Open in Colab                                                                                                                                                                     | Cells (Notes / Code) | Highlights                               |
|:--:|:--------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------:|:--------------------:|:-----------------------------------------|
| 00 | [Preface](notebooks/00_preface.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/00_preface.ipynb) | 2 / 0                | Book structure, roadmap, and conventions |

### Part I — the Fundamentals of Machine Learning
| #  | Chapter                                                                                         | Open in Colab                                                                                                                                                                                                  | Cells (Notes / Code) | Key Topics                                                                                          |
|:--:|:------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------:|:--------------------:|:----------------------------------------------------------------------------------------------------|
| 01 | [The Machine Learning Landscape](notebooks/01_the_machine_learning_landscape.ipynb)             | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/01_the_machine_learning_landscape.ipynb)       | 31 / 2               | Supervised/unsupervised taxonomy, batch vs online, generalization & bias/variance                   |
| 02 | [End-to-End Machine Learning Project](notebooks/02_end_to_end_machine_learning_project.ipynb)   | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/02_end_to_end_machine_learning_project.ipynb)  | 133 / 154            | Stratified sampling, EDA, custom transformers, `ColumnTransformer`, grid/random search              |
| 03 | [Classification](notebooks/03_classification.ipynb)                                             | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/03_classification.ipynb)                       | 92 / 136             | MNIST, confusion matrices, precision/recall trade-off, ROC/AUC, multiclass & multilabel             |
| 04 | [Training Models](notebooks/04_training_models.ipynb)                                           | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/04_training_models.ipynb)                      | 63 / 62              | Normal equation, SVD, batch/SGD/mini-batch GD, Ridge/Lasso/ElasticNet, Softmax                      |
| 05 | [Support Vector Machines](notebooks/05_support_vector_machines.ipynb)                           | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/05_support_vector_machines.ipynb)              | 48 / 48              | Large-margin classification, kernel trick, polynomial & RBF kernels, SVR, dual problem              |
| 06 | [Decision Trees](notebooks/06_decision_trees.ipynb)                                             | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/06_decision_trees.ipynb)                       | 39 / 49              | CART training, Gini impurity vs entropy, regularization, regression trees, sensitivity              |
| 07 | [Ensemble Learning and Random Forests](notebooks/07_ensemble_learning_and_random_forests.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/07_ensemble_learning_and_random_forests.ipynb) | 51 / 63              | Voting, bagging/pasting, OOB evaluation, Random Forests, AdaBoost, Gradient Boosting, stacking      |
| 08 | [Dimensionality Reduction](notebooks/08_dimensionality_reduction.ipynb)                         | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/08_dimensionality_reduction.ipynb)             | 62 / 64              | Curse of dimensionality, PCA, randomized/incremental PCA, random projection, LLE & t-SNE            |
| 09 | [Unsupervised Learning Techniques](notebooks/09_unsupervised_learning_techniques.ipynb)         | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/09_unsupervised_learning_techniques.ipynb)     | 84 / 105             | K-Means, image segmentation, semi-supervised learning, DBSCAN, Gaussian Mixtures, anomaly detection |

### Part II — Neural Networks and Deep Learning
| #  | Chapter                                                                                                                                | Open in Colab                                                                                                                                                                                                                     | Cells (Notes / Code) | Key Topics                                                                                                  |
|:--:|:---------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------:|:--------------------:|:------------------------------------------------------------------------------------------------------------|
| 10 | [Introduction to Artificial Neural Networks with Keras](notebooks/10_introduction_to_artificial_neural_networks_with_keras.ipynb)      | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/10_introduction_to_artificial_neural_networks_with_keras.ipynb)   | 89 / 119             | Perceptrons, MLPs, Sequential/Functional/Subclassing APIs, callbacks, TensorBoard, KerasTuner               |
| 11 | [Training Deep Neural Networks](notebooks/11_training_deep_neural_networks.ipynb)                                                      | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/11_training_deep_neural_networks.ipynb)                           | 101 / 116            | Vanishing/exploding gradients, BatchNorm, transfer learning, optimizers, LR schedules, Dropout & MC Dropout |
| 12 | [Custom Models and Training with TensorFlow](notebooks/12_custom_models_and_training_with_tensorflow.ipynb)                            | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/12_custom_models_and_training_with_tensorflow.ipynb)              | 122 / 246            | Tensors, autodiff (`GradientTape`), custom losses/layers/metrics/loops, `@tf.function` & graphs             |
| 13 | [Loading and Preprocessing Data with TensorFlow](notebooks/13_loading_and_preprocessing_data_with_tensorflow.ipynb)                    | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/13_loading_and_preprocessing_data_with_tensorflow.ipynb)          | 99 / 143             | `tf.data` pipelines, TFRecords, protobufs, Keras preprocessing layers, TFDS                                 |
| 14 | [Deep Computer Vision Using Convolutional Neural Networks](notebooks/14_deep_computer_vision_using_conolutional_neural_networks.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/14_deep_computer_vision_using_conolutional_neural_networks.ipynb) | 64 / 56              | Convolutions, pooling, ResNet/Xception/SENet, transfer learning, localization, detection, segmentation      |
| 15 | [Processing Sequences Using RNNs and CNNs](notebooks/15_processing_sequences_using_rnns_and_cnns.ipynb)                                | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/15_processing_sequences_using_rnns_and_cnns.ipynb)                | 78 / 114             | Time-series forecasting, ARMA/SARIMA, deep RNNs, LayerNorm, LSTM, GRU, 1D-CNN & WaveNet                     |
| 16 | [Natural Language Processing with RNNs and Attention](notebooks/16_natural_language_processing_with_rnns_and_attention.ipynb)          | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/16_natural_language_processing_with_rnns_and_attention.ipynb)     | 102 / 135            | Char-RNN, sentiment analysis, encoder-decoder NMT, attention, Transformers, Hugging Face                    |
| 17 | [Autoencoders, GANs, and Diffusion Models](notebooks/17_autoencoders_gans_and_diffusion_models.ipynb)                                  | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/17_autoencoders_gans_and_diffusion_models.ipynb)                  | 59 / 73              | Stacked/convolutional/denoising/sparse/variational autoencoders, DCGAN, DDPM diffusion                      |
| 18 | [Reinforcement Learning](notebooks/18_reinforcement_learning.ipynb)                                                                    | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/18_reinforcement_learning.ipynb)                                  | 77 / 81              | Gymnasium, policy gradients (REINFORCE), MDPs, Q-Learning, DQN, Double/Dueling DQN                          |
| 19 | [Training and Deploying TensorFlow Models at Scale](notebooks/19_training_and_deploying_tensorflow_models_at_scale.ipynb)              | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alirezatheh/handson-ml3-notes/blob/main/notebooks/19_training_and_deploying_tensorflow_models_at_scale.ipynb)       | 101 / 101            | SavedModel, TF Serving, Vertex AI, TFLite, TensorFlow.js, multi-GPU & distributed training                  |

---

## Quick Start

### Open in Google Colab
Click any **Open in Colab** badge in the table above to launch that chapter immediately with zero local setup (recommended for GPU-accelerated Part II chapters).

### Run Locally
Clone the repository and install the notebook toolkit or full notebook dependencies:

```bash
git clone https://github.com/alirezatheh/handson-ml3-notes.git
cd handson-ml3-notes
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
```

To execute the Scikit-Learn, Keras, and TensorFlow notebooks locally, install the `notebooks` extra in a TensorFlow-compatible Python environment:

```bash
.venv/bin/python -m pip install -e ".[notebooks]"
```

---

## Notebook Tooling (`homl-tools`)
The repository includes a typed utility package under `src/handson_ml3_notes/` exposed via the `homl-tools` CLI (and the backwards-compatible `utils/sort_execution_counts.py` wrapper):

```bash
# Validate JSON structure, nbformat metadata, and every local image link across all 20 notebooks
.venv/bin/homl-tools validate notebooks

# Print chapter-by-chapter cell counts and summary totals
.venv/bin/homl-tools stats notebooks

# Re-number code cell and output execution counts sequentially (use --check for dry-run verification)
.venv/bin/homl-tools sort-counts notebooks/01_the_machine_learning_landscape.ipynb --check
```

---

## Repository Structure
```text
handson-ml3-notes/
├── notebooks/                   # 20 chapter notebooks (Preface + Chapters 1–19)
├── images/                      # 109 local diagrams referenced by the notebooks
├── src/handson_ml3_notes/       # Typed notebook validation, stats, and sorting toolkit
├── utils/                       # Backwards-compatible sort_execution_counts.py wrapper
├── tests/                       # Unit and full-repository notebook integrity tests (100% coverage)
└── docs/assets/                 # Social preview banner
```

---

## Attribution & License
These study notes follow *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Edition* by Aurélien Géron (O'Reilly Media). See [LICENSE](LICENSE) for repository licensing terms.
