# Artificial Neural Networks

A hands-on introduction to artificial neural networks with TensorFlow and Keras. Over three days of exercises you progress from dense networks to convolutional networks and transfer learning, with an optional bonus that builds a network from scratch.

## Learning Objectives

By the end of this repository, you should be able to:

- Build and train dense neural networks for regression and classification with TensorFlow and Keras.
- Diagnose over- and underfitting and apply regularisation, dropout, and early stopping to address it.
- Save and reload trained Keras models for reuse.
- Implement a convolutional neural network for image classification.
- Apply transfer learning to adapt a pretrained network to a new task.
- Implement a dense network and its back-propagation from scratch with NumPy.

## Learning Path

The notebooks are grouped by day and build on each other in order:


### Day 1 - Dense Neural Networks

Implement dense neural networks for regression and classification. The course uses TensorFlow and Keras throughout.

| File | Description |
|---|---|
| [**01 - Regression with TensorFlow and Keras**](day_1/01_regression_tensorflow_keras.ipynb) | Build a dense network to predict a continuous target. |
| [**02 - Classification with TensorFlow and Keras**](day_1/02_classification_tensorflow_keras.ipynb) | Build a dense network for a classification problem. |

### Day 2 - Regularisation and Model Persistence

Diagnose over- and underfitting, then save and reload trained models.

| File | Description |
|---|---|
| [**03 - Over- and Underfitting**](day_2/03_overfit_underfit.ipynb) | Compare model capacities and apply regularisation and dropout. |
| [**04 - Save and Load Models**](day_2/04_load_saved_models.ipynb) | Persist and reload a trained Keras model (optional). |

### Day 3 - Convolutions and Transfer Learning

Move from dense to convolutional networks, then reuse a pretrained network on a new task.

| File | Description |
|---|---|
| [**05 - CNN with Keras**](day_3/cnn/cnn_keras.ipynb) | Build a convolutional neural network for image classification. |
| [**06 - Pretrained Networks and Transfer Learning**](day_3/pretrained_transfer_learning/pretrained_networks-transfer_learning.ipynb) | Adapt a pretrained VGG16 network to classify new images. |

### Bonus

Optional deep-dive once you finish the other days. You rarely build a network from scratch in practice, but doing it once makes training far easier to understand.

| File | Description |
|---|---|
| [**00 - DNN from Scratch**](bonus/00_dnn_from_scratch.ipynb) | Implement a dense network and its back-propagation with NumPy. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**Solutions**](solutions/) | Reference solutions. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file. |

## My work

All seven notebooks are worked through and saved with their outputs (run on 2026-11-27 on a Windows PC, CPU only, TensorFlow 2.21). Exercise answers sit in the notebooks themselves, right under each exercise. The `solutions/` folder is untouched.

Honest note: this pass was delegated to Claude (an AI assistant) on 2026-11-27. My own review of it is still pending.

| Notebook | What was done | Result of this run |
|---|---|---|
| `day_1/01_regression_tensorflow_keras` | Walk-through executed, my notes added at the end | Deep network: 1.70 MPG average miss on the test cars (one neuron with all inputs: 2.49) |
| `day_1/02_classification_tensorflow_keras` | Both exercises: loss curve with discussion, ten model variants | Lesson model catches 70 % of failing cars (test recall 0.70); a wider model 0.715 |
| `day_2/03_overfit_underfit` | Executed with the full 2,000 epochs, result texts rewritten for this run, early stopping and a summary table added | L2 is best (test MSE 8.04); the plain large network overfits (12.76) |
| `day_2/04_load_saved_models` | Exercise solved | The scaler differs: MSE 102.32 with the wrong one, 12.76 with the right one |
| `day_3/cnn/cnn_keras` | Convolution and pooling by hand, kernel questions answered, 13 variants, a best model | Lesson model 97.49 % on the test digits, my best model 98.88 % |
| `day_3/pretrained_transfer_learning/...` | The "cleaver" question, ResNet50 base, a small CNN from scratch | 6 validation photos only: all three models within noise (details in the notebook) |
| `bonus/00_dnn_from_scratch` | Every function written, gradient checked, tuning, learning rates, other datasets | Our NumPy network: 100 % on the moons test set (logistic regression: 88.7 %) |

Small changes to the template, each marked with a comment in its cell:

- Shell commands that only exist on Mac and Linux (`!rm -rf`, `!mkdir -p`, `!ls`, `!unzip`) are replaced by Python lines that work everywhere.
- Notebook 01: the model builder gets the input size (otherwise Keras 3 prints "0 (unbuilt)" in the summary), and the DNN horsepower model is scored on the test data like all the others (the template scored it on the training data).
- Notebook 02 and the CNN notebook get a working seed (`tf.keras.utils.set_random_seed`), and long training logs print one line per epoch.
- Not done: the optional Kaggle dataset in the transfer-learning exercise (needs a Kaggle account).

To run everything again: follow the setup below, then run notebook 01 before anything that loads its model, and notebook 03 before 04. Notebook 03 trains seven networks for up to 2,000 epochs and took about 40 minutes here; every other notebook takes 1 to 8 minutes. The notebooks write models and logs next to themselves (`day_1/dnn_model.keras`, `day_2/saved_model/`, `day_3/pretrained_transfer_learning/models/`); these are git-ignored. `day_2/training_history_03.csv` keeps the training curves of notebook 03.

A visual step-by-step guide to this repo (PDF, for beginners): `W11 Neural Networks (ds-artificial-neural-networks).pdf` in my "PDF Tutor Guides" folder.

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd my-ann-project`.

### 1. Create the Repository from the Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

This installs all dependencies and creates a virtual environment in (`.venv/`).

```bash
cd <repo-name>
uv sync
```

---

### 5. Unzip the Data

The datasets are bundled as zip archives that extract into git-ignored `data/` folders. There are two, in different locations. These commands use the environment from `uv sync`:

The tabular datasets used in the Day 1 and Day 2 notebooks (`boston.csv`, `titanic.csv`, `vehicle_emissions.csv`):

```bash
uv run python -c "import zipfile; zipfile.ZipFile('data.zip').extractall()"
```

The image dataset used by the transfer-learning notebook:

```bash
uv run python -c "import zipfile; zipfile.ZipFile('day_3/pretrained_transfer_learning/data.zip').extractall('day_3/pretrained_transfer_learning')"
```

---

### 6. Open the Notebooks

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Then open a notebook and select the Python environment created by `uv sync` as the kernel.

## References & Further Reading

- [**Keras: The high-level API for TensorFlow**](https://www.tensorflow.org/guide/keras): Official guide to building models with Keras.
- [**Overfit and Underfit**](https://www.tensorflow.org/tutorials/keras/overfit_and_underfit): TensorFlow tutorial on diagnosing and controlling model fit.
- [**Transfer Learning and Fine-tuning**](https://keras.io/guides/transfer_learning/): Keras guide to reusing pretrained networks.
- [**Get Started with TensorBoard**](https://www.tensorflow.org/tensorboard/get_started): Visualise training metrics and model graphs.
- [**A Neural Network Playground**](https://playground.tensorflow.org/): Tinker with a small neural network in your browser to build intuition.
