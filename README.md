# Red Wine Quality Prediction

This project uses a machine learning model to predict the quality of red wine based on its physicochemical properties. The model is trained on the "Red Wine Quality" dataset and uses a Random Forest Classifier to distinguish between 'good' and 'not good' quality wines.

## 📝 Overview

The script performs the following steps:

1.  **Loads** the red wine quality dataset.
2.  **Preprocesses** the data by converting the multi-class 'quality' target variable into a binary classification problem (1 for good quality, 0 for not good).
3.  **Splits** the dataset into training and testing sets.
4.  **Trains** a `RandomForestClassifier` model on the training data.
5.  **Evaluates** the model's performance on the test data using the accuracy score.
6.  **Saves** the trained model to a file (`wine_quality_model.pkl`) using `joblib` for future use.

The commented-out sections of the code include data exploration and visualization using `seaborn` and `matplotlib` to understand feature correlations and distributions.

-----

## 💾 Dataset

The project uses the **Red Wine Quality** dataset, which can be found as `winequality-red.csv`.

The dataset contains the following features:

  * `fixed acidity`
  * `volatile acidity`
  * `citric acid`
  * `residual sugar`
  * `chlorides`
  * `free sulfur dioxide`
  * `total sulfur dioxide`
  * `density`
  * `pH`
  * `sulphates`
  * `alcohol`

The target variable is `quality` (score between 0 and 10). For this project, it has been binarized:

  * **Good Quality (1):** if the quality score is 7 or higher.
  * **Not Good Quality (0):** if the quality score is less than 7.

-----

## 🛠️ Requirements

To run this project, you'll need Python and the following libraries:

  * pandas
  * numpy
  * scikit-learn
  * matplotlib
  * seaborn
  * joblib

-----

## ⚙️ Installation

1.  **Clone the repository:**

    ```bash
    git clone https://your-repository-url.git
    cd your-repository-directory
    ```

2.  **Create a `requirements.txt` file** with the following content:

    ```
    pandas
    numpy
    scikit-learn
    matplotlib
    seaborn
    joblib
    ```

3.  **Install the dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

-----

## 🚀 Usage

To train the model and save it, simply run the Python script from your terminal:

```bash
python your_script_name.py
```

Upon execution, the script will print the model's accuracy on the test data and create a file named `wine_quality_model.pkl` in the same directory.

Example output:

```
Accuracy: 0.925
```

-----

## 📂 File Structure

```
.
├── winequality-red.csv         # The dataset file
├── your_script_name.py         # The main Python script for training
└── wine_quality_model.pkl      # The saved (serialized) model object
```

-----

## 🤖 Model Details

  * **Algorithm:** `RandomForestClassifier` from `sklearn.ensemble`.
  * **Features:** All columns from the dataset except 'quality'.
  * **Target:** Binary 'quality' column (`1` if original quality ≥ 7, else `0`).
  * **Evaluation Metric:** `accuracy_score`.
  * **Data Split:** 80% for training and 20% for testing.