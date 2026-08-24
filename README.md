# 🩺 Breast Cancer Classification Using Neural Network

A Deep Learning project that uses a **Neural Network** to classify breast tumors as **Malignant** or **Benign** based on numerical features extracted from breast mass cell nuclei.

The project uses the **Breast Cancer Wisconsin (Diagnostic) Dataset** and implements the complete workflow from data preprocessing to model training, evaluation, and prediction.

---

## 📌 Project Overview

Breast cancer classification is a binary classification problem where the objective is to determine whether a tumor is:

* **0 → Malignant**
* **1 → Benign**

In this project, a simple Neural Network is trained using 30 numerical features describing characteristics of cell nuclei obtained from digitized fine-needle aspirate (FNA) images.

The dataset contains **569 samples and 30 predictive features**.

---

## 🎯 Objectives

* Load and explore the breast cancer dataset.
* Perform basic data preprocessing and analysis.
* Check for missing values.
* Separate input features and target labels.
* Split the dataset into training and testing sets.
* Standardize the input features.
* Build a Neural Network using TensorFlow/Keras.
* Train the model for classification.
* Evaluate the model on unseen test data.
* Visualize training/validation accuracy and loss.
* Build a simple predictive system for new input data.

---

## 📊 Dataset

The project uses the **Breast Cancer Wisconsin (Diagnostic) Dataset**.

### Dataset Statistics

| Property          | Value |
| ----------------- | ----: |
| Total Samples     |   569 |
| Input Features    |    30 |
| Target Classes    |     2 |
| Malignant Samples |   212 |
| Benign Samples    |   357 |
| Missing Values    |  None |

The dataset contains 30 numerical predictive attributes grouped into:

1. Mean features
2. Standard-error features
3. Worst/largest-value features

## The notebook confirms that all 569 records contain valid values and that there are no missing values.

## 🔍 Features

The 30 input features include measurements such as:

### Mean Features

* Mean Radius
* Mean Texture
* Mean Perimeter
* Mean Area
* Mean Smoothness
* Mean Compactness
* Mean Concavity
* Mean Concave Points
* Mean Symmetry
* Mean Fractal Dimension

### Standard Error Features

* Radius SE
* Texture SE
* Perimeter SE
* Area SE
* Smoothness SE
* Compactness SE
* Concavity SE
* Concave Points SE
* Symmetry SE
* Fractal Dimension SE

### Worst Features

* Worst Radius
* Worst Texture
* Worst Perimeter
* Worst Area
* Worst Smoothness
* Worst Compactness
* Worst Concavity
* Worst Concave Points
* Worst Symmetry
* Worst Fractal Dimension

The dataset description states that these features characterize the cell nuclei present in the digitized FNA image.

---

## 🗂️ Project Structure

```text
Breast-Cancer-Classification/
│
├── DL_Project_1_Breast_Cancer_Classification_with_NN.ipynb
├── data.csv
└── README.md
```

### Files

**`DL_Project_1_Breast_Cancer_Classification_with_NN.ipynb`**

Contains the complete implementation including:

* Data loading
* Data exploration
* Preprocessing
* Feature/target separation
* Train-test split
* Standardization
* Neural Network construction
* Model training
* Evaluation
* Prediction

**`data.csv`**

Contains the breast cancer dataset with an `id`, `diagnosis`, and the corresponding numerical tumor features.

---

## ⚙️ Technologies Used

* **Python**
* **NumPy**
* **Pandas**
* **Matplotlib**
* **Scikit-learn**
* **TensorFlow**
* **Keras**
* **Jupyter Notebook / Google Colab**

---

## 🔄 Workflow

```text
Dataset
   ↓
Data Collection
   ↓
Data Exploration
   ↓
Missing Value Check
   ↓
Feature & Target Separation
   ↓
Train-Test Split
   ↓
Feature Standardization
   ↓
Neural Network
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Prediction
```

---

## 🧹 Data Preprocessing

The dataset is first converted into a Pandas DataFrame and the target label is added.

The input features are separated from the target:

```python
X = data_frame.drop(columns='label', axis=1)
Y = data_frame['label']
```

The dataset is divided into:

* **80% training data**
* **20% testing data**

This results in:

```text
Training samples: 455
Testing samples: 114
```

The notebook uses `random_state=2` for the train-test split.

---

## 📏 Feature Standardization

Because the 30 features have significantly different numerical ranges, `StandardScaler` is used.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)
```

The scaler is fitted only on the training data and then applied to the test data.

---

## 🧠 Neural Network Architecture

The project uses a simple Sequential Neural Network:

```text
Input Layer
30 Features
    │
    ▼
Flatten
    │
    ▼
Dense Layer
20 Neurons
ReLU Activation
    │
    ▼
Output Layer
2 Neurons
Sigmoid Activation
    │
    ▼
Malignant / Benign
```

The architecture implemented in the notebook is:

```python
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(30,)),
    keras.layers.Dense(20, activation='relu'),
    keras.layers.Dense(2, activation='sigmoid')
])
```

The model is compiled using the **Adam optimizer** and **sparse categorical crossentropy** loss.

---

## 🏋️ Model Training

The model is trained for **10 epochs** with a validation split of **10%** of the training data.

```python
history = model.fit(
    X_train_std,
    Y_train,
    validation_split=0.1,
    epochs=10
)
```

The training accuracy increased from approximately **44.74% in Epoch 1** to **95.84% in Epoch 10**.

The final validation accuracy reported during training was approximately **95.65%**.

---

## 📈 Training Visualization

The notebook visualizes:

### Model Accuracy

Training and validation accuracy are plotted against the number of epochs.

```python
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')

plt.legend(
    ['training data', 'validation data'],
    loc='lower right'
)
```

### Model Loss

Training and validation loss are also visualized:

```python
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')

plt.legend(
    ['training data', 'validation data'],
    loc='upper right'
)
```

## These plots help observe how the model learns during training.

## 📊 Model Performance

The trained Neural Network was evaluated on the previously unseen test dataset.

### Test Results

```text
Test Loss     : 0.1693
Test Accuracy : 93.86%
```

The notebook reports a test accuracy of:

```text
0.9385964870452881
```

which corresponds to approximately:

### 🎯 **93.86% Test Accuracy**

The evaluation was performed on **114 test samples**.

---

## 🔮 Prediction System

The notebook also contains a simple predictive system.

A new data point containing the 30 required features is:

1. Converted into a NumPy array.
2. Reshaped into a single sample.
3. Standardized using the previously fitted scaler.
4. Passed to the trained Neural Network.
5. Converted from prediction probabilities into a class label.

Example:

```python
prediction = model.predict(input_data_std)

prediction_label = [np.argmax(prediction)]

if prediction_label[0] == 0:
    print("The tumor is Malignant")
else:
    print("The tumor is Benign")
```

The sample input used in the notebook produced:

```text
Prediction probabilities:
[[0.42537233 0.9805447]]

Predicted class:
[1]

Result:
The tumor is Benign
```

---

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <repository-name>
```

### 2. Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow jupyter
```

### 3. Start Jupyter Notebook

```bash
jupyter notebook
```

### 4. Open the Notebook

Open:

```text
DL_Project_1_Breast_Cancer_Classification_with_NN.ipynb
```

### 5. Run the Cells

Run the notebook cells sequentially from:

```text
Data Collection
        ↓
Data Preprocessing
        ↓
Train-Test Split
        ↓
Standardization
        ↓
Neural Network
        ↓
Training
        ↓
Evaluation
        ↓
Prediction
```

---

## 📌 Important Note About the CSV

The supplied `data.csv` contains columns named:

```text
id
diagnosis
radius_mean
texture_mean
perimeter_mean
...
fractal_dimension_worst
```

where the diagnosis values are represented as **M** and **B**.

However, the notebook itself loads the equivalent Breast Cancer Wisconsin dataset through:

```python
sklearn.datasets.load_breast_cancer()
```

and creates its own `label` column.
Therefore, the current notebook does **not directly load `data.csv`**; it uses the dataset provided by Scikit-learn.

---

## ⚠️ Disclaimer

This project is intended for **educational and research purposes only**.

The model should not be used as a standalone medical diagnostic system. Predictions from a machine-learning model must not replace professional medical examination, clinical testing, or advice from qualified healthcare professionals.

---

## 🔮 Future Improvements

Possible improvements include:

* Add confusion matrix visualization.
* Calculate precision, recall, F1-score, and ROC-AUC.
* Compare the Neural Network with Logistic Regression, SVM, Random Forest, and other classifiers.
* Perform hyperparameter tuning.
* Add dropout and regularization.
* Use cross-validation.
* Build a web interface for predictions.
* Save the trained model using Keras.
* Create an API using FastAPI or Flask.
* Deploy the model as a web application.

---

## 👨‍💻 Project Information

**Project:** Breast Cancer Classification with Neural Network
**Domain:** Deep Learning / Machine Learning
**Task:** Binary Classification
**Model:** Artificial Neural Network
**Framework:** TensorFlow / Keras
**Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset
**Test Accuracy:** **93.86%**

---

## 📚 References

* Breast Cancer Wisconsin (Diagnostic) Dataset
* Scikit-learn breast cancer dataset
* TensorFlow / Keras Neural Network implementation

