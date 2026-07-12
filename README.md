# Deep-learning-project
A python deep learning project (MLP / CNN)

# Air Quality Classification using Deep Learning

## About the project

This project was completed as part of my Deep Learning course. The goal was to compare different deep learning models to classify air quality using the Beijing PM2.5 dataset.

Instead of trying only one model, I wanted to see how different neural network architectures behave on the same data and understand their strengths and limitations.

---

## Dataset

The project uses the **Beijing PM2.5 Air Quality Dataset**, which contains hourly air quality and weather information collected over several years.

The dataset includes:

- 43,824 observations
- 13 features
- PM2.5 concentration
- Temperature
- Pressure
- Dew Point
- Wind Direction
- Wind Speed
- Rain and Snow information

To simplify the problem, the PM2.5 values were converted into two classes:

- Safe
- Dangerous

---

## What I did

The project follows the typical workflow of a machine learning/deep learning project.

### 1. Exploratory Data Analysis (EDA)

Before building any model, I explored the dataset to better understand it.

Some of the analysis includes:

- checking missing values
- studying PM2.5 over time
- monthly pollution analysis
- hourly pollution analysis
- correlation between variables

This step helped me understand the data before moving to preprocessing.

---

### 2. Data preprocessing

Several preprocessing steps were necessary before training the models.

- removed missing values
- removed unnecessary columns
- encoded categorical variables using One-Hot Encoding
- normalized numerical features
- split the dataset into training, validation and testing sets while keeping the chronological order

Since the dataset was imbalanced, I also used **class weights** during training.

---

### 3. Models

I trained and compared several deep learning models:

- Perceptron
- Perceptron with Class Weights
- Multi-Layer Perceptron (MLP)
- MLP with Dropout
- 1D Convolutional Neural Network (CNN)

Each model was evaluated using the same metrics.

---

## Evaluation

The models were compared using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

| Model | Accuracy | F1-score |
|--------|----------|----------|
| Perceptron | 43% | 0.21 |
| Perceptron + Class Weights | 84% | 0.60 |
| MLP | 89% | 0.66 |
| MLP + Dropout | **90%** | **0.68** |
| CNN 1D | 40% | 0.32 |

---

## Main observations

The simple Perceptron was not able to classify the data very well, mostly because of the class imbalance.

Adding class weights made a big difference and improved the results much more than I expected.

The MLP models gave the best overall performance. Adding Dropout also helped reduce overfitting and slightly improved the final results.

I also tested a 1D CNN. Even though it detected many positive samples, it produced too many false positives. From these experiments, it seems that CNNs are not the best choice for this kind of tabular dataset.

---

## Tools

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras


---


Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

Then open the notebook and run the cells from top to bottom.

---

## Final note

This project helped me understand the complete workflow of a deep learning classification problem, from exploring the data to comparing different neural network models. It also showed me that using a more complex model does not always guarantee better results, and that preprocessing and handling class imbalance can have a big impact on performance.
