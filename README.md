
# Machine Learning Assignment 2
## Comparative Analysis of Classification Models

**Programme:** M.Tech Artificial Intelligence and Machine Learning
**Course:** Machine Learning
**Assignment:** Classification Models

---

## 1. Problem Statement

The objective of this project is to implement and evaluate multiple
machine learning classification algorithms on a common dataset.

The project uses the UCI Adult Census Income dataset to predict
whether an individual's income exceeds $50,000 based on demographic
and employment-related attributes.

Five classification algorithms are implemented and evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest Classifier

The models are evaluated using Accuracy, AUC, Precision, Recall,
F1 Score and Matthews Correlation Coefficient (MCC).

---

## 2. Dataset Description

**Dataset:** Adult Census Income Dataset

**Source:** UCI Machine Learning Repository

**Dataset URL:**
https://archive.ics.uci.edu/dataset/2/adult

The dataset contains demographic and employment-related information
used to predict an individual's income category.

### Dataset Statistics

| Parameter | Value |
|---|---:|
| Original records | 48,842 |
| Records after duplicate removal | 48,790 |
| Input features | 14 |
| Target variable | income |
| Classification type | Binary |
| Training records | 39,032 |
| Testing records | 9,758 |

### Target Variable

The target variable is `income`.

| Category | Encoded Value |
|---|---:|
| <=50K | 0 |
| >50K | 1 |

### Feature Types

The dataset contains 6 numerical features and 8 categorical features.

**Numerical features:**
- age
- fnlwgt
- education-num
- capital-gain
- capital-loss
- hours-per-week

**Categorical features:**
- workclass
- education
- marital-status
- occupation
- relationship
- race
- sex
- native-country

### Class Distribution

After duplicate removal:

| Income Category | Records | Percentage |
|---|---:|---:|
| <=50K | 37,109 | 76.06% |
| >50K | 11,681 | 23.94% |

The dataset exhibits class imbalance because the <=50K category
represents approximately 76% of the observations.

Therefore, multiple evaluation metrics are considered rather
than relying solely on classification accuracy.

---

## 3. GitHub Repository Link

**Repository URL:** [https://github.com/2026CT05183/ML-Assignment-2-Classification]

The repository contains the complete source notebook, saved
classification pipelines, test dataset, evaluation results,
visualizations and dependency information.

---

## 4. Data Preprocessing

The following preprocessing operations were performed:

### 4.1 Duplicate Removal

A total of 52 duplicate records were identified and removed.

The final dataset contains 48,790 records.

### 4.2 Missing Value Handling

Missing values were identified in three categorical features.

| Feature | Missing Values |
|---|---:|
| workclass | 2,795 |
| occupation | 2,805 |
| native-country | 856 |
| Total | 6,456 |

Missing categorical values were replaced with the category
"Unknown" using SimpleImputer.

Numerical features were configured to use median imputation.

### 4.3 Categorical Encoding

OneHotEncoder was applied to categorical features.

The configuration used was:

- handle_unknown = ignore
- Dense numerical output

### 4.4 Feature Scaling

StandardScaler was applied to numerical features.

This is particularly important for algorithms such as
Logistic Regression and KNN.

### 4.5 Train-Test Split

The dataset was divided using an 80:20 train-test split.

| Dataset | Records |
|---|---:|
| Training | 39,032 |
| Testing | 9,758 |

Stratification was applied to preserve the class distribution.

The random seed was fixed at 42 for reproducibility.

### 4.6 Prevention of Data Leakage

Scikit-learn Pipeline and ColumnTransformer were used to
combine preprocessing and model training.

Imputation, encoding and scaling parameters were learned
from training data only.

The same fitted transformations were applied to the
testing data without refitting.

---

## 5. Machine Learning Models Used

All five classifiers were trained and evaluated on the same
training and testing datasets.

### 5.1 Logistic Regression

Configuration:
- Maximum iterations: 2000
- Solver: lbfgs
- Random state: 42

### 5.2 Decision Tree Classifier

Configuration:
- Minimum samples per leaf: 2
- Random state: 42

### 5.3 K-Nearest Neighbors

Configuration:
- Number of neighbors: 5
- Weights: uniform
- Distance metric: Minkowski
- Power parameter: 2

### 5.4 Gaussian Naive Bayes

Configuration:
- Variance smoothing: 1e-9

### 5.5 Random Forest Classifier

Configuration:
- Number of estimators: 200
- Maximum features: sqrt
- Minimum samples per leaf: 2
- Random state: 42

---

## 6. Model Evaluation and Comparison

All models were evaluated using six metrics.

### Evaluation Metrics

- Accuracy: Measures the proportion of correct predictions.
- AUC: Measures the ability to distinguish between the two classes.
- Precision: Measures the correctness of positive predictions.
- Recall: Measures the proportion of actual positive cases identified.
- F1 Score: Harmonic mean of Precision and Recall.
- MCC: Measures the correlation between actual and predicted classifications.

### Comparative Performance Table

| Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8556 | 0.9098 | 0.7368 | 0.6173 | 0.6718 | 0.5839 |
| Decision Tree | 0.8317 | 0.7867 | 0.6662 | 0.5955 | 0.6288 | 0.5219 |
| K-Nearest Neighbors | 0.8372 | 0.8670 | 0.6788 | 0.6070 | 0.6409 | 0.5374 |
| Gaussian Naive Bayes | 0.6046 | 0.8185 | 0.3707 | 0.9341 | 0.5308 | 0.3794 |
| Random Forest | 0.8679 | 0.9213 | 0.7739 | 0.6331 | 0.6965 | 0.6182 |

---

## 7. Graphical Representation

### 7.1 Model Performance Comparison

![Model Performance Comparison](results/model_performance_comparison.png)

This visualization compares all six evaluation metrics
across the five implemented classification algorithms.

### 7.2 Performance Heatmap

![Performance Heatmap](results/model_performance_heatmap.png)

The heatmap provides a consolidated comparison of
classification performance.

### 7.3 Confusion Matrices

![Confusion Matrices](results/confusion_matrices.png)

The confusion matrices illustrate the true positive,
true negative, false positive and false negative predictions
for each classifier.

### 7.4 ROC Curve Comparison

![ROC Curves](results/roc_curve_comparison.png)

The ROC curves compare the discrimination ability of
the five classifiers at different classification thresholds.

---

## 8. Confusion Matrix Results

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 6,907 | 515 | 894 | 1,442 |
| Decision Tree | 6,725 | 697 | 945 | 1,391 |
| K-Nearest Neighbors | 6,751 | 671 | 918 | 1,418 |
| Gaussian Naive Bayes | 3,718 | 3,704 | 154 | 2,182 |
| Random Forest | 6,990 | 432 | 857 | 1,479 |

---

## 9. Observations on Model Performance

### Logistic Regression

Logistic Regression achieved 85.56% accuracy and an AUC
of 0.9098. It demonstrated strong classification performance
and provided a competitive baseline.

### Decision Tree

Decision Tree achieved 83.17% accuracy and an AUC of 0.7867.
It performed reasonably well but demonstrated comparatively
weaker class discrimination than the other models.

### K-Nearest Neighbors

KNN achieved 83.72% accuracy and an AUC of 0.8670.
It demonstrated moderate classification performance
but did not outperform Logistic Regression or Random Forest.

### Gaussian Naive Bayes

Gaussian Naive Bayes achieved the highest recall of 93.41%.
However, its precision was 37.07%, indicating a high number
of false positive predictions.

It identified most actual higher-income observations but
was less reliable when predicting the higher-income category.

### Random Forest

Random Forest achieved the highest accuracy, AUC, precision,
F1 Score and MCC among the five classifiers.

It also produced the lowest false positive and false negative
counts in the confusion matrix comparison.

It demonstrated the strongest overall baseline performance.

---

## 10. Overall Winner

**Random Forest Classifier**

Random Forest was selected as the overall winner based on
its performance across the six evaluation metrics.

Its results were:

| Metric | Score |
|---|---:|
| Accuracy | 0.8679 |
| AUC | 0.9213 |
| Precision | 0.7739 |
| Recall | 0.6331 |
| F1 Score | 0.6965 |
| MCC | 0.6182 |

It achieved the highest performance in five of the six metrics
and demonstrated the best overall balance among the
implemented classifiers.

---

## 11. Repository Structure

```text
ML_Assignment_2/
│
├── ML_Assignment_2_Classification_Models.ipynb
├── README.md
├── requirements.txt
├── test_data.csv
│
├── model/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── k_nearest_neighbors.joblib
│   ├── gaussian_naive_bayes.joblib
│   └── random_forest.joblib
│
└── results/
    ├── model_performance_metrics.csv
    ├── confusion_matrix_summary.csv
    ├── model_performance_comparison.png
    ├── model_performance_heatmap.png
    ├── confusion_matrices.png
    └── roc_curve_comparison.png
