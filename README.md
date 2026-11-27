# Machine Learning Assignment 2
## Comparative Analysis of Classification Models

**Student:** Bommakanti Ambareesh  
**BITS ID:** 2026CT05183  
**Programme:** MTECH AIML  
**Course:** Machine Learning  
**Assignment:** Classification Models

---

## 1. Problem Statement

The objective of this project is to implement and evaluate multiple machine-learning classification algorithms on a common dataset. The UCI Adult Census Income dataset is used to predict whether an individual's annual income exceeds $50,000 based on demographic and employment-related attributes.

The Adult dataset was selected because it contains more than 48,000 observations, 14 input features, a mixture of numerical and categorical variables, missing values, and a non-uniform target distribution. These properties make it suitable for evaluating preprocessing methods and comparing several classification algorithms under the assignment requirements.

Five classification algorithms are implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest Classifier

The models are evaluated using Accuracy, AUC, Precision, Recall, F1 Score and Matthews Correlation Coefficient (MCC).

---

## 2. Dataset Description

**Dataset:** Adult Census Income Dataset  
**Source:** UCI Machine Learning Repository  
**Dataset URL:** https://archive.ics.uci.edu/dataset/2/adult

The dataset contains demographic and employment-related information used to predict an individual's income category.

### Dataset Statistics

| Parameter | Value |
|---|---:|
| Original records | 48,842 |
| Records after duplicate removal | 48,790 |
| Input features | 14 |
| Numerical features | 6 |
| Categorical features | 8 |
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

**Numerical features:** age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week.

**Categorical features:** workclass, education, marital-status, occupation, relationship, race, sex, native-country.

### Class Distribution After Duplicate Removal

| Income Category | Records | Percentage |
|---|---:|---:|
| <=50K | 37,109 | 76.06% |
| >50K | 11,681 | 23.94% |

The target distribution is imbalanced, so multiple evaluation metrics are used rather than relying only on accuracy.

---

## 3. GitHub Repository

**Repository URL:** https://github.com/2026CT05183/ML-Assignment-2-Classification

The repository contains the Jupyter notebook, `requirements.txt`, `test_data.csv`, saved model pipelines, evaluation CSV files and visualization outputs.

---

## 4. Data Preprocessing

### 4.1 Duplicate Removal

A total of 52 duplicate records were identified and removed. The cleaned dataset contains 48,790 records.

### 4.2 Missing Value Handling

After duplicate removal, missing values were recorded in three categorical features:

| Feature | Missing Values |
|---|---:|
| workclass | 2,795 |
| occupation | 2,805 |
| native-country | 856 |
| **Total** | **6,456** |

The categorical pipeline replaces missing values with the constant category `Unknown`. The numerical pipeline uses median imputation.

### 4.3 Categorical Encoding

`OneHotEncoder` is applied to categorical features with `handle_unknown="ignore"` and dense output (`sparse_output=False`).

### 4.4 Feature Scaling

`StandardScaler` is applied to numerical features. This places numerical variables on a comparable scale for algorithms such as Logistic Regression and KNN.

### 4.5 Train-Test Split

An 80:20 stratified train-test split is used with `random_state=42`.

| Dataset | Records |
|---|---:|
| Training | 39,032 |
| Testing | 9,758 |

Stratification preserves the class proportions in the training and testing subsets.

### 4.6 Prevention of Data Leakage

A scikit-learn `Pipeline` is created for each classifier, with a `ColumnTransformer` for preprocessing. The imputers, encoder and scaler are fitted as part of the pipeline using training data only; the fitted transformations are then applied to the test data.

---

## 5. Machine Learning Models and Configurations

All five classifiers are trained and evaluated on the same training and testing subsets.

| Model | Configuration used |
|---|---|
| Logistic Regression | `max_iter=2000`, `solver="lbfgs"`, `random_state=42` |
| Decision Tree | `min_samples_leaf=2`, `random_state=42` |
| K-Nearest Neighbors | `n_neighbors=5`, `weights="uniform"`, `metric="minkowski"`, `p=2`, `n_jobs=-1` |
| Gaussian Naive Bayes | `var_smoothing=1e-9` |
| Random Forest | `n_estimators=200`, `max_features="sqrt"`, `min_samples_leaf=2`, `random_state=42`, `n_jobs=-1` |

---

## 6. Model Evaluation and Comparison

The following metrics are calculated on the held-out test data:

- **Accuracy:** Proportion of predictions that are correct.
- **AUC:** Ability of the model to distinguish between the two classes across thresholds.
- **Precision:** Proportion of predicted positive cases that are actual positive cases.
- **Recall:** Proportion of actual positive cases identified by the model.
- **F1 Score:** Harmonic mean of precision and recall.
- **MCC:** Correlation between the true and predicted class labels.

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

The repository includes the following visual comparisons:

- `results/model_performance_comparison.png` — comparison of all six evaluation metrics.
- `results/model_performance_heatmap.png` — metric heatmap for all five classifiers.
- `results/confusion_matrices.png` — confusion matrices for the five classifiers.
- `results/roc_curve_comparison.png` — ROC curves and AUC comparison.

The confusion matrix counts are also exported to `results/confusion_matrix_summary.csv`, and the metric table is exported to `results/model_performance_metrics.csv`.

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

**Logistic Regression:** Achieved 85.56% accuracy and an AUC of 0.9098. It provided a strong baseline with an F1 score of 0.6718.

**Decision Tree:** Achieved 83.17% accuracy and an AUC of 0.7867. Its overall performance was lower than the leading models in this experiment.

**K-Nearest Neighbors:** Achieved 83.72% accuracy and an AUC of 0.8670. It showed moderate, reasonably balanced performance, but did not outperform Logistic Regression or Random Forest.

**Gaussian Naive Bayes:** Achieved the highest recall (0.9341) and the lowest false-negative count (154). Its precision was 0.3707, and it produced 3,704 false positives, so many of its positive predictions were incorrect.

**Random Forest:** Achieved the highest accuracy (0.8679), AUC (0.9213), precision (0.7739), F1 score (0.6965) and MCC (0.6182). It also had the fewest false positives (432). It did not have the fewest false negatives; Gaussian Naive Bayes had fewer.

---

## 10. Overall Winner

**Random Forest Classifier** is the overall best-performing model based on five of the six evaluation metrics.

| Metric | Score |
|---|---:|
| Accuracy | 0.8679 |
| AUC | 0.9213 |
| Precision | 0.7739 |
| Recall | 0.6331 |
| F1 Score | 0.6965 |
| MCC | 0.6182 |

Gaussian Naive Bayes has the highest recall, so it may be relevant when identifying more of the actual >50K cases is the priority. However, its high false-positive count reduces precision and overall accuracy.

---

## 11. Repository Structure

```text
ML-Assignment-2-Classification/
├── ML_Assignment_2_Classification_Models.ipynb
├── README.md
├── requirements.txt
├── test_data.csv
├── model/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── k_nearest_neighbors.joblib
│   ├── gaussian_naive_bayes.joblib
│   └── random_forest.joblib
└── results/
    ├── model_performance_metrics.csv
    ├── confusion_matrix_summary.csv
    ├── model_performance_comparison.png
    ├── model_performance_heatmap.png
    ├── confusion_matrices.png
    └── roc_curve_comparison.png
```

## 12. Execution Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/2026CT05183/ML-Assignment-2-Classification.git
   cd ML-Assignment-2-Classification
   ```
2. Install the pinned dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Restart the Jupyter kernel after installation so that it uses the installed package versions.
4. Open `ML_Assignment_2_Classification_Models.ipynb` in Jupyter Notebook or JupyterLab and run the cells from top to bottom.

The notebook retrieves the Adult dataset from the UCI repository through `ucimlrepo`, so internet access is required when running the dataset-loading cell.
