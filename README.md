
The objective of this task is to understand and implement tree-based machine learning models for classification using Decision Trees and Random Forest algorithms. The project includes model training, visualization, overfitting analysis, feature importance interpretation, and performance evaluation using cross-validation.
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Graphviz
Heart Disease Dataset (CSV format)
The dataset contains medical attributes of patients such as age, cholesterol level, blood pressure, chest pain type, and other health indicators used to predict the presence of heart disease.
- `target`
  - 0 → No Heart Disease
  - 1 → Heart Disease Present

- Dataset uploaded into Google Colab.
- Loaded using Pandas DataFrame.
- Checked dataset structure using:
  - info()
  - describe()
  - head()

- Features (X): All independent variables.
- Target (y): Heart disease column (`target`).

Dataset was split into training and testing sets using an 80:20 ratio.


- A Decision Tree model was trained using training data.
- Predictions were generated on test data.
- Accuracy score was calculated.

Graphviz was used to visualize the trained decision tree showing:
- Decision rules
- Feature splits
- Class predictions

Two models were compared:

1. Default Decision Tree (unlimited depth).
2. Controlled Decision Tree using `max_depth`.

Observation:
- Unlimited depth caused overfitting.
- Controlled depth improved generalization.
Random Forest model was trained using multiple decision trees.

Parameters:
- Number of estimators = 100
- Random state = 42

Performance was compared against Decision Tree accuracy.

Random Forest feature importance was analyzed to identify the most influential medical features affecting heart disease prediction.

Visualization:
- Horizontal bar chart using Matplotlib.
5-Fold Cross Validation was applied to evaluate model reliability.

Outputs:
- Individual fold scores.
- Mean cross-validation accuracy.

- Random Forest achieved better performance compared to a single Decision Tree.
- Controlled tree depth reduced overfitting.
- Feature importance provided interpretability of medical factors.

