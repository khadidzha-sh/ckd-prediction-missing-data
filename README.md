# ckd-prediction-missing-data
This project aims to research whether a machine learning model can still makes a reliable prediction when patient information is missing for chronic kidney disease.\
\
File Descriptions:\
**src**/\
&emsp;data_preprocessing.py - Loads and cleans the dataset, creates preprocessing pipelines, and simulates missing patient information.\
&emsp;eval_NB.py - Evaluates Naive Bayes imputation by comparing its accuracy in reconstructing missing feature values against median value imputation.\
&emsp;eval_models.py - Evaluates and compares models under random and feature-specific missing data.\
&emsp;knn.py - Implements the KNN and evaluates its performance.\
&emsp;lda.py - Implements the LDA and evaluates its performance.\
&emsp;logistic_regression.py - Implements the Logistic Regression and evaluates its performance.\
\
**data**/\
&emsp;raw/Chronic_Kidney_Disease/ - Contains the original CKD dataset files from the UCI Machine Learning Repository.\
&emsp;processed/ — Contains the cleaned dataset used for model training and evaluation.\
&emsp;results/ — Stores experimental results and model evaluation outputs.\
\
project.html - The HTML version of our Jupyter Notebook. GitHub converts it into HTML tags instead of the notebook layout, so please see project.ipynb or project.pdf for the notebook results.\
project.ipynb - Jupyter Notebook for our project.\
project.pdf - The PDF version of our project to see the output cells.\
