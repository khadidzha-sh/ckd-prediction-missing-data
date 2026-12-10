# ckd-prediction-missing-data
This project aims to research whether a machine learning model can still makes a reliable prediction when patient information is missing for chronic kidney disease\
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
&ensp;raw/Chronic_Kidney_Disease/ - Contains the original CKD dataset files from the UCI Machine Learning Repository.\
&ensp;processed/ — Contains the cleaned dataset used for model training and evaluation.\
&ensp;results/ — Stores experimental results and model evaluation outputs.\
