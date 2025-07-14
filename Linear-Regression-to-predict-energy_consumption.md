Explanation of the Code
Purpose: This code implements Linear Regression to predict energy_consumption (kWh) in an industrial plant based on production_volume, machine_runtime, and ambient_temperature. It’s a supervised learning task (regression) using the plant_energy_data.csv dataset.
Key Steps:
Data Loading: Reads the CSV file into a pandas DataFrame.
Data Cleaning: Removes missing values to ensure the model trains on complete data.
Feature/Target Selection: Separates input features (X) and target (y).
Data Splitting: Divides data into training (80%) and testing (20%) sets for model evaluation.
Feature Scaling: Standardizes features to improve model performance.
Model Training: Fits a Linear Regression model to learn relationships.
Prediction and Evaluation: Predicts on test data and computes MSE to assess accuracy.