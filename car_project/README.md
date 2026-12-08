# Predicting UK Used Audi Car Prices Using Machine Learning

This project looks at how machine learning can be used to predict used Audi car prices in the UK. Three models were compared: Linear Regression, Decision Tree and Random Forest.

## Dataset

The dataset contains 5,000 Audi car listings taken from the original used car dataset on Kaggle. It includes information such as mileage, registration year, engine size, fuel type and transmission.

The dataset is available under the CC0 Public Domain licence. More information about the original data can be found in source_metadata.json.

## Running the Project

The code was tested using Python 3.12. To run the project, open a terminal inside the car_project folder and enter the following commands:

```bash
python -m pip install -r requirements.txt
python eda.py
python models.py
python evaluate.py
```

You can also open and run these three Python files in Spyder in the same order.

The evaluation script may take a few minutes to finish because it tests different model parameters.

## Methodology

The dataset was split into 80% training data and 20% testing data. Five-fold cross-validation was used during hyperparameter tuning. Data preprocessing was carried out using pipelines, and engine sizes recorded as zero were treated as missing values.

## Project Files

- eda.py - Explores the dataset and produces graphs.
- models.py - Trains the three machine learning models.
- evaluate.py - Tunes, tests and compares model performance.
- audi_sample.csv - The dataset used throughout the project.
- requirements.txt - The Python libraries needed to run the code.

The graphs and results are saved in the eda, modelling and evaluation folders.

## Results

The tuned Random Forest model was selected as the final model based on its cross-validation performance.

- MAE: £1,606.93
- RMSE: £2,396.45
- R²: 0.961659

Although the Random Forest without tuning had a slightly lower RMSE, the tuned model achieved a better MAE.

## Limitations

The dataset contains historical advertised car prices rather than actual selling prices. As a result, the predictions may not accurately reflect today's used car market.

## Dataset Source

Aditya (2020). 100,000 UK Used Car Data set, version 3. CC0 Public Domain.

https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes
