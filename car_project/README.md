# Predicting UK Used Audi Car Prices Using Machine Learning

CMP6202 practice project. Predicts advertised Audi prices in GBP using Linear Regression, Decision Tree and Random Forest regression.

## Dataset
The included audi_sample.csv contains the 5,000 rows used in the experiments. Source: Aditya (2020), [100,000 UK Used Car Data set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes), version 3, CC0: Public Domain. The original Audi data is in audi.csv at that source.

## Reproduce the experiments
Tested with Python 3.12. Open a terminal in this directory and run:

    python -m pip install -r requirements.txt
    python eda.py
    python models.py
    python evaluate.py

Alternatively open the three scripts in Spyder and run them in that order. Grid search may take several minutes.

The split is 80% training and 20% testing (random_state=42); tuning uses five-fold cross-validation on training data. Preprocessing is fitted within model pipelines. Zero engine sizes are treated as missing values.

## Files and outputs
- eda.py: exploratory analysis and figures in eda/
- models.py: preprocessing, model training and training metrics in modelling/
- evaluate.py: cross-validation, tuning, test metrics and permutation importance in evaluation/
- audi_sample.csv: exact input dataset for reproduction
- source_metadata.json: dataset provenance and licence

## Results
The tuned Random Forest was selected by cross-validation MAE. Test MAE: £1,606.93; RMSE: £2,396.45; R²: 0.961659. The untuned forest had slightly better RMSE. Results concern historical advertised prices, not verified transaction prices or current valuations.
