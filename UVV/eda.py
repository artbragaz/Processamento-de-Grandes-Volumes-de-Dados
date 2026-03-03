from sklearn.datasets import load_iris
import pandas as pd 
import numpy as np
from scipy.stats import norm

import seaborn

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

iris_dataset = load_iris()
iris_dataframe = pd.DataFrame(iris_dataset.data,
                              columns=iris_dataset.feature_names)

#print(iris_dataframe)

iris_dataframe['Iris type'] = iris_dataset['target']
iris_dataframe['Species'] = iris_dataframe['Iris type'].apply(lambda x: 'setosa' if x == 0 else ('versicolor' if x == 1 else 'virginica'))

versicolor = iris_dataframe.loc[iris_dataframe['Species'] == "versicolor"]
print(versicolor)