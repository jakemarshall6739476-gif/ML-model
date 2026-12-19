#importing neccerssary python libraries for data cleaning 
import urllib.request, zipfile, os 
from scipy.io import loadmat
import pandas as pd 
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns 
#importing nasas milling data 
os.makedirs("data", exist_ok= True)
urllib.request.urlretrieve("https://data.nasa.gov/docs/legacy/mill.zip", "data/mill.zip")
zipfile.ZipFile("data/mill.zip").extractall("data")
print(os.listdir("data"))

#loading the milling data from the file
data=loadmat("data/mill.mat")
mill= data["mill"][0]
#printing how many runs and whats recorded for each run
print(len(mill))
print(mill.dtype.names)
#printing the different catagories of the dataset
run = mill[0]
print("case:", run["case"][0][0], "run:", run["run"][0][0])
print("Flank wear VB:", run["VB"][0][0])
print("spindle AC current samples:", run["smcAC"].shape)

#looping through the dataset too convert into tabular structure, and stripping
#each catagory into raw datapoints using [0][0]
rows = []
for r in mill:
    rows.append({
         "case":       int(r["case"][0][0]),
         "run":         int(r["run"][0][0]),
         "VB":          float(r["VB"][0][0]),
        #flank wear (what we want to predict)
        "time":        float(r["time"][0][0]),
         "DOC":         float(r["DOC"][0][0]),
        "feed":        float(r["feed"][0][0]),
        "material":    int(r["material"][0][0]),
    })   

df = pd.DataFrame(rows)
#basic statistical analysis of the dataset too better understand it
print("head: ", df.head())
print("missing values: ", df.isna().sum())
print("statistics: ", df.describe())
print("case size: ", df.groupby("case").size())
#dropping the NaN values as they will effect visualisation
df_clean = df.dropna(subset=["VB"])
print(df, "->", df_clean)
#plotting a scatter plot to show the corrolation between feed, VB and time
plt.scatter(df["feed"], df["VB"], c=df["time"])
plt.colorbar(label="Cutting time")
plt.xlabel("feed")
plt.ylabel("Flank wear VB(mm)")
plt.show()

df = df.dropna(subset=["VB"])  
for case, group in df.groupby("case"): #splits the table into 16 smaller tables 
    group= group.sort_values("time")
    plt.plot(group["time"], group["VB"], marker= "o", label=f"case{case}")
plt.xlabel("cutting time")
plt.ylabel("Flank wear (mm)")
plt.title("tool wear curves")
plt.legend(fontsize=7 , ncol=2)
plt.grid(alpha= 0.3)
plt.show()
#gathering values for rms and organising sensors for the learning table
x = mill[0]["smcAC"]
signal_names = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
print("shape:", x.ravel().shape)
print("mean:", x.mean())
print("standard dev:", x.std())
print("max value:", np.abs(x).max())
#rms function
def rms(signal):
    square = signal ** 2
    mean = square.mean()
    sqrt = np.sqrt(mean)
    return(sqrt)


#flattening sensor datasets and putting them into a pandas dataframe
sensors = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
rows = []
for r in mill:
    row = {"case": int(r["case"][0][0]), "VB":float(r["VB"][0][0]),
            "time":float(r["time"][0][0]), "feed":float(r["feed"][0][0]),
            "DOC": float(r["DOC"][0][0]), "material": int(r["material"][0][0]), 
            "run": int(r["run"][0][0])}
    
    for s in sensors:
       flatten = r[s]
       row[s +"_mean"] = flatten.mean()
       row[s + "_std"] = flatten.std()
       row[s + "_max"] = np.abs(flatten).max()
       row[s + "_RMS"] = rms(flatten) 
    rows.append(row)
df = pd.DataFrame(rows)
df = df.dropna(subset=["VB"])#removes runs with no wear
df = df[df["case"] != 6]
#tidying the dataframe from missing rows 
df = df[~((df["case"] == 2 )& (df["run"] == 1))]
print("table shape", df.shape)
print("number of rows", len(df))
print("number of columns:", len(df.columns))
#creating csv file of dataframe
df.to_csv("features.csv",index=False)
#importing sklearn training model and outlining training data
from sklearn.model_selection import GroupShuffleSplit
X = df.drop(columns= ["VB", "case", "run"])
y = df["VB"]
groups = df["case"]
print(x.shape)
print(y.shape)

#seperating training data from test data and allocating the variables in functions
splitter = GroupShuffleSplit(n_splits= 1, test_size= 0.2, random_state= 43).split(X,y, groups)
train_idx, test_idx = next(splitter) 
X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]
y_train = y.iloc[train_idx]
print(X_train.shape)
print(X_test.shape)
print(y_test.shape)
print(y_train.shape)
print(groups.iloc[train_idx].unique)
print(groups.iloc[test_idx].unique)

#importing machine learning models 
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

#learning weights 
baseline =  DummyRegressor()
baseline.fit(X_train, y_train)
y_pred = baseline.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print("baseline mae", mae)
#calculating mae is the value of how far the model is from correct 
#uses derivative formula f(x) 
#predicting the three average distances and wear in mm
models = {
    "baseline": DummyRegressor(),
     "linear regression" : LinearRegression(),
     "random forest": RandomForestRegressor()
}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(name, round(mae, 3))

from sklearn.model_selection import GroupKFold, cross_val_score, cross_val_predict
group_Kfold = GroupKFold(n_splits=5)
for name, model in models.items():
    scores = cross_val_score(model, X, y, groups=groups, cv=group_Kfold, 
    scoring= "neg_mean_absolute_error")
    predict = cross_val_predict( model, X, y, groups= groups, cv=group_Kfold)
    plt.scatter(y, predict, c=df["material"])
    plt.plot([0,1.6],[0,1.6])
    plt.show()
    print(name, "each round:", - scores)
    print(name,"average", round(- scores.mean(), 2))

    
    