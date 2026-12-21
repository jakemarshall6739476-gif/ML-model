import matplotlib.pyplot as plt
import pandas as pd 
import seaborn as sns 
df = sns.load_dataset("tips")
print(df.head())
#total bill in uniform, significantly more male tips, all dinner
print(df.info)
#more smokers than non smokers 
print(df.isnull().sum())
#no missing columns in dataset 
print("duplicates", df.duplicated().sum())
#one duplicate registered
print(df.describe())
#244 rows, tips are considerably low, std is low showing consistency for the mean 

for col in ["sex", "smoker", "day", "time", "size"]:
    print(df[col].value_counts(), "\n")
#saturday has the most datapoints, with friday being the lowest by a large margin. more male than female by over 50%

fig, axis = plt.subplots(1, 2, figsize=(10,4)) 
sns.histplot(df["total_bill"], kde=True, ax=axis[0])
sns.histplot(df["tip"], kde=True, ax= axis[1])
plt.show()

sns.boxplot(data=df[["total_bill", "tip"]])
plt.show()

sns.scatterplot(data=df, x="total_bill", y="tip", hue="time")
plt.show()

sns.heatmap(df.select_dtypes("number").corr(), annot=True, cmap="coolwarm")
plt.show()
sns.boxplot(data=df, x="day", y="tip")
plt.show()
df.groupby(["day", "time"], observed= True)["tip"].mean

df["tip pct"] = df["tip"] / df["total_bill"] * 100
df.groupby("smoker", observed=True) ["tip_pct"].describe()

sns.load_dataset("penguins")