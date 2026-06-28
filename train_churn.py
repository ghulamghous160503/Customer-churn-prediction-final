
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
y = (df["Churn"]=="Yes").astype(int)
X = df.drop(columns=["Churn","customerID"], errors="ignore")

num_cols = X.select_dtypes(include=["int64","float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

pre = ColumnTransformer([
 ("num", Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())]), num_cols),
 ("cat", Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
])

model = Pipeline([("pre",pre),("clf",RandomForestClassifier(n_estimators=200,random_state=42))])

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model.fit(X_train,y_train)
pred=model.predict(X_test)

print(classification_report(y_test,pred))
