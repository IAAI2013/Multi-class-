import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

df = pd.read_csv('unconv_MV_v5.csv')

features_required = ['Por', 'Brittle', 'Perm', 'TOC']
target = 'Prod'

X = df[features_required]
y = df[target]

X = X.dropna()
y = y.loc[X.index]


y = y.astype(str)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))