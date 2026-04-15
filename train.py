import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv('sales_data.csv')
X = df.drop('Sales', axis=1)
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Persist the model for the API
joblib.dump(model, 'sales_model.pkl')
print(f"Model saved. Test Score: {model.score(X_test, y_test):.2f}")

#http://localhost:5000/predict_sales