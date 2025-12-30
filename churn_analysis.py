# ============================================
# CUSTOMER CHURN PREDICTION - END TO END
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import warnings
warnings.filterwarnings("ignore")

# --------------------------------------------
# 1. LOAD DATA
# --------------------------------------------
def load_data():
    url = "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    df = pd.read_csv(url)
    return df

df = load_data()
print("Dataset Shape:", df.shape)

# --------------------------------------------
# 2. DATA CLEANING
# --------------------------------------------
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)
df.drop("customerID", axis=1, inplace=True)

# --------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# --------------------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges vs Churn")
plt.show()

# --------------------------------------------
# 4. ENCODING
# --------------------------------------------
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# --------------------------------------------
# 5. FEATURE / TARGET SPLIT
# --------------------------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

# --------------------------------------------
# 6. TRAIN TEST SPLIT
# --------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------------------------
# 7. SCALING
# --------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------------
# 8. MODEL TRAINING
# --------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss"
    )
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:,1]

    print(f"\n===== {name} =====")
    print(classification_report(y_test, preds))
    print("ROC AUC:", roc_auc_score(y_test, proba))

    results[name] = roc_auc_score(y_test, proba)

# --------------------------------------------
# 9. FEATURE IMPORTANCE (XGBOOST)
# --------------------------------------------
xgb_model = models["XGBoost"]
importance = xgb_model.feature_importances_

features = X.columns
imp_df = pd.DataFrame({"Feature": features, "Importance": importance})
imp_df.sort_values(by="Importance", ascending=False, inplace=True)

plt.figure(figsize=(8,6))
sns.barplot(x="Importance", y="Feature", data=imp_df.head(10))
plt.title("Top 10 Important Features")
plt.show()

# --------------------------------------------
# 10. BUSINESS INSIGHTS
# --------------------------------------------
print("\n🔍 Key Insights:")
print("- Customers with higher monthly charges are more likely to churn")
print("- Contract type and tenure strongly affect churn probability")
print("- Long-term contracts reduce churn significantly")

print("\n✅ Project Completed Successfully")
