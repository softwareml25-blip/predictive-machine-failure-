import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split,GridSearchCV,StratifiedKFold,RandomizedSearchCV
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score,precision_score,f1_score,recall_score,
confusion_matrix,ConfusionMatrixDisplay,roc_auc_score,roc_curve,precision_recall_curve,average_precision_score)
from sklearn.feature_selection import SelectKBest,f_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib
def predict_machine_failer(
        Air_temperature,
        Process_temperature,
        Rotational_speed,
        Tool_wear,
        Torque,
        Type,
        threshold = 0.5
):
    Temperature_difference = (Air_temperature - Process_temperature)
    Torque_RPM = (Torque*Rotational_speed)
    new_machine = pd.DataFrame({
        "Air temperature [K]" : [Air_temperature],
        "Process temperature [K]" : [Process_temperature],
        "Rotational speed [rpm]" : [Rotational_speed],
        "Temperature difference" : [Temperature_difference],
        "Tool wear [min]" : [Tool_wear],
        "Torque [Nm]":[Torque],
        "Torque_RPM" : [Torque_RPM],
        "Type" : [Type]
    })
    new_machine_pro = best_forest.predict_proba(new_machine)
    new_machine_pre = int(new_machine_pro >= threshold)[:,1][0]
    if new_machine_pre == 1:
        print(" ==== Machine failure warning ==== ")
    else:
        print(" ==== NO Machine failure ==== ")
    print("failure proboblity : ",new_machine_pro)
    print("threshold : ",threshold)
    print("Preduction : ",new_machine_pre)

df = pd.read_csv("ai4i2020.csv")
print(" ==== first five rows ==== ")
print(df.head())
print(" ==== shape ==== ")
print(df.shape)
print(" ==== columns ==== ")
print(df.columns.tolist())
print(" ==== Informtion ==== ")
df.info()
print(" ==== null values ==== ")
print(df.isnull().sum())
print(" ==== machine failure ==== ")
print(df["Machine failure"].value_counts())
print(" ==== Machine failure rate ==== ")
print(df["Machine failure"].value_counts(normalize=True)*100)

# print(" ==== Data plot ==== ")

# df["Machine failure"].value_counts().sort_index().plot(kind="bar")
# plt.xlabel("Machine failure")
# plt.ylabel("Number of records")
# plt.title("Machine failure distribution")
# plt.xticks([0,1],["non failure","failure"],rotation=0)
# plt.show()

print(" ==== numarical statices ==== ")

print(df.describe())
print(" ==== check type ==== ")
print(df.dtypes)
print(" ==== Check machine types ==== ")
print(df["Type"].value_counts())
print(df["Type"].unique())
print(
    df.groupby("Machine failure")[
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    ].mean()
)
print(
    df.groupby("Machine failure")[
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    ].median()
)
numeric_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]
correlation = df[numeric_columns].corr()
print(correlation)

# print(" ==== Find correlation of features ==== ")

# plt.figure(figsize=(10,7))
# plt.imshow(correlation,interpolation="nearest")
# plt.colorbar()
# plt.xticks(range(len(correlation.columns)),
#            correlation.columns,
#            rotation = 45,
#            ha = "right"
#            )
# plt.yticks(
#     range(len(correlation.columns)),
#     correlation.columns
# )
# plt.title("correlation between matrix")
# plt.tight_layout()
# plt.show()

# plt.hist(df["Air temperature [K]"], bins=30)
# plt.xlabel("Air Temperature [K]")
# plt.ylabel("Frequency")
# plt.title("Air Temperature Distribution")
# plt.show()

# plt.hist(df["Process temperature [K]"], bins=30)
# plt.xlabel("Process Temperature [K]")
# plt.ylabel("Frequency")
# plt.title("Process Temperature Distribution")
# plt.show()

# plt.hist(df["Torque [Nm]"], bins=30)
# plt.xlabel("Torque [Nm]")
# plt.ylabel("Frequency")
# plt.title("Torque Distribution")
# plt.show()

# plt.hist(df["Tool wear [min]"], bins=30)
# plt.xlabel("Tool Wear [min]")
# plt.ylabel("Frequency")
# plt.title("Tool Wear Distribution")
# plt.show()

# df.boxplot(
#     column="Tool wear [min]",
#     by="Machine failure"
# )

# plt.title("Tool Wear by Machine Failure")
# plt.suptitle("")
# plt.xlabel("Machine Failure")
# plt.ylabel("Tool Wear [min]")
# plt.show()

# df.boxplot(
#     column="Torque [Nm]",
#     by="Machine failure"
# )
# plt.title("Torque by Machine Failure")
# plt.suptitle("")
# plt.xlabel("Machine Failure")
# plt.ylabel("Torque [Nm]")
# plt.show()

# plt.scatter(
#     df["Rotational speed [rpm]"],
#     df["Torque [Nm]"],
#     c=df["Machine failure"]
# )
# plt.xlabel("Rotational Speed [rpm]")
# plt.ylabel("Torque [Nm]")
# plt.title("Rotational Speed vs Torque")
# plt.show()

print(" ==== failure rate type ==== ")

failure_by_type = pd.crosstab(
    df["Type"],
    df["Machine failure"],
    normalize="index"
) * 100
print(failure_by_type)
df["Temperature difference"] = (
    df["Process temperature [K]"]
    - df["Air temperature [K]"]
)
print(
    df[
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Temperature difference"
        ]
    ].head()
)
df["Torque_RPM"] = (
    df["Torque [Nm]"]
    * df["Rotational speed [rpm]"]
)
print(
    df[
        [
            "Torque [Nm]",
            "Rotational speed [rpm]",
            "Torque_RPM"
        ]
    ].head()
)
print(" ==== find duplicate ==== ")
print(df.duplicated().sum())

print(" ==== Train test split ==== ")

X = df[["Air temperature [K]","Process temperature [K]",
"Rotational speed [rpm]","Temperature difference","Tool wear [min]","Torque [Nm]"
,"Torque_RPM","Type"]]
y = df["Machine failure"]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
print(" ==== Check split ==== ")
print(" ==== Training data ==== ")
print(X_train.shape)
print(y_train.shape)
print(" ==== Testing data ==== ")
print(X_test.shape)
print(y_test.shape)
print(" ==== Training target ==== ")
print(y_train.value_counts(normalize=True) * 100)
print(" ==== Testing target ==== ")
print(y_test.value_counts(normalize=True) * 100)
num = ["Air temperature [K]","Process temperature [K]",
"Rotational speed [rpm]","Temperature difference","Tool wear [min]","Torque [Nm]"
,"Torque_RPM"]
catogerial = ["Type"]
trans = ColumnTransformer(transformers=[("num",StandardScaler(),num),("cat",OneHotEncoder(handle_unknown="ignore"),catogerial)])
print(" ==== logistice regression ==== ")
log_pip = Pipeline([("trans",trans),("selector",SelectKBest(score_func=f_classif)),("mod",LogisticRegression(max_iter=1000))])
log_grid = {"mod__C":[0.1,0.01,1],"selector__k":[3,5,7,10]}
log_cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
grid_log = GridSearchCV(log_pip,log_grid,cv=log_cv,scoring="recall")
grid_log.fit(X_train,y_train)
print("Best parms : ",grid_log.best_params_)
print("Best score : ",grid_log.best_score_)
best_log = grid_log.best_estimator_
log_pre = best_log.predict(X_test)
print("Actual : ",y_test.values)
print("predction : ",log_pre)
print("Accuracy : ",accuracy_score(y_test,log_pre)*100)
print("precsion : ",precision_score(y_test,log_pre)*100)
print("recall : ",recall_score(y_test,log_pre)*100)
print("f1 score : ",f1_score(y_test,log_pre)*100)
print(" ==== Decision tree ==== ")
tree_pip = Pipeline([("trans",trans),("selector",SelectKBest(score_func=f_classif)),("mod",DecisionTreeClassifier(random_state=42))])
tree_grid = {"selector__k":[3,5,7,10],"mod__max_depth":[3,5,7,10],"mod__min_samples_split":[2,4,6,8],
             "mod__min_samples_leaf":[2,4,6,8],"mod__class_weight":[None,"balanced"]}
tree_cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
grid_tree = RandomizedSearchCV(estimator=tree_pip,param_distributions=tree_grid,n_iter=30,cv=tree_cv,scoring="recall")
grid_tree.fit(X_train,y_train)
print("best params : ",grid_tree.best_params_)
print("best score : ",grid_tree.best_score_)
best_tree = grid_tree.best_estimator_
tree_pre = best_tree.predict(X_test)
print("Actual : ",y_test.values)
print("Preducted : ",tree_pre)
print("Accuracy : ",accuracy_score(y_test,tree_pre)*100)
print("Precision : ",precision_score(y_test,tree_pre)*100)
print("recall : ",recall_score(y_test,tree_pre)*100)
print("f1 score : ",f1_score(y_test,tree_pre)*100)
print(" ==== Random forest ==== ")
forest_pip = Pipeline([("trans",trans),("selector",SelectKBest(score_func=f_classif)),("mod",RandomForestClassifier(random_state=42))])
forest_grid = {"mod__n_estimators" : [50,100,200],"mod__max_depth" : [3,5,7,10],
"mod__min_samples_split":[2,3,4,5,6],"mod__min_samples_leaf":[2,3,4,5,6],
"mod__class_weight":[None,"balanced"],"selector__k":[3,5,7,10]}
forest_cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
grid_forest = RandomizedSearchCV(estimator=forest_pip,param_distributions=forest_grid,n_iter=30,cv=forest_cv,scoring="recall")
grid_forest.fit(X_train,y_train)
print("best params : ",grid_forest.best_params_)
print("best score : ",grid_forest.best_score_)
best_forest = grid_forest.best_estimator_
forest_pre = best_forest.predict(X_test)
print("Accuracy : ",accuracy_score(y_test,forest_pre)*100)
print("Precision : ",precision_score(y_test,forest_pre)*100)
print("recall : ",recall_score(y_test,forest_pre)*100)
print("f1 score : ",f1_score(y_test,forest_pre)*100)
print(" ==== Comparision model ==== ")
log_acc = accuracy_score(y_test, log_pre)
log_precision = precision_score(y_test, log_pre)
log_recall = recall_score(y_test, log_pre)
log_f1 = f1_score(y_test, log_pre)
tree_acc = accuracy_score(y_test, tree_pre)
tree_precision = precision_score(y_test, tree_pre)
tree_recall = recall_score(y_test, tree_pre)
tree_f1 = f1_score(y_test, tree_pre)
forest_acc = accuracy_score(y_test, forest_pre)
forest_precision = precision_score(y_test, forest_pre)
forest_recall = recall_score(y_test, forest_pre)
forest_f1 = f1_score(y_test, forest_pre)
log_cm = confusion_matrix(y_test, log_pre)
print(" ==== Logistic Regression Confusion Matrix ==== ")
print(log_cm)
tree_cm = confusion_matrix(y_test, tree_pre)
print(" ==== Decision Tree Confusion Matrix ==== ")
print(tree_cm)
forest_cm = confusion_matrix(y_test, forest_pre)
print(" ==== Random Forest Confusion Matrix ==== ")
print(forest_cm)
log_prob = best_log.predict_proba(X_test)[:, 1]
tree_prob = best_tree.predict_proba(X_test)[:, 1]
forest_prob = best_forest.predict_proba(X_test)[:, 1]
log_auc = roc_auc_score(y_test,log_prob)
tree_auc = roc_auc_score(y_test,tree_prob)
forest_auc = roc_auc_score(y_test,forest_prob)
print("logistice Roc au score : ",log_auc)
print("Tree roc au score : ",tree_auc)
print("Forest roc au score : ",forest_auc)
log_fpr, log_tpr, _ = roc_curve(y_test, log_prob)
tree_fpr, tree_tpr, _ = roc_curve(y_test, tree_prob)
forest_fpr, forest_tpr, _ = roc_curve(y_test, forest_prob)
# plt.figure(figsize=(8, 6))
# plt.plot(
#     log_fpr,
#     log_tpr,
#     label="Logistic Regression"
# )
# plt.plot(
#     tree_fpr,
#     tree_tpr,
#     label="Decision Tree"
# )
# plt.plot(
#     forest_fpr,
#     forest_tpr,
#     label="Random Forest"
# )
# plt.plot(
#     [0, 1],
#     [0, 1],
#     linestyle="--",
#     label="Random"
# )
# plt.xlabel("False Positive Rate")
# plt.ylabel("True Positive Rate")
# plt.title("ROC Curve")
# plt.legend()
# plt.show()
log_precision_curve, log_recall_curve, _ = precision_recall_curve(
    y_test,
    log_prob
)
tree_precision_curve, tree_recall_curve, _ = precision_recall_curve(
    y_test,
    tree_prob
)
forest_precision_curve, forest_recall_curve, _ = precision_recall_curve(
    y_test,
    forest_prob
)
log_ap = average_precision_score(y_test, log_prob)
tree_ap = average_precision_score(y_test, tree_prob)
forest_ap = average_precision_score(y_test, forest_prob)
print("Logistic Regression AP:", log_ap)
print("Decision Tree AP:", tree_ap)
print("Random Forest AP:", forest_ap)
plt.figure(figsize=(8, 6))
plt.plot(
    log_recall_curve,
    log_precision_curve,
    label="Logistic Regression"
)
plt.plot(
    tree_recall_curve,
    tree_precision_curve,
    label="Decision Tree"
)
plt.plot(
    forest_recall_curve,
    forest_precision_curve,
    label="Random Forest"
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.show()
comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        log_acc,
        tree_acc,
        forest_acc
    ],
    "Precision": [
        log_precision,
        tree_precision,
        forest_precision
    ],
    "Recall": [
        log_recall,
        tree_recall,
        forest_recall
    ],
    "F1": [
        log_f1,
        tree_f1,
        forest_f1
    ],
    "ROC-AUC": [
        log_auc,
        tree_auc,
        forest_auc
    ],
    "Average Precision": [
        log_ap,
        tree_ap,
        forest_ap
    ]
})
print(comparison)
print(" ==== Compare models on different thresh holds ==== ")
thresholds = [0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90]
log_result = []
for threshold in thresholds:
    pred = (log_prob >= threshold).astype(int)
    precision = precision_score(y_test,pred,zero_division=0)
    recall = recall_score(y_test,pred,zero_division=0)
    f1 = f1_score(y_test,pred,zero_division=0)
    log_result.append([threshold,precision,recall,f1])
print(" ===== For logistice ==== ")
log_threshold = pd.DataFrame(
    log_result,
    columns=["threshold","precision","recall","f1"]
)
print(log_threshold)
thresholds = [0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90]
tree_result = []
for threshold in thresholds:
    pred = (tree_prob >= threshold).astype(int)
    precision = precision_score(y_test,pred,zero_division=0)
    recall = recall_score(y_test,pred,zero_division=0)
    f1 = f1_score(y_test,pred,zero_division=0)
    tree_result.append([threshold,precision,recall,f1])
print(" ===== For Tree ==== ")
tree_threshold = pd.DataFrame(
    tree_result,
    columns=["threshold","precision","recall","f1"]
)
print(tree_threshold)
forest_pro_train = best_forest.predict_proba(X_train)[:, 1]
thresholds = [0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90]
forest_result = []
for threshold in thresholds:
    pred = (forest_pro_train >= threshold).astype(int)
    precision = precision_score(y_train,pred,zero_division=0)
    recall = recall_score(y_train,pred,zero_division=0)
    f1 = f1_score(y_train,pred,zero_division=0)
    forest_result.append([threshold,precision,recall,f1])
print(" ===== For random forest ==== ")
forest_threshold = pd.DataFrame(
    forest_result,
    columns=["threshold","precision","recall","f1"]
)
print(forest_threshold)
preprocessor = best_forest.named_steps["trans"]
selector = best_forest.named_steps["selector"]
forest_model = best_forest.named_steps["mod"]
feature_names = preprocessor.get_feature_names_out()
print(feature_names)
selected_features = feature_names[selector.get_support()]
print(" ==== Selected Features ==== ")
print(selected_features)
importance = forest_model.feature_importances_
print(importance)
importance_df = pd.Series(
    importance,
    index=selected_features
).sort_values(ascending=False)

print(" ==== Random Forest Feature Importance ==== ")
print(importance_df)
best_threshold = forest_threshold.loc[forest_threshold["f1"].idxmax()]
final_model = {"model":best_forest,"threshold":best_threshold}
joblib.dump(
    final_model,
    "predictive_machine_failure.joblit"
)
perm = permutation_importance(
    best_forest,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="f1"
)
importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": perm.importances_mean
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    "feature_importance.csv",
    index=False
)
print("Feature importance saved successfully.")