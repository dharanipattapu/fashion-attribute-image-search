from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(),
}
for name, model in models.items():
    scores = cross_val_score(model, features, labels, cv=5)
    print(name, scores.mean(), scores.std())
