# ПР-1.2, завдання 2.6. Класифікація машиною опорних векторів (SVM)
# та порівняння з наївним байєсовським класифікатором
# Виконав: Воронецький Данило, група ТЦР-42
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from utilities import visualize_classifier

data = np.loadtxt('data_multivar_nb.txt', delimiter=',')
X, y = data[:, :-1], data[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)

models = {
    'SVM (RBF kernel)': SVC(kernel='rbf', C=1.0, gamma='scale'),
    'SVM (linear kernel)': SVC(kernel='linear', C=1.0),
    'Naive Bayes': GaussianNB(),
}

num_folds = 3
summary = {}
for name, model in models.items():
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_ms = 1000 * (time.perf_counter() - t0)
    y_test_pred = model.predict(X_test)
    print("=" * 55)
    print(name)
    print("Fit time: %.2f ms" % fit_ms)
    print("Test accuracy (80/20 split): %.2f%%" % (100 * (y_test == y_test_pred).mean()))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_test_pred))
    print(classification_report(y_test, y_test_pred, digits=3))
    scores = {}
    for metric in ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']:
        scores[metric] = 100 * cross_val_score(model, X, y, scoring=metric, cv=num_folds).mean()
        print("CV %-19s %.2f%%" % (metric + ':', scores[metric]))
    summary[name] = scores
    visualize_classifier(model, X_test, y_test)

print("=" * 55)
print("%-20s %9s %9s %9s %9s" % ('Model', 'Accuracy', 'Precision', 'Recall', 'F1'))
for name, s in summary.items():
    print("%-20s %8.2f%% %8.2f%% %8.2f%% %8.2f%%" % (
        name, s['accuracy'], s['precision_weighted'], s['recall_weighted'], s['f1_weighted']))
