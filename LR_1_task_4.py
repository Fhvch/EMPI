# ПР-1.2, завдання 2.4. Класифікація наївним байєсовським класифікатором
# Виконав: Воронецький Данило, група ТЦР-42
import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from utilities import visualize_classifier

# Вхідний файл, який містить дані
input_file = 'data_multivar_nb.txt'

# Завантаження даних із вхідного файлу
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Створення наївного байєсовського класифікатора
classifier = GaussianNB()
classifier.fit(X, y)

# Прогнозування значень для тренувальних даних
y_pred = classifier.predict(X)

# Обчислення якості класифікатора
accuracy = 100.0 * (y == y_pred).sum() / X.shape[0]
print("Accuracy of Naive Bayes classifier =", round(accuracy, 2), "%")

# Візуалізація результатів роботи класифікатора
visualize_classifier(classifier, X, y)


def run_split(random_state):
    """Розбивка 80/20, тренування та оцінка на тестовому наборі."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state)
    classifier_new = GaussianNB()
    classifier_new.fit(X_train, y_train)
    y_test_pred = classifier_new.predict(X_test)

    accuracy = 100.0 * (y_test == y_test_pred).sum() / X_test.shape[0]
    print("\nrandom_state =", random_state)
    print("Accuracy of the new classifier =", round(accuracy, 2), "%")
    visualize_classifier(classifier_new, X_test, y_test)


# Прогін 1 (як у методичці) та прогін 2 (інше розбиття даних)
run_split(random_state=3)
run_split(random_state=7)

# Потрійна перехресна перевірка
num_folds = 3
accuracy_values = cross_val_score(classifier, X, y, scoring='accuracy', cv=num_folds)
print("\nAccuracy: " + str(round(100 * accuracy_values.mean(), 2)) + "%")
precision_values = cross_val_score(classifier, X, y, scoring='precision_weighted', cv=num_folds)
print("Precision: " + str(round(100 * precision_values.mean(), 2)) + "%")
recall_values = cross_val_score(classifier, X, y, scoring='recall_weighted', cv=num_folds)
print("Recall: " + str(round(100 * recall_values.mean(), 2)) + "%")
f1_values = cross_val_score(classifier, X, y, scoring='f1_weighted', cv=num_folds)
print("F1: " + str(round(100 * f1_values.mean(), 2)) + "%")
