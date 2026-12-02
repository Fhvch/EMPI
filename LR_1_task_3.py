# ПР-1.2, завдання 2.3. Класифікація логістичною регресією
# Виконав: Воронецький Данило, група ТЦР-42
import numpy as np
from sklearn import linear_model
from sklearn.multiclass import OneVsRestClassifier
import matplotlib.pyplot as plt
from utilities import visualize_classifier

# Визначення зразка вхідних даних
X = np.array([[3.1, 7.2], [4, 6.7], [2.9, 8], [5.1, 4.5],
              [6, 5], [5.6, 5], [3.3, 0.4],
              [3.9, 0.9], [2.8, 1],
              [0.5, 3.4], [1, 4], [0.6, 4.9]])
y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

# Створення логістичного класифікатора
# У sklearn >= 1.7 solver 'liblinear' не підтримує >2 класів напряму,
# тому застосовуємо схему one-vs-rest явно (так само працювали старі версії)
classifier = OneVsRestClassifier(linear_model.LogisticRegression(solver='liblinear', C=1))

# Тренування класифікатора
classifier.fit(X, y)
print("Training accuracy =", round(100 * classifier.score(X, y), 2), "%")

# Візуалізація результатів роботи класифікатора
visualize_classifier(classifier, X, y)
