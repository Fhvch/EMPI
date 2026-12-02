# ПР-1.2, завдання 2.5. Метрики якості класифікації
# Виконав: Воронецький Данило, група ТЦР-42
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, accuracy_score, recall_score,
                             precision_score, f1_score, roc_curve, roc_auc_score)

df = pd.read_csv('data_metrics.csv')
print(df.head())

thresh = 0.5
df['predicted_RF'] = (df.model_RF >= thresh).astype('int')
df['predicted_LR'] = (df.model_LR >= thresh).astype('int')
print(df.head())

print("\nsklearn confusion_matrix RF:\n",
      confusion_matrix(df.actual_label.values, df.predicted_RF.values))


def voronetskyi_find_TP(y_true, y_pred):
    # true positives (y_true = 1, y_pred = 1)
    return sum((y_true == 1) & (y_pred == 1))


def voronetskyi_find_FN(y_true, y_pred):
    # false negatives (y_true = 1, y_pred = 0)
    return sum((y_true == 1) & (y_pred == 0))


def voronetskyi_find_FP(y_true, y_pred):
    # false positives (y_true = 0, y_pred = 1)
    return sum((y_true == 0) & (y_pred == 1))


def voronetskyi_find_TN(y_true, y_pred):
    # true negatives (y_true = 0, y_pred = 0)
    return sum((y_true == 0) & (y_pred == 0))


print('\nTP:', voronetskyi_find_TP(df.actual_label.values, df.predicted_RF.values))
print('FN:', voronetskyi_find_FN(df.actual_label.values, df.predicted_RF.values))
print('FP:', voronetskyi_find_FP(df.actual_label.values, df.predicted_RF.values))
print('TN:', voronetskyi_find_TN(df.actual_label.values, df.predicted_RF.values))


def voronetskyi_find_conf_matrix_values(y_true, y_pred):
    TP = voronetskyi_find_TP(y_true, y_pred)
    FN = voronetskyi_find_FN(y_true, y_pred)
    FP = voronetskyi_find_FP(y_true, y_pred)
    TN = voronetskyi_find_TN(y_true, y_pred)
    return TP, FN, FP, TN


def voronetskyi_confusion_matrix(y_true, y_pred):
    TP, FN, FP, TN = voronetskyi_find_conf_matrix_values(y_true, y_pred)
    return np.array([[TN, FP], [FN, TP]])


print("\nvoronetskyi_confusion_matrix RF:\n",
      voronetskyi_confusion_matrix(df.actual_label.values, df.predicted_RF.values))

assert np.array_equal(voronetskyi_confusion_matrix(df.actual_label.values, df.predicted_RF.values),
                      confusion_matrix(df.actual_label.values, df.predicted_RF.values)), \
    'voronetskyi_confusion_matrix() is not correct for RF'
assert np.array_equal(voronetskyi_confusion_matrix(df.actual_label.values, df.predicted_LR.values),
                      confusion_matrix(df.actual_label.values, df.predicted_LR.values)), \
    'voronetskyi_confusion_matrix() is not correct for LR'


def voronetskyi_accuracy_score(y_true, y_pred):
    # частка правильно спрогнозованих вибірок
    TP, FN, FP, TN = voronetskyi_find_conf_matrix_values(y_true, y_pred)
    return (TP + TN) / (TP + FN + FP + TN)


def voronetskyi_recall_score(y_true, y_pred):
    # частка позитивних вибірок, що спрогнозовані правильно
    TP, FN, FP, TN = voronetskyi_find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FN)


def voronetskyi_precision_score(y_true, y_pred):
    # частка спрогнозованих позитивних, які дійсно позитивні
    TP, FN, FP, TN = voronetskyi_find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FP)


def voronetskyi_f1_score(y_true, y_pred):
    recall = voronetskyi_recall_score(y_true, y_pred)
    precision = voronetskyi_precision_score(y_true, y_pred)
    return 2 * (precision * recall) / (precision + recall)


y_true = df.actual_label.values
# Перевірка власних функцій проти sklearn (np.isclose — через похибку float)
for name, mine, ref in [('accuracy', voronetskyi_accuracy_score, accuracy_score),
                        ('recall', voronetskyi_recall_score, recall_score),
                        ('precision', voronetskyi_precision_score, precision_score),
                        ('f1', voronetskyi_f1_score, f1_score)]:
    for model in ['RF', 'LR']:
        y_pred = df['predicted_' + model].values
        assert np.isclose(mine(y_true, y_pred), ref(y_true, y_pred)), \
            'voronetskyi_%s_score failed on %s' % (name, model)

print('\nAccuracy RF: %.3f' % voronetskyi_accuracy_score(y_true, df.predicted_RF.values))
print('Accuracy LR: %.3f' % voronetskyi_accuracy_score(y_true, df.predicted_LR.values))
print('Recall RF: %.3f' % voronetskyi_recall_score(y_true, df.predicted_RF.values))
print('Recall LR: %.3f' % voronetskyi_recall_score(y_true, df.predicted_LR.values))
print('Precision RF: %.3f' % voronetskyi_precision_score(y_true, df.predicted_RF.values))
print('Precision LR: %.3f' % voronetskyi_precision_score(y_true, df.predicted_LR.values))
print('F1 RF: %.3f' % voronetskyi_f1_score(y_true, df.predicted_RF.values))
print('F1 LR: %.3f' % voronetskyi_f1_score(y_true, df.predicted_LR.values))

# Порівняння порогів
for th in [0.5, 0.25]:
    y_pred = (df.model_RF >= th).astype('int').values
    print('\nscores with threshold = %.2f' % th)
    print('Accuracy RF: %.3f' % voronetskyi_accuracy_score(y_true, y_pred))
    print('Recall RF: %.3f' % voronetskyi_recall_score(y_true, y_pred))
    print('Precision RF: %.3f' % voronetskyi_precision_score(y_true, y_pred))
    print('F1 RF: %.3f' % voronetskyi_f1_score(y_true, y_pred))

# ROC-криві
fpr_RF, tpr_RF, thresholds_RF = roc_curve(y_true, df.model_RF.values)
fpr_LR, tpr_LR, thresholds_LR = roc_curve(y_true, df.model_LR.values)

plt.figure()
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF')
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR')
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()

auc_RF = roc_auc_score(y_true, df.model_RF.values)
auc_LR = roc_auc_score(y_true, df.model_LR.values)
print('\nAUC RF: %.3f' % auc_RF)
print('AUC LR: %.3f' % auc_LR)

plt.figure()
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF AUC: %.3f' % auc_RF)
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR AUC: %.3f' % auc_LR)
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
