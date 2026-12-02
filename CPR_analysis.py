# Комплексна практична робота. Емпіричний аналіз впливу метрик коду
# та інженерних практик на якість програмного забезпечення
# Виконав: Воронецький Данило, група ТЦР-42
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm

df = pd.read_csv('software_metrics.csv')

print("--- 1. ОПИСОВА СТАТИСТИКА ТА ВИКИДИ ---")
desc = df[['loc', 'bugs_before']].agg(['mean', 'median', 'std', 'min', 'max']).round(2)
print(desc)

# Пошук викидів за IQR для LOC
Q1 = df['loc'].quantile(0.25)
Q3 = df['loc'].quantile(0.75)
IQR = Q3 - Q1
upper = Q3 + 1.5 * IQR
outliers = df[df['loc'] > upper]
print(f"\nQ1 = {Q1}, Q3 = {Q3}, IQR = {IQR}, верхня межа = {upper}")
print(f"Викиди за LOC: {outliers['module_id'].tolist()} "
      f"(LOC = {outliers['loc'].tolist()}, bugs_before = {outliers['bugs_before'].tolist()})")

print("\n--- 2. КОРЕЛЯЦІЙНИЙ АНАЛІЗ ---")
corr_comp, p_comp = stats.pearsonr(df['cyclomatic_complexity'], df['bugs_before'])
corr_cov, p_cov = stats.pearsonr(df['test_coverage'], df['bugs_before'])
print(f"Складність vs Баги (Пірсон):        r   = {corr_comp:.4f}, p-value = {p_comp:.2e}")
print(f"Покриття тестами vs Баги (Пірсон):  r   = {corr_cov:.4f}, p-value = {p_cov:.2e}")
# Перевірка стійкості до викидів: рангова кореляція Спірмена
rho_comp, ps_comp = stats.spearmanr(df['cyclomatic_complexity'], df['bugs_before'])
rho_cov, ps_cov = stats.spearmanr(df['test_coverage'], df['bugs_before'])
print(f"Складність vs Баги (Спірмен):       rho = {rho_comp:.4f}, p-value = {ps_comp:.2e}")
print(f"Покриття тестами vs Баги (Спірмен): rho = {rho_cov:.4f}, p-value = {ps_cov:.2e}")

print("\n--- 3. ПЕРЕВІРКА ГІПОТЕЗИ (ЕФЕКТИВНІСТЬ CODE REVIEW) ---")
with_review = df[df['code_review'] == 'Yes']['bugs_after']
no_review = df[df['code_review'] == 'No']['bugs_after']
print(f"Обсяг вибірок: Yes = {len(with_review)}, No = {len(no_review)}")
print(f"Shapiro-Wilk (нормальність): Yes p = {stats.shapiro(with_review).pvalue:.4f}, "
      f"No p = {stats.shapiro(no_review).pvalue:.4f}")

# Непараметричний тест Манна-Вітні (мала вибірка, є викиди)
u_stat, p_val_review = stats.mannwhitneyu(with_review, no_review, alternative='two-sided')
print(f"Медіана багів (з Code Review):   {with_review.median()}")
print(f"Медіана багів (без Code Review): {no_review.median()}")
print(f"Середнє багів (з / без):         {with_review.mean():.2f} / {no_review.mean():.2f}")
print(f"U-статистика = {u_stat}, p-value = {p_val_review:.4f}")
t_stat, p_t = stats.ttest_ind(with_review, no_review, equal_var=False)
print(f"t-критерій Велча (для порівняння): t = {t_stat:.3f}, p-value = {p_t:.4f}")
# Додатково: яка частка дефектів залишилась після релізу в кожній групі
for g, part in df.groupby('code_review'):
    print(f"Група {g}: середній LOC = {part['loc'].mean():.1f}, "
          f"bugs_after / bugs_before = {part['bugs_after'].sum()}/{part['bugs_before'].sum()} "
          f"= {part['bugs_after'].sum() / part['bugs_before'].sum():.2f}")
if p_val_review < 0.05:
    print("Висновок: різниця у bugs_after статистично значуща (alpha = 0.05).")
else:
    print("Висновок: статистично значущої різниці не виявлено (alpha = 0.05).")

print("\n--- 4. РЕГРЕСІЙНА МОДЕЛЬ (ЧАС ВИКОНАННЯ ВІД LOC) ---")
X = sm.add_constant(df['loc'])
y = df['exec_time_ms']
model = sm.OLS(y, X).fit()
print(f"R-squared: {model.rsquared:.4f}")
print(f"Формула: exec_time_ms = {model.params['const']:.2f} + {model.params['loc']:.4f} * LOC")
print(f"p-value коефіцієнта LOC: {model.pvalues['loc']:.2e}")
print(f"Прогноз для модуля 1000 LOC: {model.predict([[1, 1000]])[0]:.1f} мс")
