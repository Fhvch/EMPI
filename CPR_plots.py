# Комплексна практична робота. Візуалізація результатів
# Виконав: Воронецький Данило, група ТЦР-42
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('software_metrics.csv')

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Емпіричний аналіз метрик програмного забезпечення', fontsize=16, fontweight='bold')

# 1: Boxplot — ефективність Code Review
sns.boxplot(data=df, x='code_review', y='bugs_after', hue='code_review',
            palette='Set2', legend=False, ax=axes[0, 0])
axes[0, 0].set_title('1. Розподіл багів після релізу (з Code Review та без)', fontsize=12)
axes[0, 0].set_xlabel('Використання Code Review')
axes[0, 0].set_ylabel('Кількість багів (bugs_after)')

# 2: Лінійна регресія — час виконання від LOC
sns.regplot(data=df, x='loc', y='exec_time_ms', color='#2b5c8f',
            scatter_kws={'s': 60, 'alpha': 0.8}, ax=axes[0, 1])
axes[0, 1].set_title('2. Залежність часу виконання від розміру коду (LOC)', fontsize=12)
axes[0, 1].set_xlabel('Рядки коду (LOC)')
axes[0, 1].set_ylabel('Час виконання (мс)')

# 3: Діаграма розсіювання — складність vs баги, команди, покриття
sns.scatterplot(data=df, x='cyclomatic_complexity', y='bugs_before', hue='team',
                size='test_coverage', sizes=(50, 250), palette='viridis', ax=axes[1, 0])
axes[1, 0].set_title('3. Вплив складності та покриття тестами на баги', fontsize=12)
axes[1, 0].set_xlabel('Цикломатична складність')
axes[1, 0].set_ylabel('Кількість багів до релізу')
axes[1, 0].legend(title='Команда / Покриття (%)', bbox_to_anchor=(1.02, 1), loc='upper left')

# 4: Теплова карта кореляцій
numeric_cols = ['loc', 'cyclomatic_complexity', 'test_coverage',
                'bugs_before', 'bugs_after', 'exec_time_ms']
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap='coolwarm',
            vmin=-1, vmax=1, cbar=True, ax=axes[1, 1])
axes[1, 1].set_title('4. Матриця кореляцій метрик ПЗ', fontsize=12)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('empirical_analysis_plots.png', dpi=300)
plt.show()
