import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score

out = Path('vail_charts')
out.mkdir(exist_ok=True)

df = pd.read_csv('vail_model_data.csv')
df['date'] = pd.to_datetime(df['month'])
df = df.sort_values('date').reset_index(drop=True)

# Chart 1: Lodging revenue over time
# Identify complete November-April seasons in the lowest snowfall quartile.
df['season_year'] = df['date'].dt.year - (df['month_num'] < 5).astype(int)
winter = df[df['ski_season'] == 1]
season_snow = winter.groupby('season_year')['new_snow'].agg(['sum', 'count'])
season_snow = season_snow[season_snow['count'] == 6]
low_snow = season_snow[season_snow['sum'] <= season_snow['sum'].quantile(0.25)]

plt.figure(figsize=(12, 5))
plt.plot(df['date'], df['lodging_revenue'] / 1e6, label='Monthly revenue')
for i, year in enumerate(low_snow.index):
    plt.axvspan(pd.Timestamp(year, 11, 1), pd.Timestamp(year + 1, 5, 1),
                color='gray', alpha=0.18,
                label='Low-snow season' if i == 0 else None)
plt.title('Vail Monthly Lodging Revenue')
plt.xlabel('Year')
plt.ylabel('Estimated Revenue ($ Millions)')
plt.legend()
plt.tight_layout()
plt.savefig(out / '01_revenue_over_time.png', dpi=250)
plt.close()

# Chart 2: Snowfall vs. lodging revenue
stages = {'Early (Nov-Dec)': [11, 12], 'Peak (Jan-Mar)': [1, 2, 3],
          'Late (Apr)': [4], 'Off-season (May-Oct)': [5, 6, 7, 8, 9, 10]}
plt.figure(figsize=(9, 5.5))
for stage, months in stages.items():
    data = df[df['month_num'].isin(months)]
    plt.scatter(data['new_snow'], data['lodging_revenue'] / 1e6,
                label=stage, alpha=0.7)
plt.title('Monthly Snowfall and Lodging Revenue')
plt.xlabel('Estimated New Snow (Inches)')
plt.ylabel('Estimated Revenue ($ Millions)')
plt.legend()
plt.tight_layout()
plt.savefig(out / '02_snowfall_vs_revenue.png', dpi=250)
plt.close()

# Chart 3: Correlation heatmap
cols = {'lodging_revenue': 'Revenue', 'new_snow': 'New snow',
        'avg_snow_depth': 'Snow depth', 'peak_swe': 'Peak SWE',
        'big_storm_days': 'Storm days', 'last_month_snow': 'Prior snow',
        'avg_temp': 'Temperature', 'ski_season': 'Ski season', 'covid': 'COVID'}
correlation = df[list(cols)].rename(columns=cols).corr()
plt.figure(figsize=(9, 7))
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f', vmin=-1, vmax=1)
plt.title('Correlation Between Lodging and Snow Variables')
plt.tight_layout()
plt.savefig(out / '03_correlation_heatmap.png', dpi=250)
plt.close()

# Train models using older months and test on recent months.
df['year_index'] = df['date'].dt.year - 2010 + (df['date'].dt.month - 1) / 12
snow_cols = ['new_snow', 'avg_snow_depth', 'peak_swe', 'big_storm_days', 'last_month_snow']
months = pd.get_dummies(df['month_num'], prefix='m', dtype=int)
X = pd.concat([df[snow_cols], months, df[['covid', 'year_index']]], axis=1)
y = df['lodging_revenue']
test = df['date'] >= '2024-05-01'
X_train, X_test = X[~test], X[test]
y_train, y_test = y[~test], y[test]
cv = TimeSeriesSplit(n_splits=5)

# Scale features and revenue for Ridge and SVR, as in the model script.
ridge = Pipeline([('scale', StandardScaler()),
                  ('model', TransformedTargetRegressor(regressor=Ridge(), transformer=StandardScaler()))])
rf = RandomForestRegressor(random_state=42)
svr = Pipeline([('scale', StandardScaler()),
                ('model', TransformedTargetRegressor(regressor=SVR(kernel='rbf'), transformer=StandardScaler()))])

models = {
    'Ridge': GridSearchCV(ridge, {'model__regressor__alpha': np.logspace(-2, 3, 11)},
                          cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1),
    'Random Forest': GridSearchCV(rf, {'n_estimators': [100, 300, 500],
                                      'max_depth': [3, 5, 8, None], 'min_samples_leaf': [1, 2, 5]},
                                  cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1),
    'SVR': GridSearchCV(svr, {'model__regressor__C': [0.1, 1, 10, 100, 1000],
                             'model__regressor__gamma': [0.001, 0.01, 0.1, 'scale']},
                       cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1)
}

results = []
predictions = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    predictions[name] = predicted
    results.append({'Model': name, 'MAE': mean_absolute_error(y_test, predicted),
                    'R2': r2_score(y_test, predicted)})
results = pd.DataFrame(results).set_index('Model')

# Chart 4: Model comparison
ax = (results['MAE'] / 1e6).plot(kind='bar', figsize=(8, 4.5), rot=0)
ax.bar_label(ax.containers[0], fmt='%.2f', padding=4)
ax.set_ylim(0, (results['MAE'] / 1e6).max() * 1.2)
plt.title('Mean Absolute Error (Lower Is Better)')
plt.ylabel('MAE ($ Millions)')
plt.tight_layout()
plt.savefig(out / '04a_model_mae.png', dpi=250)
plt.close()

ax = results['R2'].plot(kind='bar', figsize=(8, 4.5), rot=0)
ax.bar_label(ax.containers[0], fmt='%.3f', padding=4)
ax.margins(y=0.2)
plt.title('Test R² (Higher Is Better)')
plt.ylabel('R²')
plt.tight_layout()
plt.savefig(out / '04b_model_r2.png', dpi=250)
plt.close()

# Chart 5: Random Forest feature importance
best_rf = models['Random Forest'].best_estimator_
importance = pd.Series(best_rf.feature_importances_ * 100, index=X.columns)
labels = cols.copy()
labels['year_index'] = 'Year trend'
for month in range(1, 13):
    labels[f'm_{month}'] = pd.Timestamp(2020, month, 1).strftime('%B')
importance = importance.rename(index=labels).sort_values()
importance.plot(kind='barh', figsize=(9, 7))
plt.title('Random Forest Feature Importance')
plt.xlabel('Impurity-Based Importance (%)')
plt.tight_layout()
plt.savefig(out / '05_feature_importance.png', dpi=250)
plt.close()

# Chart 6: Actual vs. predicted revenue for the model with lowest test MAE.
best_model = results['MAE'].idxmin()
plt.figure(figsize=(10, 5))
plt.plot(df.loc[test, 'date'], y_test / 1e6, marker='o', label='Actual')
plt.plot(df.loc[test, 'date'], predictions[best_model] / 1e6,
         marker='o', linestyle='--', label='Predicted')
plt.title(f'{best_model}: Predicted vs. Actual Lodging Revenue')
plt.xlabel('Test Months')
plt.ylabel('Estimated Revenue ($ Millions)')
plt.legend()
plt.tight_layout()
plt.savefig(out / '06_predicted_vs_actual.png', dpi=250)
plt.close()
