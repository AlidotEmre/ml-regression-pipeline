import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

df = pd.read_excel('Project Dataset & Instructions(1).xlsx', sheet_name='Data')

labeled   = df[df['Y'].notna()].copy()
unlabeled = df[df['Y'].isna()].copy()

features = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']
X      = labeled[features].values
y      = labeled['Y'].values
X_pred = unlabeled[features].values


print("=== Dataset Summary ===")
print(f"Labeled samples  : {len(labeled)}")
print(f"Unlabeled samples: {len(unlabeled)}")
print(f"\nY Statistics:")
print(labeled['Y'].describe())

print("\n=== Feature Correlations with Y ===")
for col in features:
    r = np.corrcoef(labeled[col], y)[0, 1]
    print(f"  {col}: {r:.3f}")

print("\n=== Y Distribution ===")
print(f"  Y < 0        : {(labeled['Y'] < 0).sum()} samples")
print(f"  0 <= Y < 500 : {((labeled['Y'] >= 0) & (labeled['Y'] < 500)).sum()} samples")
print(f"  500-2000     : {((labeled['Y'] >= 500) & (labeled['Y'] < 2000)).sum()} samples")
print(f"  Y >= 2000    : {(labeled['Y'] >= 2000).sum()} samples")
print(f"\n  x1 <= 10 samples with Y > 2000: "
      f"{((labeled['x1'] <= 10) & (labeled['Y'] > 2000)).sum()} / "
      f"{(labeled['x1'] <= 10).sum()} (x1<=10 total)")


def add_features(arr):
    """Add x2*x3/x1 interaction and x1-extreme indicator."""
    df_tmp = pd.DataFrame(arr, columns=features)
    df_tmp['x2x3_x1'] = df_tmp['x2'] * df_tmp['x3'] / (df_tmp['x1'].abs() + 1e-8)
    df_tmp['x1_flag']  = (df_tmp['x1'] <= 10).astype(float)
    return df_tmp.values

X_eng      = add_features(X)
X_pred_eng = add_features(X_pred)

print("\n=== Engineered Feature Correlations with Y ===")
eng_names = features + ['x2x3_x1', 'x1_flag']
for i, col in enumerate(eng_names):
    r = np.corrcoef(X_eng[:, i], y)[0, 1]
    print(f"  {col}: {r:.3f}")


def signed_log(arr):
    return np.sign(arr) * np.log1p(np.abs(arr))

def signed_exp(arr):
    return np.sign(arr) * np.expm1(np.abs(arr))

y_log = signed_log(y)


kf = KFold(n_splits=5, shuffle=True, random_state=42)

def cv_metrics(model, X_cv, y_cv, log_target=False):
    """5-fold CV; if log_target=True inverse-transforms predictions."""
    r2_s, rmse_s, mae_s = [], [], []
    for tr, val in kf.split(X_cv):
        model.fit(X_cv[tr], y_cv[tr])
        p = model.predict(X_cv[val])
        y_true = y[val] if log_target else y_cv[val]
        if log_target:
            p = signed_exp(p)
        r2_s.append(r2_score(y_true, p))
        rmse_s.append(np.sqrt(mean_squared_error(y_true, p)))
        mae_s.append(mean_absolute_error(y_true, p))
    return np.mean(r2_s), np.mean(rmse_s), np.mean(mae_s)

def cv_two_stage(X_cv, y_cv, kf):
    """CV for two-stage RF: extreme (x1<=10) and normal groups trained separately."""
    r2_s, rmse_s, mae_s = [], [], []
    for tr, val in kf.split(X_cv):
        X_tr, X_val = X_cv[tr], X_cv[val]
        y_tr, y_val = y_cv[tr], y_cv[val]

        ext_tr = X_tr[:, 0] <= 10
        nrm_tr = ~ext_tr
        ext_val = X_val[:, 0] <= 10
        nrm_val = ~ext_val

        p = np.zeros(len(y_val))

        if ext_tr.sum() >= 2:
            m_ext = RandomForestRegressor(n_estimators=300, random_state=42)
            m_ext.fit(X_tr[ext_tr], y_tr[ext_tr])
            if ext_val.sum() > 0:
                p[ext_val] = m_ext.predict(X_val[ext_val])

        if nrm_tr.sum() >= 2:
            m_nrm = RandomForestRegressor(n_estimators=300, random_state=42)
            m_nrm.fit(X_tr[nrm_tr], y_tr[nrm_tr])
            if nrm_val.sum() > 0:
                p[nrm_val] = m_nrm.predict(X_val[nrm_val])

        r2_s.append(r2_score(y_val, p))
        rmse_s.append(np.sqrt(mean_squared_error(y_val, p)))
        mae_s.append(mean_absolute_error(y_val, p))
    return np.mean(r2_s), np.mean(rmse_s), np.mean(mae_s)


baseline_models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression':  Ridge(alpha=10),
    'Lasso Regression':  Lasso(alpha=10),
    'Random Forest':     RandomForestRegressor(n_estimators=500, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(
                             n_estimators=300, learning_rate=0.05,
                             max_depth=4, random_state=42),
    'Polynomial+Ridge':  Pipeline([
                             ('poly',   PolynomialFeatures(degree=2, include_bias=False)),
                             ('scaler', StandardScaler()),
                             ('ridge',  Ridge(alpha=100))
                         ]),
}

print("\n=== BASELINE: 5-Fold CV Results (Original Models) ===")
print(f"{'Model':<25} {'CV R2':>8} {'CV RMSE':>10} {'CV MAE':>10}")
print("-" * 60)

for name, model in baseline_models.items():
    r2, rmse, mae = cv_metrics(model, X, y)
    print(f"{name:<25} {r2:>8.4f} {rmse:>10.2f} {mae:>10.2f}")


enhanced_configs = {
    'RF + Log + FeatEng':    (RandomForestRegressor(n_estimators=500, random_state=42),
                              X_eng, y_log, True),
    'ExtraTrees + Log + FE': (ExtraTreesRegressor(n_estimators=500, random_state=42),
                              X_eng, y_log, True),
    'GB + Log + FeatEng':    (GradientBoostingRegressor(
                                  n_estimators=200, learning_rate=0.05,
                                  max_depth=3, subsample=0.8, random_state=42),
                              X_eng, y_log, True),
    'RF + FeatEng (no log)': (RandomForestRegressor(n_estimators=500, random_state=42),
                              X_eng, y, False),
}

print("\n=== ENHANCED: 5-Fold CV Results (Log-Transform + Feature Engineering) ===")
print(f"{'Model':<28} {'CV R2':>8} {'CV RMSE':>10} {'CV MAE':>10}")
print("-" * 63)

enhanced_results = {}
for name, (model, X_cv, y_cv, log_t) in enhanced_configs.items():
    r2, rmse, mae = cv_metrics(model, X_cv, y_cv, log_target=log_t)
    enhanced_results[name] = {'r2': r2, 'rmse': rmse, 'mae': mae}
    print(f"{name:<28} {r2:>8.4f} {rmse:>10.2f} {mae:>10.2f}")

# Two-stage model
print("\n=== TWO-STAGE MODEL (x1<=10 extreme / x1>10 normal) ===")
extreme_mask = labeled['x1'].values <= 10
print(f"  Extreme group (x1<=10): {extreme_mask.sum()} samples  "
      f"| Y>2000 in group: {((labeled['x1']<=10) & (labeled['Y']>2000)).sum()}")
print(f"  Normal  group (x1>10) : {(~extreme_mask).sum()} samples")

r2_ts, rmse_ts, mae_ts = cv_two_stage(X_eng, y, kf)
enhanced_results['Two-Stage RF'] = {'r2': r2_ts, 'rmse': rmse_ts, 'mae': mae_ts}
print(f"\n{'Two-Stage RF':<28} {r2_ts:>8.4f} {rmse_ts:>10.2f} {mae_ts:>10.2f}")


print("\n=== ENHANCED: Train-Set (In-Sample) Results ===")
print(f"{'Model':<28} {'Train R2':>10} {'Train RMSE':>12}")
print("-" * 55)

for name, (model, X_cv, y_cv, log_t) in enhanced_configs.items():
    model.fit(X_cv, y_cv)
    p = model.predict(X_cv)
    if log_t:
        p = signed_exp(p)
        y_true = y
    else:
        y_true = y_cv
    print(f"{name:<28} {r2_score(y_true, p):>10.4f} "
          f"{np.sqrt(mean_squared_error(y_true, p)):>12.2f}")

# Two-stage in-sample
rf_ext = RandomForestRegressor(n_estimators=500, random_state=42)
rf_nrm = RandomForestRegressor(n_estimators=500, random_state=42)
ext_mask = X_eng[:, 0] <= 10
rf_ext.fit(X_eng[ext_mask],  y[ext_mask])
rf_nrm.fit(X_eng[~ext_mask], y[~ext_mask])
p_ts = np.zeros(len(y))
p_ts[ext_mask]  = rf_ext.predict(X_eng[ext_mask])
p_ts[~ext_mask] = rf_nrm.predict(X_eng[~ext_mask])
print(f"{'Two-Stage RF':<28} {r2_score(y, p_ts):>10.4f} "
      f"{np.sqrt(mean_squared_error(y, p_ts)):>12.2f}")


best_name = min(enhanced_results, key=lambda k: enhanced_results[k]['mae'])
best_mae  = enhanced_results[best_name]['mae']

print(f"\n=== Best Model by CV MAE: {best_name} (MAE={best_mae:.2f}) ===")

if best_name == 'Two-Stage RF':
    final_preds = p_ts.copy()
    # Re-predict for unlabeled
    ext_pred = X_pred_eng[:, 0] <= 10
    final_preds_unlabeled = np.zeros(len(X_pred_eng))
    final_preds_unlabeled[ext_pred]  = rf_ext.predict(X_pred_eng[ext_pred])
    final_preds_unlabeled[~ext_pred] = rf_nrm.predict(X_pred_eng[~ext_pred])
    final_preds = final_preds_unlabeled
else:
    model_cfg = enhanced_configs[best_name]
    best_model, X_cv, y_cv, log_t = model_cfg
    best_model.fit(X_cv, y_cv)
    raw = best_model.predict(X_pred_eng)
    final_preds = signed_exp(raw) if log_t else raw


# Also generate original RF predictions for comparison
rf_orig = RandomForestRegressor(n_estimators=500, random_state=42)
rf_orig.fit(X, y)
preds_orig = rf_orig.predict(X_pred)

rf_log = RandomForestRegressor(n_estimators=500, random_state=42)
rf_log.fit(X_eng, y_log)
preds_log = signed_exp(rf_log.predict(X_pred_eng))

ext_pred_mask = X_pred_eng[:, 0] <= 10
preds_ts = np.zeros(len(X_pred_eng))
preds_ts[ext_pred_mask]  = rf_ext.predict(X_pred_eng[ext_pred_mask])
preds_ts[~ext_pred_mask] = rf_nrm.predict(X_pred_eng[~ext_pred_mask])

print(f"\n=== Prediction Comparison (Samples 101–120) ===")
print(f"{'Sample':>8} {'Original RF':>13} {'RF+Log+FE':>12} {'Two-Stage':>12} {'BEST':>12}")
print("-" * 62)
for i, sno in enumerate(unlabeled['SampleNo'].values):
    marker = " <--" if abs(final_preds[i] - preds_orig[i]) > 100 else ""
    print(f"{int(sno):>8} {preds_orig[i]:>13.2f} {preds_log[i]:>12.2f} "
          f"{preds_ts[i]:>12.2f} {final_preds[i]:>12.2f}{marker}")

pred_df = pd.DataFrame({
    'SampleNo': unlabeled['SampleNo'].values,
    'Y_pred':   np.round(final_preds, 2)
})

pred_df[['Y_pred']].to_csv('predictions.csv', index=False, header=False)
print(f"\nSaved: predictions.csv  (model: {best_name})")
print("\nDone.")

#x6= ~3 x x3 lineer correlation