import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_log_error
from sklearn.model_selection import KFold

train_raw = pd.read_csv("train.csv")
test_raw = pd.read_csv("test.csv")

pct_div = 100.0 if train_raw['pct_code_in_first_commit'].max() > 1.0 else 1.0

def make_features(df, pct_div=1.0):
    df = df.copy()
    mapping = {'frequent': 2.5, 'daily': 1.0, 'sporadic': 0.2}
    df['commit_freq'] = df['commit_cadence'].map(mapping).fillna(1.0)
    df['commits'] = df['num_commits'] * df['commit_freq']
    df['coding_intensity'] = df['active_commit_days'] * df['commit_freq']
    df['total_churn'] = df['lines_added_total'] + df['lines_deleted_total']
    df['lines_per_day'] = df['lines_added_total'] / (df['active_commit_days'] + 1)
    df['commits_per_day'] = df['num_commits'] / (df['active_commit_days'] + 1)
    df['effort_proxy'] = np.log1p(df['total_churn']) * np.log1p(df['commits'])

    pct = df['pct_code_in_first_commit'].fillna(0.0) / pct_div

    df['test'] = (df['lines_of_code'] * (1 - pct)) + df['lines_deleted_total']
    df['active_ratio'] = df['active_commit_days'] / (df['project_span_days'] + 1)

    is_fake = ((df['is_forked_from_template'] == 1) | (df['is_clone_or_tutorial'] == 1)).astype(int)
    df['is_fake_repo'] = is_fake
    df['fake_x_commits'] = is_fake * np.log1p(df['commits'])
    df['fake_x_lines'] = is_fake * np.log1p(df['lines_of_code'])

    is_single_push = (pct >= 0.95).astype(int)
    df['single_push_original'] = is_single_push * (1 - df['is_fake_repo']) * np.log1p(df['lines_of_code'])
    df['single_push_files'] = is_single_push * (1 - df['is_fake_repo']) * df['num_source_files']

    df['real_code_lines'] = np.where(
        df['is_fake_repo'] == 1,
        df['lines_of_code'] * (1 - pct),
        df['lines_of_code']
    )

    bool_cols = ['is_forked_from_template', 'is_clone_or_tutorial', 'has_backend', 'url_is_live', 'has_custom_art']
    for col in bool_cols:
        df[col] = df[col].fillna(0).astype(int)

    df['is_big_single_push'] = ((pct >= 0.90) & (df['lines_of_code'] >= 15000)).astype(int)
    df['assets_x_loc'] = np.log1p(df['asset_size_mb'].fillna(0)) * np.log1p(df['lines_of_code'].fillna(0))
    df['loc_per_active_day'] = df['lines_of_code'] / (df['active_commit_days'] + 1)
    df['loc_per_commit'] = df['lines_of_code'] / (df['num_commits'] + 1)

    df['is_loc_zero'] = (df['lines_of_code'].fillna(0) == 0).astype(int)
    df['is_first_commit_nan'] = df['pct_code_in_first_commit'].isna().astype(int)

    df['fork_real_work'] = df['is_fake_repo'] * np.log1p(df['active_commit_days']) * np.log1p(df['num_commits'])

    return df

df = make_features(train_raw, pct_div)
test_df = make_features(test_raw, pct_div)

s1_f = [
    'real_code_lines', 'commit_freq', 'commits', 'url_is_live', 'effort_proxy',
    'is_fake_repo', 'single_push_original', 'single_push_files', 'coding_intensity',
    'total_churn', 'lines_per_day', 'commits_per_day', 'test', 'active_ratio',
    'fake_x_commits', 'fake_x_lines', 'is_forked_from_template',
    'is_clone_or_tutorial', 'has_backend', 'has_custom_art', 'fork_real_work'
]

s2_f = [
    'readme_word_count', 'churn_ratio', 'readme_num_images', 'description_word_count',
    'lines_of_code', 'active_commit_days', 'readme_num_headings', 'avg_commit_msg_length',
    'num_source_files', 'stars', 'num_internal_pages', 'project_category',
    'pct_code_in_first_commit', 'asset_size_mb', 'is_big_single_push',
    'median_lines_per_commit', 'assets_x_loc', 'loc_per_active_day', 'loc_per_commit',
    'num_image_files', 'avg_file_length', 'pct_generic_commit_msgs',
    'max_dir_depth', 'project_span_days', 'is_loc_zero', 'is_first_commit_nan'
]

s1_f = [c for c in s1_f if c in df.columns]
s2_f = [c for c in s2_f if c in df.columns]

df_clean = df.dropna(subset=['hours_spent']).copy()

X = pd.get_dummies(df_clean[s1_f + s2_f], columns=['project_category'], dtype=int).fillna(0)
y = df_clean['hours_spent'].reset_index(drop=True)
X = X.reset_index(drop=True)

test_X = pd.get_dummies(test_df[s1_f + s2_f], columns=['project_category'], dtype=int).fillna(0)
test_X = test_X.reindex(columns=X.columns, fill_value=0)

outer_kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_s1_preds = np.zeros(len(X))
oof_final_preds = np.zeros(len(X))
test_final_preds = np.zeros(len(test_X))

ALPHA = 0.95

for fold, (tr_idx, va_idx) in enumerate(outer_kf.split(X)):
    X_tr, y_tr_raw = X.iloc[tr_idx], y.iloc[tr_idx]
    X_va = X.iloc[va_idx]
    y_tr = np.log1p(y_tr_raw)

    inner_kf = KFold(n_splits=4, shuffle=True, random_state=100 + fold)
    tr_s1_oof = np.zeros(len(X_tr))
    tr_s1_unc = np.zeros(len(X_tr))

    for in_tr, in_oof in inner_kf.split(X_tr):
        m = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, random_state=fold, n_jobs=-1)
        m.fit(X_tr[s1_f].iloc[in_tr], y_tr.iloc[in_tr])
        trees = np.array([t.predict(X_tr[s1_f].iloc[in_oof].values) for t in m.estimators_])
        tr_s1_oof[in_oof] = np.mean(trees, axis=0)
        tr_s1_unc[in_oof] = np.std(trees, axis=0)

    s1 = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, random_state=fold, n_jobs=-1)
    s1.fit(X_tr[s1_f], y_tr)

    va_trees = np.array([t.predict(X_va[s1_f].values) for t in s1.estimators_])
    va_s1 = np.mean(va_trees, axis=0)
    va_unc = np.std(va_trees, axis=0)

    te_trees = np.array([t.predict(test_X[s1_f].values) for t in s1.estimators_])
    te_s1 = np.mean(te_trees, axis=0)
    te_unc = np.std(te_trees, axis=0)

    X_tr2 = X_tr.copy()
    X_tr2["hour_preds"] = tr_s1_oof
    X_tr2["stage1_uncertainty"] = tr_s1_unc

    X_va2 = X_va.copy()
    X_va2["hour_preds"] = va_s1
    X_va2["stage1_uncertainty"] = va_unc

    X_te2 = test_X.copy()
    X_te2["hour_preds"] = te_s1
    X_te2["stage1_uncertainty"] = te_unc

    reviewer1 = HistGradientBoostingRegressor(
        loss="squared_error",
        max_depth=5,
        min_samples_leaf=10,
        learning_rate=0.03,
        max_iter=300,
        l2_regularization=5.0,
        random_state=fold
    )
    reviewer1.fit(X_tr2, y_tr - tr_s1_oof)

    reviewer2 = RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=4, random_state=fold, n_jobs=-1)
    reviewer2.fit(X_tr2, y_tr - tr_s1_oof)

    va_gap = 0.6 * reviewer1.predict(X_va2) + 0.4 * reviewer2.predict(X_va2)
    te_gap = 0.6 * reviewer1.predict(X_te2) + 0.4 * reviewer2.predict(X_te2)

    oof_s1_preds[va_idx] = va_s1
    oof_final_preds[va_idx] = va_s1 + ALPHA * va_gap
    test_final_preds += (te_s1 + ALPHA * te_gap) / 5.0

    fold_rmsle = root_mean_squared_log_error(y.iloc[va_idx], np.expm1(np.clip(oof_final_preds[va_idx], 0, None)))
    #print(f"Fold {fold + 1} RMSLE: {fold_rmsle:.5f}")

oof_hours = np.expm1(np.clip(oof_final_preds, 0, None))
#print("RMSLE: ", root_mean_squared_log_error(y, oof_hours))

output = pd.DataFrame({
    "project_id": test_raw["project_id"],
    "hours_spent": np.expm1(np.clip(test_final_preds, 0, None))
})
output.to_csv("predictions.csv", index=False)