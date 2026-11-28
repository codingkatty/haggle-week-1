import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_predict

df = pd.read_csv("train.csv")

def make_features(df):
    mapping = {'frequent': 2.5, 'daily': 1.0, 'sporadic': 0.2}
    df['commit_freq'] = df['commit_cadence'].map(mapping).fillna(1.0)
    df['commits'] = df['num_commits'] * df['commit_freq']
    df['coding_intensity'] = df['active_commit_days'] * df['commit_freq']
    df['total_churn'] = df['lines_added_total'] + df['lines_deleted_total']
    df['lines_per_day'] = df['lines_added_total'] / (df['active_commit_days'] + 1)
    df['commits_per_day'] = df['num_commits'] / (df['active_commit_days'] + 1)
    df['effort_proxy'] = np.log1p(df['total_churn']) * np.log1p(df['commits'])

    pct_raw = df['pct_code_in_first_commit'].fillna(0.0)
    pct = pct_raw / 100.0 if pct_raw.max() > 1 else pct_raw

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

    df['is_big_single_push'] = ((df['pct_code_in_first_commit'] >= 0.90) & (df['lines_of_code'] >= 15000)).astype(int)
    df['assets_x_loc'] = np.log1p(df['asset_size_mb']) * np.log1p(df['lines_of_code'])

    return df

df = make_features(pd.read_csv("train.csv"))
test_df = make_features(pd.read_csv("test.csv"))

s1_f = ['real_code_lines', 'commit_freq', 'commits', 'url_is_live', 'effort_proxy', 'is_fake_repo', 'single_push_original', 'single_push_files', 'coding_intensity', 'total_churn', 'lines_per_day', 'commits_per_day', 'test', 'active_ratio', 'fake_x_commits', 'fake_x_lines', 'is_forked_from_template', 'is_clone_or_tutorial', 'has_backend', 'has_custom_art']

s2_f = ['readme_word_count', 'churn_ratio', 'readme_num_images', 'description_word_count', 'lines_of_code', 'active_commit_days', 'readme_num_headings', 'avg_commit_msg_length', 'num_source_files', 'stars', 'num_internal_pages', 'project_category', 'pct_code_in_first_commit', 'asset_size_mb', 'is_big_single_push', 'median_lines_per_commit', 'assets_x_loc']
#s2_f = ['num_image_files', 'avg_file_length', 'project_category', 'readme_word_count', 'readme_num_images','pct_code_in_first_commit', 'is_forked_from_template', 'is_clone_or_tutorial', 'has_backend', 'url_is_live','has_custom_art', 'pct_generic_commit_msgs','avg_commit_msg_length', 'max_dir_depth', 'coding_intensity', 'churn_ratio','total_churn', 'commits_per_day', 'effort_proxy', 'lines_of_code', 'project_span_days', 'active_ratio']

df_clean = df.dropna(subset=['hours_spent']).copy()

X = pd.get_dummies(df_clean[s1_f + s2_f], columns=['project_category'], dtype=int)
y = df_clean['hours_spent']

train_X = X
train_y = np.log1p(y)
val_X = pd.get_dummies(test_df[s1_f + s2_f], columns=['project_category'], dtype=int)
val_X = val_X.reindex(columns=train_X.columns, fill_value=0)

train_X1 = train_X[s1_f]
val_X1 = val_X[s1_f]

hour_guesr = HistGradientBoostingRegressor(loss="squared_error", max_depth=4, random_state=1)

train_hour_preds = cross_val_predict(hour_guesr, train_X1, train_y)
hour_guesr.fit(train_X1, train_y)
log_hour_preds = hour_guesr.predict(val_X1)

# ---

deflate_gap = train_y - train_hour_preds

train_X2 = train_X.copy()
train_X2["hour_preds"] = train_hour_preds

val_X2 = val_X.copy()
val_X2["hour_preds"] = log_hour_preds

reviewer = HistGradientBoostingRegressor(loss="squared_error", max_depth=4, random_state=1)
reviewer.fit(train_X2, deflate_gap)

final_log1p_preds = np.clip(log_hour_preds + reviewer.predict(val_X2), 0, None)

#actual_hours = np.exp(val_y)
hour_preds = np.exp(log_hour_preds)
final_hour_preds = np.expm1(np.clip(final_log1p_preds, 0, None))

#print(mean_absolute_error(actual_hours, final_hour_preds))

#rmsle = root_mean_squared_log_error(actual_hours, final_hour_preds)
#print("RMSLE:", rmsle)

output = pd.DataFrame({
    "project_id": test_df["project_id"],
    "hours_spent": final_hour_preds
})
output.to_csv("predictions.csv", index=False)