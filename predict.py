from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, root_mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.linear_model import RidgeCV
import numpy as np
import pandas as pd

kf = KFold(n_splits=5, shuffle=True, random_state=1)

#bad_games = (df['project_category'] == 'game') & (df['uses_game_engine'] == 0)
#df = df[~bad_games].copy()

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

    df['rigor_score'] = (
        df['has_tests'] + df['has_ci_config'] + df['has_dockerfile'] +
        df['has_database'] + df['has_docs_folder'] + df['has_custom_domain'] +
        (df['num_releases'].fillna(0) > 0).astype(int)
    )

    df['is_big_single_push'] = ((pct >= 0.90) & (df['lines_of_code'] >= 15000)).astype(int)
    df['is_loc_zero'] = (df['lines_of_code'].fillna(0) == 0).astype(int)

    df['assets_per_loc'] = df['asset_size_mb'] / (np.log1p(df['lines_of_code']) + 1)
    df['images_per_file'] = df['num_image_files'] / (df['num_source_files'] + 1)

    df['doc_effort'] = np.log1p(df['readme_word_count'] + df['description_word_count']) * (df['readme_num_headings'] + 1)

    df['churn_per_loc'] = df['total_churn'] / (df['lines_of_code'] + 10)
    df['commits_per_kloc'] = df['commits'] / ((df['lines_of_code'] / 1000.0) + 0.5)

    df['prod_polish'] = df['url_is_live'] + df['has_backend'] + df['has_custom_domain'].fillna(0)

    df['real_to_raw_loc_ratio'] = (df['real_code_lines'] + 1) / (df['lines_of_code'] + 1)

    df['delete_to_add_ratio'] = df['lines_deleted_total'] / (df['lines_added_total'] + 10)

    df['invisible_effort_per_kloc'] = (
        df['prod_polish'] + df['rigor_score'] + df['has_custom_art']
    ) / ((df['real_code_lines'] / 1000.0) + 0.5)

    return df

df = make_features(pd.read_csv("train.csv"))
test_df = make_features(pd.read_csv("test.csv"))

s1_f = [
    'lines_of_code', 'lines_added_total', 'num_source_files',
    'commit_freq', 'commits', 'coding_intensity', 'lines_per_day', 'active_ratio'
]

s1_d = [
    'project_category',
    'lines_of_code',
    'num_commits',
    'active_commit_days',
    'real_code_lines',
    'real_to_raw_loc_ratio',
    'pct_code_in_first_commit',
    'is_fake_repo',
    'is_big_single_push',
    'asset_size_mb',
    'lines_per_day',
    'test',
    'churn_per_loc',
    'delete_to_add_ratio',
    'commits_per_kloc',
    'active_ratio',
    'coding_intensity',
    'rigor_score',
    'prod_polish',
    'has_custom_art',
    'invisible_effort_per_kloc',
    'author_prior_projects'
]

#s2_f = ['readme_word_count', 'churn_ratio', 'readme_num_images', 'description_word_count', 'lines_of_code', 'active_commit_days', 'readme_num_headings', 'avg_commit_msg_length', 'num_source_files', 'stars', 'num_internal_pages', 'project_category', 'pct_code_in_first_commit', 'asset_size_mb', 'is_big_single_push', 'median_lines_per_commit', 'assets_x_loc']

s2_g = ['readme_word_count', 'readme_num_images', 'description_word_count', 'readme_word_count', 'churn_ratio', 'lines_of_code', 'project_category', 'effort_proxy']

s2_i = ['num_image_files', 'is_big_single_push', 'has_custom_art', 'asset_size_mb', 'single_push_original', 'project_span_days', 'rigor_score', 'total_churn', 'commits_per_day', 'url_is_live', 'has_backend', 'has_custom_art', 'assets_per_loc', 'images_per_file', 'doc_effort', 'churn_per_loc', 'commits_per_kloc', 'prod_polish']

s2_d = ['is_loc_zero', 'is_fake_repo', 'fake_x_commits', 'pct_code_in_first_commit', 'fake_x_commits', 'fake_x_lines', 'is_forked_from_template', 'is_clone_or_tutorial', 'single_push_original', 'single_push_files']
#s2_f = ['num_image_files', 'avg_file_length', 'project_category', 'readme_word_count', 'readme_num_images','pct_code_in_first_commit', 'is_forked_from_template', 'is_clone_or_tutorial', 'has_backend', 'url_is_live','has_custom_art', 'pct_generic_commit_msgs','avg_commit_msg_length', 'max_dir_depth', 'coding_intensity', 'churn_ratio','total_churn', 'commits_per_day', 'effort_proxy', 'lines_of_code', 'project_span_days', 'active_ratio']

df_clean = df.dropna(subset=['hours_spent']).copy()

cols = list(dict.fromkeys(s1_f + s2_g + s2_i + s2_d + s1_d))
X = pd.get_dummies(df_clean[cols], columns=['project_category', 'author_prior_projects'], dtype=int)
y = df_clean['hours_spent']

train_X = pd.get_dummies(df_clean[cols], columns=['project_category', 'author_prior_projects'], dtype=int)
train_y = np.log1p(df_clean['hours_spent'])

val_X = pd.get_dummies(test_df[cols], columns=['project_category', 'author_prior_projects'], dtype=int)
val_X = val_X.reindex(columns=train_X.columns, fill_value=0)

train_X1 = train_X[s1_f]
val_X1 = val_X[s1_f]

et_s1 = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, random_state=1, n_jobs=-1)
oof_et = cross_val_predict(et_s1, train_X1, train_y)
et_s1.fit(train_X1, train_y)
val_et = et_s1.predict(val_X1)

hgb_s1 = HistGradientBoostingRegressor(max_depth=5, min_samples_leaf=15, learning_rate=0.03, max_iter=300, l2_regularization=5.0, random_state=1)
oof_hgb = cross_val_predict(hgb_s1, train_X1, train_y)
hgb_s1.fit(train_X1, train_y)
val_hgb = hgb_s1.predict(val_X1)

train_hour_preds = 0.5 * oof_et + 0.5 * oof_hgb
log_hour_preds = 0.5 * val_et + 0.5 * val_hgb

# ---

cat_cols = [c for c in X.columns if c.startswith('project_category_') or c.startswith('author_prior_projects_')]

def expand_cols(col_list):
    expanded = []
    for c in col_list:
        if c == 'project_category' or c == 'author_prior_projects':
            expanded.extend(cat_cols)
        else:
            expanded.append(c)
    return list(dict.fromkeys(expanded))

deflate_gap = train_y - train_hour_preds

train_Xd = train_X[expand_cols(s2_g + s1_d)].copy()
train_Xd["hour_preds"] = train_hour_preds

val_Xd = val_X[expand_cols(s2_g + s1_d)].copy()
val_Xd["hour_preds"] = log_hour_preds

threshold = np.quantile(np.abs(deflate_gap), 0.40)
strong_mask = np.abs(deflate_gap) >= threshold

inf_or_def = HistGradientBoostingClassifier(
    max_bins=255,
    max_iter=150,
    learning_rate=0.2,
    max_leaf_nodes=63,
    min_samples_leaf=10,
    random_state=42
)
inf_or_def.fit(train_Xd.loc[strong_mask], (deflate_gap[strong_mask] > 0).astype(int))

train_inf_def_prob = inf_or_def.predict_proba(train_Xd)[:, 1]
val_inf_def_prob = inf_or_def.predict_proba(val_Xd)[:, 1]

# ---

train_X2_1 = train_X[expand_cols(s2_g + s2_i)].copy()
train_X2_1["hour_preds"] = train_hour_preds

train_X2_2 = train_X[expand_cols(s2_g + s2_d)].copy()
train_X2_2["hour_preds"] = train_hour_preds

train_inf_def_prob = inf_or_def.predict_proba(train_Xd)[:, 1]
val_inf_def_prob = inf_or_def.predict_proba(val_Xd)[:, 1]

train_X2_1["inf_or_def"] = train_inf_def_prob
train_X2_2["inf_or_def"] = train_inf_def_prob

val_X2_1 = val_X[expand_cols(s2_g + s2_i)].copy()
val_X2_1["hour_preds"] = log_hour_preds

val_X2_2 = val_X[expand_cols(s2_g + s2_d)].copy()
val_X2_2["hour_preds"] = log_hour_preds

val_X2_1["inf_or_def"] = val_inf_def_prob
val_X2_2["inf_or_def"] = val_inf_def_prob

inflator_target = np.maximum(deflate_gap, 0.0)

reviewer1 = HistGradientBoostingRegressor(
    loss="squared_error", max_depth=4, min_samples_leaf=15,
    learning_rate=0.04, max_iter=250, l2_regularization=1.0, random_state=1
)
inf_et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=8, random_state=1, n_jobs=-1)

oof_inflate = 0.5 * cross_val_predict(reviewer1, train_X2_1, inflator_target, cv=kf) + \
              0.5 * cross_val_predict(inf_et, train_X2_1, inflator_target, cv=kf)

reviewer1.fit(train_X2_1, inflator_target)
inf_et.fit(train_X2_1, inflator_target)
inflate_preds = 0.5 * reviewer1.predict(val_X2_1) + 0.5 * inf_et.predict(val_X2_1)

overpred_target = np.maximum(-deflate_gap, 0.0)
reviewer2 = HistGradientBoostingRegressor(
    loss="squared_error", max_depth=3, min_samples_leaf=20,
    learning_rate=0.05, max_iter=200, l2_regularization=1.5, random_state=1
)
def_et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=10, random_state=1, n_jobs=-1)

oof_deflate = -(0.5 * cross_val_predict(reviewer2, train_X2_2, overpred_target, cv=kf) +
                0.5 * cross_val_predict(def_et, train_X2_2, overpred_target, cv=kf))

reviewer2.fit(train_X2_2, overpred_target)
def_et.fit(train_X2_2, overpred_target)
deflate_preds = -(0.5 * reviewer2.predict(val_X2_2) + 0.5 * def_et.predict(val_X2_2))

is_positive = (deflate_gap > 0).astype(int)

oof_inf_def_prob = cross_val_predict(
    inf_or_def, train_Xd, is_positive, cv=kf, method="predict_proba"
)[:, 1]
inf_or_def.fit(train_Xd, is_positive)
val_inf_def_prob = inf_or_def.predict_proba(val_Xd)[:, 1]

train_is_small = (train_hour_preds < 2.3026).astype(float)
val_is_small = (log_hour_preds < 2.3026).astype(float)

train_inf_weighted = oof_inflate * oof_inf_def_prob
train_def_weighted = oof_deflate * (1.0 - oof_inf_def_prob)

val_inf_weighted = inflate_preds * val_inf_def_prob
val_def_weighted = deflate_preds * (1.0 - val_inf_def_prob)

meta_train = np.column_stack([
    train_hour_preds,
    train_inf_weighted,
    train_def_weighted,
    train_inf_weighted * train_is_small,
    train_def_weighted * train_is_small,
    train_is_small
])

meta_val = np.column_stack([
    log_hour_preds,
    val_inf_weighted,
    val_def_weighted,
    val_inf_weighted * val_is_small,
    val_def_weighted * val_is_small,
    val_is_small
])

blender = RidgeCV(alphas=[0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0])
blender.fit(meta_train, train_y)

MAX_LOG_HOURS = np.log(140.7)
final_val_preds = np.clip(blender.predict(meta_val), 0.0, MAX_LOG_HOURS)

print("Blender coefficients:", np.round(blender.coef_, 4))

print("Learned weights [Stage1, Inflator, Deflator]:", blender.coef_)
final_log1p_preds = np.clip(blender.predict(meta_val), 0, None)

hour_preds = np.expm1(np.clip(log_hour_preds, 0, None))
final_hour_preds = np.expm1(np.clip(final_log1p_preds, 0, None))

output = pd.DataFrame({
    "project_id": test_df["project_id"],
    "hours_spent": final_hour_preds
})
output.to_csv("predictions.csv", index=False)