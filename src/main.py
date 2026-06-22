import pandas as pd
import numpy as np
import os
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from tabpfn_client import TabPFNClassifier



import xgboost as xgb

from sklearn.ensemble import RandomForestRegressor
from tabpfn_extensions.post_hoc_ensembles.sklearn_interface import AutoTabPFNRegressor



# ==================== 1. 数据加载 ====================

data_dir = "data/steel3"

train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
test_df  = pd.read_csv(os.path.join(data_dir, "test.csv"))
# gen_df   = pd.read_csv(os.path.join(data_dir, "generated.csv"))

gen_df   = pd.read_csv(os.path.join(data_dir, "generate-8000.csv"))

TARGET_COL   = "Yield strength, YS"
FEATURE_COLS = [col for col in train_df.columns if col != TARGET_COL]

X_train = train_df[FEATURE_COLS].values
y_train = train_df[TARGET_COL].values
X_test  = test_df[FEATURE_COLS].values
y_test  = test_df[TARGET_COL].values
X_gen   = gen_df[FEATURE_COLS].values
y_gen   = gen_df[TARGET_COL].values

# ==================== 2. 评估函数 ====================

def evaluate(y_true, y_pred):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}

# def train_and_eval(X_tr, y_tr, label, max_time=300):
#     print(f"\n[{label}] Training... (train size={X_tr.shape[0]})")
#     reg = AutoTabPFNRegressor(device="auto", max_time=max_time)
#     reg.fit(X_tr, y_tr)
#     y_pred = reg.predict(X_test)
#     return evaluate(y_test, y_pred)

def train_and_eval(X_tr, y_tr, label, max_time=300):
    print(f"\n[{label}] Training... (train size={X_tr.shape[0]})")
    reg = AutoTabPFNRegressor(device="auto", max_time=max_time)
    reg.fit(X_tr, y_tr)
    y_pred = reg.predict(X_test)
    return evaluate(y_test, y_pred), y_pred

# ==================== 3. 新增：随机森林 Baseline ====================

def train_and_eval_rf_baseline(X_tr, y_tr, label="RF Baseline (No Augmentation)"):
    """
    使用随机森林在原始训练数据上训练，不进行任何数据增强，作为 baseline。
    """
    print(f"\n[{label}] Training Random Forest... (train size={X_tr.shape[0]})")
    rf = RandomForestRegressor(
        n_estimators=500,      # 树的数量
        max_features="sqrt",   # 每棵树随机选取特征数
        min_samples_leaf=1,    # 叶节点最少样本数
        n_jobs=-1,             # 并行使用所有 CPU
        random_state=42
    )
    rf.fit(X_tr, y_tr)
    y_pred = rf.predict(X_test)
    metrics = evaluate(y_test, y_pred)

    # 打印随机森林 baseline 的详细结果
    print(f"  MSE  = {metrics['MSE']:.6f}")
    print(f"  RMSE = {metrics['RMSE']:.6f}")
    print(f"  MAE  = {metrics['MAE']:.6f}")
    print(f"  R2   = {metrics['R2']:.6f}")
    return metrics


def train_and_eval_xgb_baseline(X_tr, y_tr, label="XGBoost Baseline (No Augmentation)"):
    print(f"\n[{label}] Training XGBoost... (train size={X_tr.shape[0]})")
    xgb_reg = xgb.XGBRegressor(random_state=42, verbosity=0)
    xgb_reg.fit(X_tr, y_tr)
    y_pred = xgb_reg.predict(X_test)
    metrics = evaluate(y_test, y_pred)

    print(f"  MSE  = {metrics['MSE']:.6f}")
    print(f"  RMSE = {metrics['RMSE']:.6f}")
    print(f"  MAE  = {metrics['MAE']:.6f}")
    print(f"  R2   = {metrics['R2']:.6f}")
    return metrics

# 先跑随机森林 baseline（仅用原始训练数据，无增强）
m_rf_baseline = train_and_eval_rf_baseline(X_train, y_train)
m_xgb_baseline = train_and_eval_xgb_baseline(X_train, y_train)
# ==================== 4. 两组 AutoTabPFN 实验 ====================

# 实验一：仅原始数据
m_orig, y_pred_orig = train_and_eval(X_train, y_train, label="AutoTabPFN | Original Only")

# 实验二：原始 + 生成数据
X_aug = np.concatenate([X_train, X_gen], axis=0)
y_aug = np.concatenate([y_train, y_gen], axis=0)
m_aug, y_pred_aug  = train_and_eval(X_aug, y_aug, label="AutoTabPFN | Original + Generated", max_time=600)

# ==================== 5. 对比输出（含 RF Baseline）====================
output_dir = "data/steel3"

# TabPFN Original Only
pd.DataFrame({
    "y_true": y_test,
    "y_pred": y_pred_orig
}).to_csv(os.path.join(output_dir, "pred_tabpfn_orig.csv"), index=False)
print(f"Saved: {os.path.join(output_dir, 'pred_tabpfn_orig.csv')}")

# TabPFN + Generated
pd.DataFrame({
    "y_true": y_test,
    "y_pred": y_pred_aug
}).to_csv(os.path.join(output_dir, "pred_tabpfn_aug.csv"), index=False)
print(f"Saved: {os.path.join(output_dir, 'pred_tabpfn_aug.csv')}")

print("\n" + "="*80)
print(f"{'Metric':<8} {'RF Baseline':>13} {'TabPFN Orig':>13} {'TabPFN+Gen':>13} {'Change':>12}")
print("="*80)

for metric in ["MSE", "RMSE", "MAE", "R2"]:
    rf_val   = m_rf_baseline[metric]
    orig_val = m_orig[metric]
    aug_val  = m_aug[metric]

    if metric == "R2":
        # R² 越大越好，计算 TabPFN+Gen 相对 TabPFN Orig 的绝对提升
        change = f"{aug_val - orig_val:+.6f}"
    else:
        # 误差越小越好，计算相对改善百分比（正值 = 改善）
        pct = (orig_val - aug_val) / (orig_val + 1e-12) * 100
        change = f"{pct:+.2f}%"

    print(f"{metric:<8} {rf_val:>13.6f} {orig_val:>13.6f} {aug_val:>13.6f} {change:>12}")

print("="*80)
print("Note: RF Baseline = RandomForest on original data only (no augmentation)")
print("      Change col  = TabPFN+Gen vs TabPFN Orig")
print("      MSE/RMSE/MAE -> positive % = improved (lower error)")
print("      R2           -> positive delta = improved (higher R2)")