"""Print the registered router versions with their aliases and key tags.

Usage (MLFLOW_TRACKING_URI set): python demo/show_registry.py
"""

from mlflow import MlflowClient

c = MlflowClient()
name = "modelroute-router"
aliases = c.get_registered_model(name).aliases
by_version = {}
for a, v in aliases.items():
    by_version.setdefault(str(v), []).append("@" + a)
for v in sorted(c.search_model_versions(f"name='{name}'"), key=lambda x: int(x.version)):
    t = v.tags
    print(
        f"v{v.version} {' '.join(by_version.get(v.version, [])) or '-':32s} "
        f"tau={t.get('tau')} test_f1={t.get('test_macro_f1')} gate={t.get('gate')} "
        f"ref_conf={t.get('ref_mean_confidence')} ref_below={t.get('ref_below_tau_rate')} "
        f"ref_acc={t.get('ref_accuracy')} "
        f"git={t.get('git_commit', '')[:12]} dvc={t.get('dvc_lock_data_hash', '')[:10]}"
    )
