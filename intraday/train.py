"""Навчає робочу крипто-модель (правила з r7.py) і зберігає intraday/model.pkl. Перенавчати раз на 3-4 місяці, після цього знову r7.py."""
from r7 import *
import joblib, sklearn
if __name__ == "__main__":
    base = pool(CRYPTO + XC); c = [x for x in base if x[0] != "_" and x not in DROP]
    M = fit(base, c, (base["_g0.5"] > 0).to_numpy(int), pd.Timestamp("2026-12-27"))
    joblib.dump({"models": M, "cols": c, "sklearn": sklearn.__version__, "upto": "2026-12-26"}, Path(__file__).with_name("model.pkl"), compress=3); print("збережено")
