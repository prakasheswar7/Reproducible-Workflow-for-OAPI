# complete reproducible analysis pipeline (Python)
# indices, ordinations, db-RDA, GAM, Cu paradox

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import MDS
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import KFold
from pygam import GAM, s
import matplotlib.pyplot as plt

# -------------------- INPUT --------------------
species_df = pd.read_csv("species_abundances.csv", index_col=0)   # rows: stations, cols: species counts
env_df     = pd.read_csv("environment.csv", index_col=0)          # metals, TOC, texture, PLI
guild_df   = pd.read_csv("guild_lookup.csv").set_index("species") # guild: 1 sensitive, 2 generalist, 3 tolerant

# -------------------- TRANSFORMS --------------------
def hellinger(df):
    r = df.div(df.sum(axis=1), axis=0).fillna(0)
    return np.sqrt(r)

S_hel = hellinger(species_df)
env_z = pd.DataFrame(
    StandardScaler().fit_transform(env_df),
    index=env_df.index,
    columns=env_df.columns
)

# -------------------- DIVERSITY --------------------
def shannon(row):
    p = row[row > 0] / row.sum()
    return -(p * np.log(p)).sum()

H = species_df.apply(shannon, axis=1)
J = H / np.log((species_df > 0).sum(axis=1).replace(0, 1))

# -------------------- GUILD METRIC --------------------
guild_map = guild_df["guild"].to_dict()
G = species_df.apply(
    lambda r: (r * pd.Series(guild_map)).reindex(r.index).fillna(2).sum(),
    axis=1
)

# reference condition (low pollution)
ref_mask = env_df["PLI"] <= env_df["PLI"].quantile(0.15)
Href, Gref = H[ref_mask].mean(), G[ref_mask].mean()

# -------------------- OAPI & MINI-OAPI --------------------
dH = (Href - H) / (Href + 1e-9)
dJ = 1 - J
dG = (G - Gref) / (3 - Gref + 1e-9)
dP = env_df["PLI"] / env_df["PLI"].max()

OAPI = 0.25 * (dH + dJ + dG + dP)
Mini_raw = dH + dG
Mini_OAPI = (Mini_raw - Mini_raw.min()) / (Mini_raw.max() - Mini_raw.min())

env_df["OAPI"] = OAPI
env_df["Mini_OAPI"] = Mini_OAPI

# -------------------- BRAY–CURTIS --------------------
rel = species_df.div(species_df.sum(axis=1), axis=0).fillna(0)
bc = squareform(pdist(rel.values, metric="braycurtis"))

# -------------------- NMDS --------------------
nmds = MDS(n_components=2, metric=False, dissimilarity="precomputed",
           random_state=0, n_init=10, max_iter=500)
NMDS = pd.DataFrame(nmds.fit_transform(bc),
                    index=species_df.index,
                    columns=["NMDS1", "NMDS2"])

# -------------------- db-RDA (PCoA + RDA) --------------------
mds_metric = MDS(n_components=4, metric=True, dissimilarity="precomputed",
                 random_state=0)
PC = pd.DataFrame(mds_metric.fit_transform(bc),
                  index=species_df.index,
                  columns=[f"PC{i+1}" for i in range(4)])

PC, X_env = PC.loc[env_z.index], env_z.loc[PC.index]

rda = LinearRegression().fit(X_env, PC)
PC_pred = rda.predict(X_env)
dbRDA_R2 = r2_score(PC, PC_pred, multioutput="variance_weighted")

# -------------------- GAM (IDH TEST) --------------------
gam = GAM(s(0, n_splines=10)).fit(Mini_OAPI.values[:, None], H.values)
gam_dev = gam.deviance_explained_

# -------------------- CROSS-VALIDATION --------------------
X = env_df[["H", "G"]] = pd.concat([H, G], axis=1)
y = Mini_OAPI.values

kf = KFold(n_splits=5, shuffle=True, random_state=0)
r2s, rmses = [], []

for tr, te in kf.split(X):
    m = LinearRegression().fit(X.iloc[tr], y[tr])
    yp = m.predict(X.iloc[te])
    r2s.append(r2_score(y[te], yp))
    rmses.append(mean_squared_error(y[te], yp, squared=False))

cv_R2, cv_RMSE = np.mean(r2s), np.mean(rmses)

# -------------------- Cu PARADOX --------------------
prop_tol = species_df.loc[:, [s for s,g in guild_map.items() if g == 3]].sum(axis=1) / species_df.sum(axis=1)
rho_cu_toc, p_cu_toc = spearmanr(env_df["Cu"], env_df["TOC"])
rho_cu_tol, p_cu_tol = spearmanr(env_df["Cu"], prop_tol)

# -------------------- OUTPUT --------------------
print("db-RDA R²:", round(dbRDA_R2, 3))
print("GAM deviance explained:", round(gam_dev, 3))
print("Mini-OAPI CV R²:", round(cv_R2, 3), "RMSE:", round(cv_RMSE, 3))
print("Cu vs TOC:", round(rho_cu_toc, 3), "p =", round(p_cu_toc, 3))
print("Cu vs Prop_Tolerant:", round(rho_cu_tol, 3), "p =", round(p_cu_tol, 3))

# -------------------- QUICK PLOT --------------------
xx = np.linspace(Mini_OAPI.min(), Mini_OAPI.max(), 200)
plt.scatter(Mini_OAPI, H, s=20)
plt.plot(xx, gam.predict(xx[:, None]), lw=2)
plt.xlabel("Mini-OAPI")
plt.ylabel("Shannon H")
plt.tight_layout()
plt.savefig("GAM_H_vs_MiniOAPI.png", dpi=300)