"""Compléments des parties 7 et 8 : grid search en pipeline pour les quatre modèles classiques,
accuracy apprentissage / test, AUC et courbes ROC, matrices de confusion et bootstrap des cinq modèles.

Le CNN n'est pas réentraîné : on recharge app/modele_cnn.pt (produit par scripts/modelisation.py),
et son grid search (resultats/t8_4_gridsearch_cnn.csv) est repris tel quel.

Usage : python scripts/complements_p8.py            (environ 15 min, 12 cœurs)
        python scripts/complements_p8.py --rapide   (petits échantillons, pour vérifier le code)

Sorties : resultats/t8_7_gridsearch_modeles.csv, resultats/t8_8_bilan_modeles.csv,
          resultats/chiffres_cles_complements.json, figures/fig7_1_bootstrap.png (remplacée),
          figures/fig8_7_train_test.png, figures/fig8_8_roc.png, figures/fig8_9_confusions.png
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "scripts"))
import cnn  # noqa: E402
from mnist_io import charger_mnist  # noqa: E402

RAPIDE = "--rapide" in sys.argv
FIG, RES, APP = RACINE / "figures", RACINE / "resultats", RACINE / "app"
GRAINE = 503
torch.set_num_threads(12)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "figure.dpi": 100,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
BLEU, ORANGE, GRIS, VERT = "#1f4e79", "#c55a11", "#7f7f7f", "#548235"
CHIFFRES = {}
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Données : mêmes choix que scripts/modelisation.py (78 étiquettes retirées, 717 pixels utiles,
# sous-échantillon stratifié de 1 200 images par chiffre, même graine)
# ---------------------------------------------------------------------------
Xtr_img, ytr, Xte_img, yte = charger_mnist(RACINE / "data")
retires = pd.read_csv(RES / "t6_3_indices_train_retires.csv")["indice"].to_numpy()
utiles = Xtr_img.reshape(len(Xtr_img), -1).max(axis=0) > 0
garde = np.ones(len(ytr), bool)
garde[retires] = False
Xtr_img, ytr = Xtr_img[garde], ytr[garde]


def plat(images):
    return images.reshape(len(images), -1)[:, utiles].astype(np.float32) / 255.0


Xtr, Xte = plat(Xtr_img), plat(Xte_img)
N_SOUS = 2000 if RAPIDE else 12000
rng = np.random.default_rng(GRAINE)
sous = np.sort(np.concatenate([rng.choice(np.where(ytr == c)[0], N_SOUS // 10, replace=False)
                               for c in range(10)]))
Xs, ys = Xtr[sous], ytr[sous]
CV5 = StratifiedKFold(5, shuffle=True, random_state=GRAINE)
if RAPIDE:
    Xtr, ytr, Xtr_img = Xs, ys, Xtr_img[sous]
log(f"apprentissage {len(ytr)} images, sous-échantillon {len(ys)}, test {len(yte)}")

# ---------------------------------------------------------------------------
# 8.  Grid search en pipeline (ACP éventuelle -> modèle), VC stratifiée à 5 plis
#     L'étape « acp » fait partie de la grille : c'est la sélection des prédicteurs.
# ---------------------------------------------------------------------------
SANS = "passthrough"
GRILLES = {
    "Bayésien naïf gaussien": (
        Pipeline([("acp", PCA(random_state=GRAINE)), ("modele", GaussianNB())]),
        {"acp__n_components": [20, 35, 50, 87], "modele__var_smoothing": [1e-9, 1e-3, 1e-1]}),
    "Régression logistique": (
        Pipeline([("acp", SANS), ("modele", LogisticRegression(max_iter=300))]),
        {"acp": [SANS, PCA(50, random_state=GRAINE), PCA(87, random_state=GRAINE)],
         "modele__C": [0.01, 0.1, 1]}),
    "KNN": (
        Pipeline([("acp", PCA(random_state=GRAINE)), ("modele", KNeighborsClassifier())]),
        {"acp__n_components": [20, 35, 50, 87], "modele__n_neighbors": [1, 3, 5, 7],
         "modele__weights": ["uniform", "distance"]}),
    "Forêt aléatoire": (
        Pipeline([("acp", SANS), ("modele", RandomForestClassifier(random_state=GRAINE, n_jobs=1))]),
        {"acp": [SANS, PCA(50, random_state=GRAINE)], "modele__n_estimators": [100, 300],
         "modele__max_features": ["sqrt", "log2"]}),
}


def decrire(params):
    """Texte lisible d'une combinaison d'hyperparamètres."""
    morceaux = []
    for cle, val in params.items():
        nom = cle.replace("modele__", "").replace("acp__n_components", "K")
        if cle == "acp":
            val = "717 pixels" if val == SANS else f"ACP {val.n_components}"
            nom = "variables"
        morceaux.append(f"{nom} = {val}")
    return ", ".join(morceaux)


lignes_gs, MEILLEURS = [], {}
for nom, (pipe, grille) in GRILLES.items():
    log(f"grid search : {nom}")
    gs = GridSearchCV(pipe, grille, cv=CV5, scoring={"acc": "accuracy", "f1": "f1_macro"}, refit="acc",
                      n_jobs=-1, return_train_score=True)
    gs.fit(Xs, ys)
    r = pd.DataFrame(gs.cv_results_)
    for _, ligne in r.iterrows():
        lignes_gs.append({"modele": nom, "parametres": decrire(ligne.params),
                          "accuracy_pct": 100 * ligne.mean_test_acc, "ecart_type_pct": 100 * ligne.std_test_acc,
                          "f1_macro_pct": 100 * ligne.mean_test_f1, "accuracy_app_pct": 100 * ligne.mean_train_acc})
    i = gs.best_index_
    MEILLEURS[nom] = gs.best_estimator_
    CHIFFRES.setdefault("gridsearch", {})[nom] = {
        "n_combinaisons": int(len(r)), "meilleurs": decrire(gs.best_params_),
        "acc": round(100 * r.mean_test_acc[i], 2), "sd": round(100 * r.std_test_acc[i], 2),
        "f1": round(100 * r.mean_test_f1[i], 2), "acc_app": round(100 * r.mean_train_acc[i], 2),
        "acc_pire": round(100 * r.mean_test_acc.min(), 2)}
    log(f"     {decrire(gs.best_params_)} : {100 * gs.best_score_:.2f} %")
pd.DataFrame(lignes_gs).to_csv(RES / "t8_7_gridsearch_modeles.csv", index=False, float_format="%.2f")

gs_cnn = pd.read_csv(RES / "t8_4_gridsearch_cnn.csv")
b = gs_cnn.loc[gs_cnn.accuracy_pct.idxmax()]
CHIFFRES["gridsearch"]["CNN"] = {"n_combinaisons": int(len(gs_cnn)),
                                 "meilleurs": f"η = {b.lr:g}, dropout = {b.dropout:g}",
                                 "acc": round(float(b.accuracy_pct), 2), "sd": round(float(b.ecart_type_pct), 2)}

# ---------------------------------------------------------------------------
# Modèles finaux : apprentissage sur toutes les images, accuracy apprentissage et test, AUC
# ---------------------------------------------------------------------------
PROBA_TE, PROBA_TR = {}, {}
for nom, modele in MEILLEURS.items():
    log(f"apprentissage complet : {nom}")
    modele.fit(Xtr, ytr)
    PROBA_TE[nom] = modele.predict_proba(Xte)
    PROBA_TR[nom] = modele.predict_proba(Xtr)

etat = torch.load(APP / "modele_cnn.pt", map_location="cpu")
reseau = cnn.PetitCNN(dropout=etat["dropout"])
reseau.load_state_dict(etat["etat"])
PROBA_TE["CNN"] = cnn.probabilites(reseau, Xte_img)
PROBA_TR["CNN"] = cnn.probabilites(reseau, Xtr_img)

ORDRE = ["Bayésien naïf gaussien", "Régression logistique", "KNN", "Forêt aléatoire", "CNN"]
bilan = []
for nom in ORDRE:
    p_te, p_tr = PROBA_TE[nom].argmax(1), PROBA_TR[nom].argmax(1)
    bilan.append({"modele": nom, "acc_app": 100 * accuracy_score(ytr, p_tr), "acc_test": 100 * accuracy_score(yte, p_te),
                  "f1_test": 100 * f1_score(yte, p_te, average="macro"),
                  "auc_test": roc_auc_score(yte, PROBA_TE[nom], multi_class="ovr", average="macro")})
bilan = pd.DataFrame(bilan)
bilan["ecart_app_test"] = bilan.acc_app - bilan.acc_test
bilan.to_csv(RES / "t8_8_bilan_modeles.csv", index=False, float_format="%.4f")
log("\n" + bilan.round(3).to_string())

# ---------------------------------------------------------------------------
# 7.  Bootstrap sur le test : IC à 95 % de l'accuracy des cinq modèles, de l'AUC du CNN
#     et de l'écart entre le CNN et le deuxième modèle
# ---------------------------------------------------------------------------
log("bootstrap")
B = 300 if RAPIDE else 5000
rng = np.random.default_rng(GRAINE)
n = len(yte)
tirages = rng.integers(0, n, size=(B, n))
OK = {nom: (PROBA_TE[nom].argmax(1) == yte).astype(float) for nom in ORDRE}
BOOT = {nom: 100 * OK[nom][tirages].mean(1) for nom in ORDRE}
SECOND = bilan[bilan.modele != "CNN"].sort_values("acc_test").modele.iloc[-1]
diff = BOOT["CNN"] - BOOT[SECOND]


def ic(v):
    return [round(float(x), 2) for x in np.percentile(v, [2.5, 97.5])]


CHIFFRES["bootstrap_B"] = B
CHIFFRES["second_modele"] = SECOND
CHIFFRES["bootstrap_acc"] = {nom: [round(100 * OK[nom].mean(), 2)] + ic(BOOT[nom]) for nom in ORDRE}
CHIFFRES["bootstrap_diff"] = [round(100 * (OK["CNN"].mean() - OK[SECOND].mean()), 2)] + ic(diff)
CHIFFRES["boot_diff_part_positive_pct"] = round(100 * float((diff > 0).mean()), 2)
auc_boot = [roc_auc_score(yte[t], PROBA_TE["CNN"][t], multi_class="ovr") for t in tirages[:1000]]
CHIFFRES["bootstrap_auc_cnn"] = [round(float(bilan.set_index("modele").auc_test["CNN"]), 5)] + \
    [round(float(x), 5) for x in np.percentile(auc_boot, [2.5, 97.5])]

err_ic = []
for c in range(10):
    oc = 1 - OK["CNN"][yte == c]
    bt = 100 * oc[rng.integers(0, len(oc), size=(B, len(oc)))].mean(1)
    err_ic.append((c, 100 * oc.mean(), *np.percentile(bt, [2.5, 97.5])))
CHIFFRES["cnn_erreur_par_classe"] = {str(c): [round(e, 2), round(lo, 2), round(hi, 2)] for c, e, lo, hi in err_ic}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1.2, 1]})
a1.hist(BOOT[SECOND], bins=40, color=BLEU, alpha=0.75, label=SECOND)
a1.hist(BOOT["CNN"], bins=40, color=ORANGE, alpha=0.75, label="CNN")
for bt, col in [(BOOT[SECOND], BLEU), (BOOT["CNN"], ORANGE)]:
    for x in np.percentile(bt, [2.5, 97.5]):
        a1.axvline(x, color=col, ls="--", lw=1)
a1.set_xlabel(f"Accuracy sur le test rééchantillonné (%), B = {B}")
a1.set_ylabel("Nombre de rééchantillons")
a1.legend(frameon=False, fontsize=9)
err = np.array(err_ic)
a2.errorbar(err[:, 0], err[:, 1], yerr=[err[:, 1] - err[:, 2], err[:, 3] - err[:, 1]], fmt="o", color=ORANGE,
            capsize=3)
a2.set_xticks(range(10))
a2.set_xlabel("Chiffre réel")
a2.set_ylabel("Taux d'erreur du CNN (%)")
a2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "fig7_1_bootstrap.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figures : accuracy apprentissage / test, courbes ROC, matrices de confusion
# ---------------------------------------------------------------------------
COURT = {"Bayésien naïf gaussien": "NB", "Régression logistique": "RL", "KNN": "KNN",
         "Forêt aléatoire": "RF", "CNN": "CNN"}
fig, ax = plt.subplots(figsize=(7.5, 3.4))
x = np.arange(len(ORDRE))
acc_app = bilan.acc_app.to_numpy()
acc_te = bilan.acc_test.to_numpy()
ic_te = np.array([CHIFFRES["bootstrap_acc"][m][1:] for m in ORDRE])
ax.bar(x - 0.2, acc_app, 0.4, color=GRIS, label="apprentissage (59 922 images)")
ax.bar(x + 0.2, acc_te, 0.4, color=[ORANGE if m == "CNN" else BLEU for m in ORDRE],
       yerr=[acc_te - ic_te[:, 0], ic_te[:, 1] - acc_te], capsize=3, label="test (10 000 images), IC 95 %")
for i in range(len(ORDRE)):
    ax.text(x[i] - 0.2, acc_app[i] + 0.3, f"{acc_app[i]:.1f}".replace(".", ","), ha="center", fontsize=8)
    ax.text(x[i] + 0.2, ic_te[i, 1] + 0.3, f"{acc_te[i]:.1f}".replace(".", ","), ha="center", fontsize=8)
ax.set_xticks(x, [COURT[m] for m in ORDRE])
ax.set_ylim(80, 102)
ax.set_ylabel("Accuracy (%)")
ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.grid(axis="y", alpha=0.3)
fig.savefig(FIG / "fig8_7_train_test.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.6, 4))
Y = np.eye(10)[yte]
for nom, col in zip(ORDRE, ["#a5a5a5", "#7f7f7f", BLEU, VERT, ORANGE]):
    fpr, tpr, _ = roc_curve(Y.ravel(), PROBA_TE[nom].ravel())
    auc = bilan.set_index("modele").auc_test[nom]
    chiffres = 5 if auc > 0.9999 else 4
    ax.plot(fpr, tpr, color=col, lw=1.6, label=f"{COURT[nom]} (AUC = {auc:.{chiffres}f})".replace(".", ","))
ax.set_xscale("log")
ax.set_xlim(1e-4, 1)
ax.set_xlabel("Taux de faux positifs (échelle log)")
ax.set_ylabel("Taux de vrais positifs")
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.grid(alpha=0.3)
fig.savefig(FIG / "fig8_8_roc.png")
plt.close(fig)

fig, axes = plt.subplots(1, 5, figsize=(14, 3.2))
for ax, nom in zip(axes, ORDRE):
    mc = confusion_matrix(yte, PROBA_TE[nom].argmax(1))
    pct = 100 * mc / mc.sum(1, keepdims=True)
    im = ax.imshow(np.where(np.eye(10, dtype=bool), np.nan, pct), cmap="Reds", vmin=0, vmax=5)
    ax.set_title(f"{COURT[nom]} : {100 * np.trace(mc) / mc.sum():.1f} %".replace(".", ","), fontsize=10)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.tick_params(labelsize=7)
    ax.set_xlabel("prédit", fontsize=8)
axes[0].set_ylabel("réel", fontsize=8)
fig.tight_layout()
fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="% du chiffre réel (5 % ou plus en rouge foncé)")
fig.savefig(FIG / "fig8_9_confusions.png")
plt.close(fig)

CHIFFRES["bilan"] = {r.modele: {"acc_app": round(r.acc_app, 2), "acc_test": round(r.acc_test, 2),
                                "err_test": round(100 - r.acc_test, 2), "f1": round(r.f1_test, 2),
                                "auc": round(r.auc_test, 4), "ecart": round(r.ecart_app_test, 2)}
                     for r in bilan.itertuples()}
CHIFFRES["duree_min"] = round((time.time() - T0) / 60, 1)
nom_json = "chiffres_cles_complements_rapide.json" if RAPIDE else "chiffres_cles_complements.json"
(RES / nom_json).write_text(json.dumps(CHIFFRES, ensure_ascii=False, indent=1), encoding="utf-8")
log("terminé")
