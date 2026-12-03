"""Rapport SAÉ 5.03, version simplifiée (5 modèles, formules, ajustement du CNN détaillé).

Part du gabarit rapport/Nom1_Nom2_Nom3_rapport_SAE503.docx (page de garde, styles, sommaire et
listes automatiques), garde la page de garde et les listes, puis réécrit tout le corps.
Écrit rapport/AMAVIGAN_COULIBALY_rapport_SAE503.docx.

Ensuite : powershell -File scripts/rapport/word_maj.ps1 -Docx <docx> -Pdf <pdf>
(formules « EQ:: » converties en équations Word, champs et sommaire mis à jour, export PDF).
"""
import copy
import json
import re
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.text.paragraph import Paragraph

sys.path.insert(0, str(Path(__file__).parent))
from outils_docx import Curseur, remplacer_paragraphe, supprimer, times_partout  # noqa: E402

P = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P / "scripts"))
FIG, RES = P / "figures", P / "resultats"
GH = "https://github.com/coulibaly-abou/sae503-mnist-reconnaissance-chiffres"
APP = "https://mnist-reconnaissance-chiffres.streamlit.app/"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def gh(chemin):
    return f"{GH}/blob/main/{chemin}"


def lire(nom):
    return json.loads((RES / nom).read_text(encoding="utf-8"))


C, C6 = lire("chiffres_cles_p7_p8.json"), lire("chiffres_cles_p6.json")
EXT, DESSIN = lire("chiffres_cles_test_externe.json"), lire("chiffres_cles_dessins.json")
DET, PHOTO = lire("chiffres_cles_detecteur.json"), lire("chiffres_cles_photo.json")


def v(x, d=1):
    """Nombre à la française (virgule décimale, espace fine pour les milliers)."""
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",").replace(" ", " ")


# ---------------------------------------------------------------------------
# Chiffres de la partie 8 (lus dans les résultats de scripts/modelisation.py)
# ---------------------------------------------------------------------------
COURT = {"Bayésien naïf gaussien": "bayésien naïf", "Régression logistique": "régression logistique",
         "Forêt aléatoire": "forêt aléatoire", "KNN (k = 3)": "KNN", "KNN": "KNN",
         "Réseau convolutif (CNN)": "CNN", "Réseau convolutif ajusté": "CNN ajusté", "CNN": "CNN"}
CV, T = C["comparaison_vc"], C["test"]
cnn = T["Réseau convolutif ajusté"]
# Compléments (scripts/complements_p8.py) : grid search des 5 modèles, bilan apprentissage/test, AUC, bootstrap
D = lire("chiffres_cles_complements.json")
GS5, BIL = D["gridsearch"], D["bilan"]
ORDRE5 = ["Bayésien naïf gaussien", "Régression logistique", "KNN", "Forêt aléatoire", "CNN"]
SECOND = D["second_modele"]
sec = {"err": BIL[SECOND]["err_test"], "acc": BIL[SECOND]["acc_test"]}
b_cnn, b_sec, b_diff = D["bootstrap_acc"]["CNN"], D["bootstrap_acc"][SECOND], D["bootstrap_diff"]
err_cl = {int(k): x[0] for k, x in D["cnn_erreur_par_classe"].items()}
AUC_CNN = D["bootstrap_auc_cnn"]
gs = pd.read_csv(RES / "t8_4_gridsearch_cnn.csv")
cp = C["cnn_meilleurs_params"]
defaut = gs[(gs.lr == 0.001) & (gs.dropout == 0.25)].iloc[0]
NET = C.get("nettoyage", {})
journal = (RES / "journal_modelisation.txt").read_text(encoding="utf-8")
pertes = [float(x) for x in re.findall(r"époque \d+/\d+ : perte ([\d.]+)", journal)]
import cnn as module_cnn  # noqa: E402
N_PARAM = sum(p.numel() for p in module_cnn.PetitCNN().parameters())

# ---------------------------------------------------------------------------
# Gabarit : page de garde, résumé, listes ; on vide tout le corps
# ---------------------------------------------------------------------------
doc = docx.Document(P / "rapport" / "Nom1_Nom2_Nom3_rapport_SAE503.docx")


def trouver(debut):
    for p in doc.paragraphs:
        if p.text.strip().startswith(debut):
            return p
    raise KeyError(debut)


class _Modele:          # tableau modèle (mise en forme) conservé avant de vider le corps
    def __init__(self, tbl):
        self._tbl = tbl


MODELE_TAB = _Modele(copy.deepcopy(doc.tables[2]._tbl))
intro = trouver("Introduction")
ancre = Paragraph(intro._p.getprevious(), intro._parent)    # paragraphe vide avec saut de page
corps = intro._p.getparent()
el = intro._p
while el is not None:
    suivant = el.getnext()
    if el.tag != W + "sectPr":
        corps.remove(el)
    el = suivant

# Page de garde
remplacer_paragraphe(trouver("IUT de Perpignan"), "IUT de Carcassonne – Année universitaire 2026-2027")
p_date = trouver("Version de travail")
cur = Curseur(p_date)
for t in [f"Application en ligne : [mnist-reconnaissance-chiffres.streamlit.app]({APP})",
          f"Code et données : [github.com/coulibaly-abou/sae503-mnist-reconnaissance-chiffres]({GH})"]:
    q = cur.texte(t)
    q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.space_after = 0
remplacer_paragraphe(p_date, "Décembre 2026")

# ---------------------------------------------------------------------------
# Résumé (environ 300 mots) et résumé graphique
# ---------------------------------------------------------------------------
remplacer_paragraphe(trouver("À compléter – résumé d'environ"), (
    "Ce projet applique un processus complet de data mining au jeu de données MNIST : 70 000 images de "
    "chiffres écrits à la main (28 × 28 pixels), dont 60 000 pour l'apprentissage et 10 000 pour le test. "
    "L'objectif est de reconnaître automatiquement le chiffre écrit. Notre point de départ est l'article de "
    "Rana et al. (2023), qui obtient 2,08 % d'erreur avec un SVM mais règle ses modèles directement sur le "
    "jeu de test. "
    "Les contrôles de qualité ne montrent ni valeur manquante, ni doublon, ni déséquilibre entre les classes. "
    "L'exploration révèle une information très redondante : 87 composantes principales suffisent pour garder "
    "90 % de la variance des 784 pixels. La détection d'anomalies a repéré 320 images atypiques, que nous "
    "avons gardées, et 78 étiquettes probablement fausses, que nous avons retirées de l'apprentissage. "
    "Nous avons ensuite comparé cinq modèles de familles différentes en validation croisée stratifiée à "
    "5 plis : "
    "bayésien naïf, régression logistique, k plus proches voisins (KNN), forêt aléatoire et réseau de "
    "neurones convolutif (CNN). Chaque modèle est écrit sous forme de pipeline et ses hyperparamètres, y "
    "compris le nombre de composantes principales, sont réglés par grid search. Le CNN arrive en tête. "
    f"Sur les 10 000 images de test, jamais utilisées avant, il ne se trompe que sur {v(cnn['err'], 2)} % "
    f"des images, contre {v(sec['err'], 2)} % pour le {COURT[SECOND]}, et son AUC est quasi égale à 1. Il "
    "est aussi le seul modèle à avoir presque la même accuracy en apprentissage et en test. Le bootstrap "
    f"donne pour son erreur un intervalle de confiance à 95 % de [{v(100 - b_cnn[2], 2)} % ; "
    f"{v(100 - b_cnn[1], 2)} %] et confirme que l'avantage du CNN n'est pas dû au hasard. Une application "
    "web permet enfin de dessiner un chiffre et de le faire reconnaître par le modèle."))
p_res = trouver("Ce projet applique un processus complet")
for r in p_res.runs:                       # le gabarit surlignait et mettait en italique ce paragraphe
    r.italic = False
    rpr = r._r.rPr
    if rpr is not None:
        for h in rpr.findall(qn("w:highlight")) + rpr.findall(qn("w:shd")):
            rpr.remove(h)
p = trouver("À compléter – visuel de synthèse")
cur = Curseur(p)
cur.image(FIG / "fig0_resume_graphique.png", 16.5)
cur.texte("*Résumé graphique : de la donnée brute au modèle retenu.*").alignment = WD_ALIGN_PARAGRAPH.CENTER
supprimer(p)

# Acronymes (on réécrit le tableau)
ACRONYMES = [
    ("ACP", "Analyse en composantes principales"),
    ("AUC", "Area Under the Curve (aire sous la courbe ROC)"),
    ("CNN", "Convolutional Neural Network (réseau de neurones convolutif)"),
    ("F1", "Moyenne harmonique de la précision et du rappel"),
    ("IC", "Intervalle de confiance"),
    ("IDX", "Format binaire des fichiers MNIST"),
    ("KNN", "k-Nearest Neighbors (k plus proches voisins)"),
    ("LOF", "Local Outlier Factor (facteur local d'anomalie)"),
    ("MAD", "Median Absolute Deviation (écart absolu médian)"),
    ("MLP", "Multilayer Perceptron (perceptron multicouche)"),
    ("MNIST", "Modified National Institute of Standards and Technology (base de données)"),
    ("NB", "Naive Bayes (bayésien naïf)"),
    ("NIST", "National Institute of Standards and Technology (États-Unis)"),
    ("ReLU", "Rectified Linear Unit (fonction d'activation)"),
    ("RF", "Random Forest (forêt aléatoire)"),
    ("RL", "Régression logistique"),
    ("ROC", "Receiver Operating Characteristic (courbe ROC)"),
    ("SVM", "Support Vector Machine (machine à vecteurs de support)"),
    ("t-SNE", "t-distributed Stochastic Neighbor Embedding"),
    ("VC", "Validation croisée"),
]
ta = doc.tables[0]
gabarit = copy.deepcopy(ta.rows[1]._tr)
for r in list(ta.rows)[1:]:
    ta._tbl.remove(r._tr)
for sigle, sens in ACRONYMES:
    tr = copy.deepcopy(gabarit)
    ta._tbl.append(tr)
    for c, t in zip(ta.rows[-1].cells, [sigle, sens]):
        for r in c.paragraphs[0].runs[1:]:
            r._r.getparent().remove(r._r)
        c.paragraphs[0].runs[0].text = t

# Pas de page blanche dans les listes : sauts explicites -> « saut de page avant »
for titre in ["Liste des figures", "Liste des tableaux", "Liste des acronymes"]:
    cible = next((q for q in doc.paragraphs if q.text.strip() == titre), None)
    prec = cible._p.getprevious()
    while prec is not None and prec.tag == W + "p" and not "".join(t.text or "" for t in prec.iter(W + "t")).strip():
        a_saut = any(br.get(W + "type") == "page" for br in prec.iter(W + "br"))
        avant = prec.getprevious()
        if a_saut:
            prec.getparent().remove(prec)
            cible.paragraph_format.page_break_before = True
        prec = avant


# ---------------------------------------------------------------------------
# Outils d'écriture du corps
# ---------------------------------------------------------------------------
cur = Curseur(ancre)
NUM = {"Figure": 0, "Tableau": 1}          # le tableau 1 (acronymes) est avant le corps
REF = {}


def titre(texte, niveau=1, saut=False):
    p = cur.titre(texte, niveau)
    if saut:
        p.paragraph_format.page_break_before = True
    return p


def _indices(par):
    """Notation _{…} et ^{…} dans le texte -> vrais indices / exposants Word."""
    motif = re.compile(r"(_\{[^}]*\}|\^\{[^}]*\})")
    for r in list(par.runs):
        if not motif.search(r.text):
            continue
        morceaux = [m for m in motif.split(r.text) if m]
        rpr = r._r.rPr
        precedent = r._r
        for m in morceaux:
            nouveau = OxmlElement("w:r")
            if rpr is not None:
                nouveau.append(copy.deepcopy(rpr))
            t = OxmlElement("w:t")
            t.text = m[2:-1] if motif.fullmatch(m) else m
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            nouveau.append(t)
            if motif.fullmatch(m):
                rpr_n = nouveau.get_or_add_rPr()
                va = OxmlElement("w:vertAlign")
                va.set(qn("w:val"), "subscript" if m[0] == "_" else "superscript")
                rpr_n.append(va)
            precedent.addnext(nouveau)
            precedent = nouveau
        r._r.getparent().remove(r._r)
    return par


def texte(t, puce=False):
    t = re.sub(r"(\d) (\d{3})\b", "\\1\u202f\\2", t)          # 59 922 : pas de coupure de ligne
    return _indices(cur.texte(t, puce=puce))


def eq(lineaire):
    """Formule en UnicodeMath, convertie en équation Word par word_maj.ps1."""
    p = cur.texte("EQ::" + lineaire)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = False
    return p


def figure(cle, fichier, largeur, legende):
    cur.image(FIG / fichier, largeur)
    NUM["Figure"] += 1
    REF[f"fig:{cle}"] = NUM["Figure"]
    cur.legende("Figure", legende)


def tableau(cle, legende, entetes, lignes, largeurs):
    NUM["Tableau"] += 1
    REF[f"tab:{cle}"] = NUM["Tableau"]
    cur.legende("Tableau", legende)
    t = cur.tableau(entetes, lignes, largeurs, modele=MODELE_TAB)
    for i, row in enumerate(t.rows):          # le tableau reste sur une seule page
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if i < len(t.rows) - 1:
            for c in row.cells:
                for q in c.paragraphs:
                    q.paragraph_format.keep_with_next = True


def code(lignes):
    for ligne in lignes:
        p = cur._suivant()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(ligne)
        r.font.name = "Courier New"
        r.font.size = Pt(8.5)
    cur.dernier.paragraph_format.space_after = Pt(6)


# ===========================================================================
# INTRODUCTION
# ===========================================================================
titre("Introduction")
texte("Lire automatiquement des chiffres écrits à la main est un problème ancien de l'apprentissage "
      "automatique : tri du courrier, lecture des chèques, saisie de formulaires (LeCun et al., 1998). Le jeu "
      "de données MNIST est devenu la référence pour comparer les méthodes de classification d'images "
      "(Deng, 2012).")
texte("Ce rapport suit les étapes d'un processus de data mining. Nous décrivons d'abord l'organisation du "
      "projet et la bibliographie (parties 1 et 2), puis les données, leur qualité et leur exploration "
      "(parties 3 à 5). Nous traitons ensuite les anomalies (partie 6) et le bootstrap (partie 7). La partie 8 "
      "compare cinq modèles de classification, dont nous donnons les formules, et détaille l'ajustement du "
      "meilleur d'entre eux, un réseau de neurones convolutif. Les méthodes **non supervisées** (ACP, t-SNE, "
      "détection d'images atypiques) servent à comprendre et à nettoyer les données, sans utiliser les "
      "étiquettes. Les méthodes **supervisées** apprennent à prédire l'étiquette ; elles sont toutes réglées "
      "et comparées avec les mêmes outils : pipeline, validation croisée stratifiée, grid search, puis "
      "bootstrap sur le test. Notre question est simple : quel modèle "
      "reconnaît le mieux un chiffre manuscrit qu'il n'a jamais vu, et avec quelle précision ?")

# ===========================================================================
# 1. GESTION DE PROJET
# ===========================================================================
titre("1. Gestion de projet")
texte("Le diagramme de Gantt est en annexe 1. Le projet s'étend sur onze semaines, du 28 septembre au "
      "11 décembre 2026. Le code, les données et les résultats sont rangés dans un dossier partagé (Google "
      f"Drive), puis publiés sur [GitHub]({GH}). **Ayi AMAVIGAN** a pris en charge la présentation, la qualité "
      "et l'exploration des données ainsi que la détection d'anomalies (parties 3 à 6). **Aboubakar "
      "COULIBALY** s'est occupé du bootstrap, de la classification, de l'application et de la mise en forme "
      "(parties 7 et 8). La bibliographie et la relecture ont été faites ensemble. La §fig:flow§ montre "
      "l'enchaînement des tâches et les deux points de décision du projet.")
figure("flow", "fig1_flowchart.png", 9.5, "Flowchart des tâches du projet")

# ===========================================================================
# 2. BIBLIOGRAPHIE
# ===========================================================================
titre("2. Bibliographie")
titre("2.1 Résumé de l'article de référence", 2)
texte("*Rana, Kabir et Sobur (2023), « Comparison of the error rates of MNIST datasets using different type "
      "of machine learning model ».* Les auteurs comparent trois familles de modèles sur MNIST : SVM, KNN et "
      "réseau de neurones à une couche cachée. Les 784 pixels sont ramenés entre 0 et 1, puis chaque famille "
      "est testée avec plusieurs réglages (noyau et gamma pour le SVM, nombre de voisins pour le KNN, nombre "
      "de neurones et activation pour le réseau). Le SVM à noyau gaussien (RBF) obtient la plus faible "
      "erreur, 2,08 %, devant le KNN à 3 voisins (2,82 %) et le réseau de neurones (3,80 %) (§fig:rana§).")
figure("rana", "fig2_article_rana2023_fig4.png", 9, "Meilleur taux d'erreur par famille de modèles "
       "(Rana et al., 2023, fig. 4)")
texte("**Limites.** Les réglages sont choisis directement sur le jeu de test, ce qui rend les erreurs "
      "annoncées optimistes. Aucun réseau convolutif n'est testé, alors que c'est la méthode de référence "
      "pour les images. Nous avons donc réglé nos modèles par validation croisée et gardé le test pour "
      "l'évaluation finale.")
titre("2.2 Recherche bibliographique", 2)
texte("MNIST a été créé par LeCun et al. (1998) à partir des bases manuscrites du NIST (Grother, 1995). Le "
      "§tab:biblio§ situe l'article étudié parmi d'autres résultats publiés sur le même jeu de test. Northcutt "
      "et al. (2021) ont aussi montré que quelques étiquettes de MNIST sont fausses, ce qui justifie notre "
      "recherche d'anomalies.")
tableau("biblio", "Taux d'erreur publiés sur le jeu de test MNIST", ["Référence", "Méthode", "Erreur (%)"], [
    ("LeCun et al. (1998)", "Classifieur linéaire", "12,0"),
    ("LeCun et al. (1998)", "KNN (distance euclidienne)", "5,0"),
    ("Rana et al. (2023)", "Réseau de neurones, 150 neurones", "3,8"),
    ("Rana et al. (2023)", "KNN, k = 3", "2,8"),
    ("Rana et al. (2023)", "SVM à noyau gaussien", "2,1"),
    ("LeCun et al. (1998)", "Réseau convolutif LeNet-5", "0,95"),
    ("Cireşan et al. (2012)", "Comité de réseaux convolutifs profonds", "0,23"),
], [5, 8.5, 2.5])

# ===========================================================================
# 3. DONNÉES
# ===========================================================================
titre("3. Présentation des données")
texte("MNIST a été construit par Yann LeCun, Corinna Cortes et Christopher Burges (AT&T Bell Labs, 1998). "
      "Les chiffres viennent de formulaires remplis au début des années 1990 par des employés du Census "
      "Bureau et par des lycéens américains, puis numérisés par le NIST. Chaque chiffre a été réduit dans une "
      "boîte de 20 × 20 pixels, puis centré dans une image de 28 × 28 pixels. Les personnes du test ne sont "
      "pas celles de l'apprentissage : le test mesure donc bien la capacité à lire une écriture inconnue. "
      "Nous avons utilisé les quatre fichiers officiels au format IDX (60 000 images d'apprentissage, 10 000 "
      "de test, chacune avec son étiquette). Un échantillon d'images est donné en annexe 3.")
tableau("typo", "Typologie des variables", ["Variable", "Rôle", "Type", "Valeurs"], [
    ("pixel_0 à pixel_783", "prédicteurs (784)", "quantitative discrète", "niveau de gris de 0 (fond) à 255 (encre)"),
    ("label", "variable cible", "qualitative, 10 modalités", "chiffre de 0 à 9"),
], [3.6, 3.2, 3.8, 5.4])
texte("Il s'agit donc d'un problème de **classification supervisée** : prédire une variable qualitative à "
      "10 classes à partir de 784 variables quantitatives.")

# ===========================================================================
# 4. QUALITÉ
# ===========================================================================
titre("4. Qualité des données")
texte("Le §tab:qualite§ résume nos contrôles. Les fichiers sont conformes, sans valeur manquante ni "
      "doublon. Les classes sont équilibrées : chaque chiffre représente entre 9,0 % (le 5) et 11,2 % (le 1) "
      "des images, et la répartition est la même dans l'apprentissage et le test (test du χ², p = 0,97). "
      "L'accuracy est donc une mesure adaptée. Seul point à corriger : 67 pixels des bords valent toujours 0. "
      "Ils n'apportent aucune information et nous les retirons, ce qui laisse 717 pixels utiles.")
tableau("qualite", "Synthèse des contrôles de qualité", ["Critère", "Contrôle", "Résultat", "Action"], [
    ("Intégrité", "En-têtes des fichiers IDX", "conforme", "aucune"),
    ("Complétude", "Valeurs manquantes", "0", "aucune"),
    ("Validité", "Pixels dans [0 ; 255], étiquettes dans {0, …, 9}", "conforme", "aucune"),
    ("Unicité", "Images en double (apprentissage, test, entre les deux)", "0 / 0 / 0", "aucune"),
    ("Équilibre", "Classe la plus fréquente / la plus rare", "1,24", "aucune"),
    ("Homogénéité", "Classes apprentissage vs test (χ²)", "p = 0,97", "aucune"),
    ("Pertinence", "Pixels toujours nuls", "67", "retirés"),
], [2.8, 7.4, 2.6, 2.6])
texte("**Test du χ² d'homogénéité.** L'hypothèse nulle H_{0} est : « les dix chiffres ont la même "
      "répartition dans l'apprentissage et dans le test ». Avec O_{gk} l'effectif observé du chiffre k dans "
      "le groupe g (apprentissage ou test) et E_{gk} l'effectif attendu sous H_{0} :")
eq("χ^2=∑_(g=1)^2 ∑_(k=0)^9 (O_gk-E_gk )^2/E_gk ,  E_gk=(n_g n_k)/n")
texte("Sous H_{0}, cette statistique suit une loi du χ² à (2 − 1)(10 − 1) = 9 degrés de liberté. Le test "
      "suppose des observations indépendantes et des effectifs attendus d'au moins 5, ce qui est largement "
      "le cas (près de 1 000 images par case). Avec p = 0,97, on ne rejette pas H_{0}.")
texte("Ces contrôles ne détectent pas les étiquettes fausses ni les chiffres illisibles : c'est le rôle de "
      "la détection d'anomalies (partie 6).")

# ===========================================================================
# 5. EXPLORATION
# ===========================================================================
titre("5. Exploration des données")
titre("5.1 Descripteurs statistiques", 2)
texte("Pour résumer une image, nous utilisons la **quantité d'encre**, c'est-à-dire la somme des niveaux de "
      "gris divisée par 255 (un nombre de pixels pleins). En moyenne, 80,9 % des pixels d'une image sont "
      "vides. Le §tab:desc§ montre que les chiffres diffèrent nettement : le 1 utilise en moyenne 59,6 pixels "
      "d'encre, le 0 plus du double (135,9).")
texte("Pour le vérifier, nous utilisons le test de Kruskal-Wallis, qui compare des distributions à partir "
      "des rangs. H_{0} : « la quantité d'encre a la même distribution pour les dix chiffres ». Avec N "
      "images, n_{k} images du chiffre k et R̄_{k} le rang moyen de ses images :")
eq("H=12/(N(N+1)) ∑_(k=0)^9 n_k (R̄_k-(N+1)/2)^2")
texte("Sous H_{0}, H suit approximativement une loi du χ² à 9 degrés de liberté. Le test suppose des "
      "observations indépendantes mais pas de loi normale, ce qui convient ici car l'encre est asymétrique "
      "pour certains chiffres. On rejette H_{0} (p < 0,001) : l'encre dépend bien du chiffre. Ce "
      "descripteur ne suffit pourtant pas à séparer des chiffres de densité proche, comme le 4, le 7 et le 9.")
desc = pd.read_csv(RES / "t5_2_descripteurs_par_classe.csv")
tableau("desc", "Descripteurs par chiffre (jeu d'apprentissage, moyennes)",
        ["Chiffre", "Part (%)", "Encre (pixels pleins)", "Écart-type de l'encre", "Largeur (pixels)"],
        [(int(r.label), v(r.part_pct), v(r.encre_moy), v(r.encre_et), v(r.largeur_moy)) for r in desc.itertuples()],
        [2.2, 2.4, 3.8, 3.8, 3.2])
titre("5.2 Visualisations", 2)
texte("Les images moyennes de chaque chiffre (§fig:moy§, en haut) restent lisibles, ce qui confirme le bon "
      "centrage. Les images d'écart-type (en bas) montrent où les écritures varient le plus, par exemple "
      "l'inclinaison du 1 ou la barre du 7.")
figure("moy", "fig5_2_moyennes_classes.png", 15.5, "Image moyenne (haut) et image d'écart-type (bas) de chaque chiffre")
texte("L'ACP (§fig:acp§) montre que l'information est très redondante : 44 composantes gardent 80 % de la "
      "variance et 87 en gardent 90 %, sur 717 pixels utiles. La projection t-SNE, non linéaire, sépare "
      "bien les dix chiffres, sauf le 4, le 7 et le 9, et le 3, le 5 et le 8, qui restent proches. Nous en "
      "tirons deux idées pour la partie 8 : une ACP peut réduire fortement le nombre de variables, et des "
      "modèles non linéaires seront nécessaires.")
figure("acp", "fig5_4_acp_tsne.png", 16, "Variance expliquée par l'ACP (gauche) et projections de 5 000 images "
       "par ACP et t-SNE (droite)")
titre("5.3 Visualisation originale : l'empreinte radiale", 2)
texte("Pour chaque image, nous avons mesuré la part de l'encre dans 36 secteurs de 10° autour du centre du "
      "chiffre, puis fait la moyenne par chiffre (§fig:radiale§). Le 0 a une empreinte presque ronde. Le 1 "
      "concentre son encre dans deux lobes opposés, à cause de l'inclinaison de l'écriture. Les empreintes du "
      "4 et du 9, ou du 3 et du 5, se ressemblent, ce qui annonce les confusions des modèles.")
figure("radiale", "fig5_5_empreinte_radiale.png", 13.5, "Empreinte radiale : part de l'encre (%) par secteur "
       "de 10° autour du centre du chiffre")
titre("5.4 Carte", 2)
texte("MNIST ne contient pas de données géographiques. Avec les fonds de carte libres Natural Earth, nous "
      "avons placé les lieux de l'histoire des données (§fig:carte§) : collecte dans le Maryland (NIST, Census "
      "Bureau), construction de MNIST dans le New Jersey (Bell Labs), puis auteurs de l'article. Toutes les "
      "écritures sont américaines : un modèle appris sur MNIST risque d'avoir plus de mal avec les habitudes "
      "européennes, comme le 7 barré.")
figure("carte", "fig5_6_carte.png", 13.5, "Des formulaires manuscrits à l'article étudié")

# ===========================================================================
# 6. ANOMALIES
# ===========================================================================
titre("6. Détection d'anomalies")
texte("Nous avons cherché deux types d'anomalies, uniquement dans le jeu d'apprentissage : les **images "
      "atypiques** (style rare, trait très épais) et les **étiquettes fausses** (un 4 étiqueté 9, par "
      "exemple). Le §tab:anom§ résume les méthodes. Pour les images, nous avons combiné une méthode "
      "univariée (z-score robuste de la quantité d'encre, seuil |z| > 3,5) et trois méthodes multivariées "
      "appliquées chiffre par chiffre sur 50 composantes principales : l'erreur de reconstruction d'une ACP, "
      "l'Isolation Forest (Liu et al., 2008) et le LOF (Breunig et al., 2000). Une image est une **anomalie "
      "forte** si au moins deux des trois méthodes la signalent. Ces méthodes sont **non supervisées** : "
      "elles n'utilisent pas l'étiquette.")
texte("Le z-score robuste d'une image i de quantité d'encre e_{i} se calcule avec la médiane et l'écart "
      "absolu médian (MAD) de son chiffre, qui ne sont pas faussés par les valeurs extrêmes :")
eq("z_i=0,6745 (e_i-med(e))/MAD(e),  MAD(e)=med(|e_i-med(e)|)")
texte("**Hypothèse :** à l'intérieur d'un chiffre, la quantité d'encre a une distribution à peu près "
      "symétrique, sans quoi un seuil commun des deux côtés n'aurait pas de sens. Le facteur 0,6745 rend le "
      "z-score comparable à celui d'une loi normale.")
texte("Pour les étiquettes, la méthode est **supervisée** et repose sur une **validation croisée "
      "stratifiée à 5 plis** : chaque image reçoit des probabilités calculées par un modèle qui ne l'a pas "
      "vue pendant son apprentissage. Nous utilisons deux modèles de natures différentes, un KNN à 10 "
      "voisins et un perceptron multicouche, sur 50 composantes principales. Une étiquette y_{i} est "
      "suspecte si, pour les deux modèles, sa probabilité est quasi nulle et qu'ils proposent tous deux le "
      "même autre chiffre avec une probabilité d'au moins 0,8 :")
eq("P̂_(-i) (y=y_i∣x_i )≈0  et  max┬(k≠y_i ) P̂_(-i) (y=k∣x_i )≥0,8")
texte("Ici P̂_{−i} désigne une probabilité estimée sans l'image i. Sans validation croisée, le modèle "
      "aurait appris l'étiquette fausse et la confirmerait.")
tableau("anom", "Méthodes de détection d'anomalies (jeu d'apprentissage de 60 000 images)",
        ["Méthode", "Critère", "Images signalées", "%"], [
            ("Encre (univariée)", "|z| > 3,5 dans son chiffre", "191", "0,32"),
            ("ACP, Isolation Forest, LOF", "1 % des scores les plus forts par chiffre", "606 chacune", "1,01"),
            ("Anomalies fortes", "signalées par au moins 2 méthodes sur 3", "320", "0,53"),
            ("Étiquettes suspectes", "KNN et perceptron contestent l'étiquette", "78", "0,13"),
        ], [4.2, 6.6, 3, 1.6])
texte("Les 320 anomalies fortes sont surtout des styles rares mais lisibles (4 ouverts, 7 barrés, 1 avec "
      "empattement). Les 78 étiquettes suspectes, au contraire, montrent souvent un autre chiffre que "
      "celui annoncé (§fig:etiq§).")
figure("etiq", "fig6_3_etiquettes_suspectes.png", 13, "Exemples d'étiquettes probablement fausses : étiquette "
       "d'origine → chiffre proposé par les deux modèles")
texte("**Décision.** Nous gardons les images atypiques, car elles représentent la vraie diversité des "
      "écritures. Nous retirons les 78 étiquettes suspectes, qui apprendraient au modèle des associations "
      "fausses. Il reste 59 922 images d'apprentissage. Le jeu de test n'est pas modifié.")

# ===========================================================================
# 7. BOOTSTRAP
# ===========================================================================
titre("7. Estimation par bootstrap")
texte("Une accuracy mesurée sur 10 000 images reste une estimation : avec d'autres images de test, on "
      "aurait obtenu une valeur un peu différente. Le bootstrap (Efron et Tibshirani, 1993) mesure cette "
      f"incertitude sans hypothèse sur la loi des données. On tire avec remise {v(10000, 0)} images parmi les "
      f"{v(10000, 0)} du test, on recalcule l'accuracy, et on répète l'opération B = {v(C['bootstrap_B'], 0)} "
      "fois. Si 𝟙_{i} vaut 1 quand l'image i est bien classée et 0 sinon, et si I_{b} est le b-ième "
      "tirage, l'accuracy du tirage b est :")
eq("θ̂_b^*=1/n ∑_(i∈I_b) 𝟙_i,  b=1,…,B")
texte("L'intervalle de confiance à 95 % est formé par les quantiles 2,5 % et 97,5 % de ces B valeurs "
      "(méthode des percentiles) :")
eq("IC_95=[θ̂_(2,5 %)^* ;θ̂_(97,5 %)^* ]")
texte("**Hypothèse.** La méthode suppose seulement que les images de test sont indépendantes et tirées de "
      "la même loi. C'est raisonnable ici : chaque image est un chiffre différent, écrit par des personnes "
      "qui ne sont pas dans l'apprentissage.")
texte("Nous l'appliquons à l'accuracy sur le test des cinq modèles réglés de la partie 8, à l'écart entre "
      f"les deux meilleurs (le CNN et le {COURT[SECOND]}), à l'AUC du CNN et à l'erreur du CNN pour chaque "
      "chiffre. L'écart est calculé sur les mêmes tirages pour les deux modèles, ce qui tient compte du fait "
      "qu'ils sont évalués sur les mêmes images.")
lignes_boot = [(f"Accuracy : {COURT[m]} (%)", v(D["bootstrap_acc"][m][0], 2),
                f"[{v(D['bootstrap_acc'][m][1], 2)} ; {v(D['bootstrap_acc'][m][2], 2)}]") for m in ORDRE5]
lignes_boot += [(f"Écart CNN – {COURT[SECOND]} (points)", v(b_diff[0], 2), f"[{v(b_diff[1], 2)} ; {v(b_diff[2], 2)}]"),
                ("AUC macro du CNN", v(AUC_CNN[0], 5), f"[{v(AUC_CNN[1], 5)} ; {v(AUC_CNN[2], 5)}]")]
tableau("boot", f"Intervalles de confiance bootstrap à 95 % sur le jeu de test (B = {v(D['bootstrap_B'], 0)} ; "
        "1 000 tirages pour l'AUC)", ["Paramètre", "Estimation", "IC à 95 %"], lignes_boot, [7.5, 3.5, 5])
pire = max(err_cl, key=err_cl.get)
meilleur = min(err_cl, key=err_cl.get)
texte("Les intervalles des cinq modèles ne se chevauchent pas, sauf ceux du KNN et de la forêt aléatoire, "
      "très proches. L'intervalle de l'écart entre le CNN et le "
      f"{COURT[SECOND]} ne contient pas 0 : le CNN est meilleur dans {v(D['boot_diff_part_positive_pct'], 0)} % "
      "des tirages, et sa supériorité ne tient pas au hasard. "
      f"Par chiffre (§fig:boot§, à droite), l'erreur du CNN va de {v(err_cl[meilleur], 2)} % (chiffre "
      f"{meilleur}) à {v(err_cl[pire], 2)} % (chiffre {pire}), mais les intervalles se chevauchent : avec "
      "environ 1 000 images par chiffre et si peu d'erreurs, on ne peut pas affirmer qu'un chiffre est plus "
      "difficile qu'un autre.")
figure("boot", "fig7_1_bootstrap.png", 16, "Distribution bootstrap de l'accuracy des deux meilleurs modèles "
       "(gauche) et erreur du CNN par chiffre avec son IC à 95 % (droite)")

# ===========================================================================
# 8. CLASSIFICATION
# ===========================================================================
titre("8. Problème de classification")
texte("À partir des pixels d'une image x, il faut prédire le chiffre y ∈ {0, …, 9}. Les modèles apprennent "
      "sur les 59 922 images conservées et sont évalués une seule fois, à la fin, sur les 10 000 images du "
      "test. Pour comparer et régler les modèles, nous utilisons un sous-échantillon de 12 000 images "
      "d'apprentissage, soit exactement 1 200 images par chiffre, ce qui garde des temps de calcul "
      "raisonnables.")
texte("**Métriques.** Pour un chiffre k, la précision P_{k} est la part des images prédites k qui sont "
      "vraiment des k, et le rappel R_{k} la part des vrais k que le modèle retrouve. Avec VP_{k} les vrais "
      "positifs, FP_{k} les faux positifs et FN_{k} les faux négatifs du chiffre k :")
eq("P_k=〖VP〗_k/(〖VP〗_k+〖FP〗_k ),  R_k=〖VP〗_k/(〖VP〗_k+〖FN〗_k )")
texte("Nous suivons l'accuracy, adaptée car les classes sont équilibrées, et le F1-score macro, qui donne "
      "le même poids à chacun des dix chiffres :")
eq("Accuracy=1/n ∑_(i=1)^n 𝟙(ŷ_i=y_i),  F1_macro=1/10 ∑_(k=0)^9 (2 P_k R_k)/(P_k+R_k)")
texte("Ces deux mesures ne regardent que le chiffre choisi. La **courbe ROC** utilise aussi la probabilité "
      "p̂_{k}(x) donnée par le modèle. Pour le chiffre k contre tous les autres, on fait varier un seuil s et "
      "l'on trace le taux de vrais positifs en fonction du taux de faux positifs :")
eq("TVP_k (s)=P(p̂_k (x)≥s∣y=k),  TFP_k (s)=P(p̂_k (x)≥s∣y≠k)")
texte("L'**AUC** est l'aire sous cette courbe. Elle vaut 0,5 pour un modèle qui répond au hasard et 1 pour "
      "un modèle parfait. Elle s'interprète comme la probabilité qu'un vrai k reçoive une probabilité p̂_{k} "
      "plus forte qu'une image d'un autre chiffre. Nous faisons la moyenne des dix AUC (AUC macro) :")
eq("AUC_k=P(p̂_k (x)>p̂_k (x')∣y=k, y'≠k),  AUC_macro=1/10 ∑_(k=0)^9 AUC_k")
texte("**Validation croisée stratifiée.** On découpe le sous-échantillon en K plis F_{1}, …, F_{K} de même "
      "taille. Le modèle apprend sur K − 1 plis et il est évalué sur le pli restant, et l'on recommence K "
      "fois pour que chaque pli serve une fois d'évaluation. Le score retenu est la moyenne des K scores, "
      "accompagnée de leur écart-type :")
eq("Acc_CV=1/K ∑_(j=1)^K Acc(F_j ),  s_CV=√(1/K ∑_(j=1)^K (Acc(F_j )-Acc_CV )^2 )")
texte("Le découpage est **stratifié** : chaque pli garde la même proportion de chaque chiffre que le "
      "sous-échantillon, soit 10 %. Aucun pli ne se retrouve ainsi avec trop peu de 5 ou trop de 1, ce qui "
      "rend les scores des plis comparables entre eux. Nous utilisons K = 5 pour comparer les modèles et "
      "K = 3 pour l'ajustement du CNN, plus coûteux. Tous les modèles voient exactement les mêmes plis "
      "(graine aléatoire fixée à 503).")

titre("8.1 Pipeline et sélection des prédicteurs", 2)
texte("**Pipeline.** Chaque modèle classique est écrit comme une chaîne de deux étapes (un *pipeline* de "
      "scikit-learn) : une réduction éventuelle par ACP, puis le classifieur. Tout ce qui est appris à "
      "partir des données, y compris les axes de l'ACP, est recalculé sur les seuls plis d'apprentissage à "
      "chaque tour de validation croisée. Sans cela, l'ACP aurait « vu » les images d'évaluation et les "
      "scores seraient trop optimistes : c'est ce qu'on appelle une fuite de données. Le pipeline permet "
      "aussi de régler l'ACP et le modèle en même temps dans le grid search (partie 8.4).")
texte("**Sélection des prédicteurs.** Après le retrait des 67 pixels toujours vides, il reste 717 "
      "prédicteurs très corrélés entre voisins. On peut les remplacer par les premières composantes de "
      "l'ACP. On diagonalise la matrice de covariance des pixels, puis on projette chaque image sur les K "
      "premiers vecteurs propres, rangés dans V_{K} :")
eq("Σ=1/n ∑_(i=1)^n (x_i-x̄)(x_i-x̄)^⊤,  z=V_K^⊤ (x-x̄),  τ_K=(∑_(j=1)^K λ_j)/(∑_(j=1)^717 λ_j )")
texte("Les λ_{j} sont les valeurs propres de Σ, rangées de la plus grande à la plus petite, et τ_{K} est la "
      "part de variance gardée par les K premières composantes. Une première validation croisée stratifiée "
      "à 5 plis avec le KNN (§fig:selk§) montre que l'accuracy est maximale vers 35 à 50 composantes, et "
      "qu'au-delà les composantes ajoutées apportent surtout du bruit. Nous avons donc mis ce choix dans la "
      "grille du grid search (partie 8.4) : pour le bayésien naïf et le KNN, K vaut 20, 35, 50 ou 87 ; pour "
      "la régression logistique et la forêt, on compare les 717 pixels à 50 (et 87) composantes. Les "
      "variables sont donc choisies par validation croisée, comme les autres hyperparamètres. Le CNN reçoit toujours l'image "
      "entière de 28 × 28 pixels, car ses convolutions ont besoin de la position des pixels.")
figure("selk", "fig8_1_selection_acp.png", 9.5, "Accuracy du KNN en validation croisée selon le nombre de "
       "composantes principales")

titre("8.2 Les cinq modèles", 2)
texte("Nous avons choisi cinq modèles de familles différentes (Hastie et al., 2009). On note x le vecteur "
      "des pixels (ou z ses composantes principales) et k ∈ {0, …, 9} un chiffre.")
texte("**1. Bayésien naïf gaussien (NB).** Il applique la formule de Bayes en supposant les variables "
      "indépendantes à l'intérieur de chaque chiffre, chacune suivant une loi normale de moyenne μ_{kj} et "
      "de variance σ_{kj}^{2} estimées sur l'apprentissage :")
eq("ŷ=arg max┬k [P(y=k) ∏_(j=1)^K 1/√(2πσ_kj^2 ) e^(-(z_j-μ_kj )^2/(2σ_kj^2 ))]")
texte("*Hypothèses :* les K composantes sont indépendantes sachant le chiffre, et chacune suit une loi "
      "normale dans chaque chiffre. L'ACP aide un peu, car ses composantes sont non corrélées sur "
      "l'ensemble des images, mais elles ne le sont pas à l'intérieur de chaque chiffre : l'hypothèse reste "
      "fausse, et c'est la principale limite de ce modèle. Pour éviter des variances quasi nulles, on ajoute "
      "à chaque σ_{kj}^{2} une petite quantité ε proportionnelle à la plus grande variance (lissage), réglée "
      "par grid search avec K.")
texte("**2. Régression logistique multinomiale (RL).** Elle modélise la probabilité de chaque chiffre par "
      "une fonction softmax d'une combinaison linéaire des pixels. Les coefficients β sont estimés en "
      "maximisant la vraisemblance, avec une pénalité L2 qui évite des coefficients trop grands. Plus C est "
      "petit, plus la pénalité est forte :")
eq("P(y=k∣x)=e^(β_k0+β_k^⊤ x)/(∑_(l=0)^9 e^(β_l0+β_l^⊤ x) )")
eq("β̂=arg max┬β [∑_(i=1)^n log P(y_i∣x_i )-1/(2C) ∑_(k=0)^9 ‖β_k ‖^2 ]")
texte("*Hypothèses :* les images sont indépendantes, et le logarithme du rapport des probabilités de deux "
      "chiffres est une fonction linéaire des pixels. Les frontières entre chiffres sont donc des "
      "hyperplans, ce qui est trop rigide pour des formes aussi variées.")
texte("**3. k plus proches voisins (KNN).** Pour une nouvelle image, on cherche l'ensemble V(z) des k images "
      "d'apprentissage les plus proches au sens de la distance euclidienne, puis chacune vote pour son "
      "chiffre. Le vote est soit simple (poids w_{i} = 1), soit pondéré par l'inverse de la distance "
      "(w_{i} = 1/d) ; k et le type de vote sont réglés par grid search :")
eq("d(z,z_i )=√(∑_(j=1)^K (z_j-z_ij )^2 ),  ŷ=arg max┬c ∑_(i∈V(z)) w_i 𝟙(y_i=c)")
texte("*Hypothèses :* aucune loi n'est supposée (méthode non paramétrique). On admet seulement que deux "
      "images proches au sens de la distance euclidienne représentent le même chiffre, et que toutes les "
      "composantes comptent autant dans cette distance.")
texte("**4. Forêt aléatoire (RF).** Elle construit M arbres de décision, chacun sur un échantillon "
      "bootstrap des images et en tirant au hasard m variables candidates à chaque nœud (Breiman, 2001). "
      "Chaque nœud est coupé de façon à réduire l'impureté de Gini G, où p_{k} est la part du chiffre k dans "
      "le nœud. La prédiction est le vote majoritaire des arbres T_{b} :")
eq("G=1-∑_(k=0)^9 p_k^2,  ŷ=arg max┬k ∑_(b=1)^M 𝟙(T_b (x)=k)")
texte("À chaque nœud, l'algorithme garde la variable j et le seuil s qui font le plus baisser l'impureté, "
      "en pondérant les deux nœuds fils G_{g} et G_{d} par leurs effectifs n_{g} et n_{d}. Le nombre d'arbres "
      "M (100 ou 300) et le nombre m de variables tirées (√p ou log_{2} p, pour p variables) sont réglés par "
      "grid search :")
eq("ΔG=G-(n_g/n G_g+n_d/n G_d )")
texte("*Hypothèses :* aucune loi n'est supposée. La méthode repose sur le fait que des arbres assez "
      "différents les uns des autres font des erreurs peu corrélées, que le vote moyenne.")
texte("**5. Réseau de neurones convolutif (CNN).** Au lieu de traiter les pixels un par un, il fait "
      "glisser de petits filtres de 3 × 3 pixels sur l'image pour détecter des motifs locaux (bords, "
      "boucles, traits). Chaque filtre c produit une carte de caractéristiques :")
eq("h_(i,j)^((c))=ReLU(∑_(u=1)^3 ∑_(v=1)^3 w_(u,v)^((c)) x_(i+u,j+v)+b^((c)) ),  ReLU(t)=max(0,t)")
texte(f"Notre réseau, proche de LeNet (LeCun et al., 1998), enchaîne deux blocs de deux convolutions (32 puis "
      "64 filtres), chacun suivi d'un max-pooling qui divise la taille de l'image par deux, puis une couche "
      f"de 128 neurones et une sortie softmax à 10 classes, soit {v(N_PARAM, 0)} paramètres. Les poids θ "
      "sont appris en minimisant l'entropie croisée L par descente de gradient (méthode Adam ; Kingma et Ba, "
      "2015), où η est le taux d'apprentissage :")
eq("L(θ)=-1/n ∑_(i=1)^n log P_θ (y_i∣x_i ),  θ←θ-η ∇_θ L(θ)")
texte("Pendant l'apprentissage, le **dropout** éteint au hasard chaque neurone avec une probabilité p, ce "
      "qui oblige le réseau à ne pas dépendre de quelques neurones et limite le surapprentissage "
      "(Srivastava et al., 2014). Le max-pooling garde la plus forte réponse de chaque carré de 2 × 2 "
      "pixels, et la sortie softmax transforme les scores s_{k} de la dernière couche en probabilités :")
eq("m_(i,j)=max┬(u,v∈{0,1}) h_(2i+u,2j+v),  P_θ (y=k∣x)=e^(s_k )/(∑_(l=0)^9 e^(s_l ) )")
texte("*Hypothèses :* aucune loi n'est supposée sur les pixels. L'architecture suppose que l'information "
      "est locale (un trait se lit sur quelques pixels voisins) et qu'un même motif a le même sens partout "
      "dans l'image, d'où des filtres partagés sur toute l'image. Ces deux hypothèses sont vraies pour des "
      "chiffres manuscrits.")

titre("8.3 Point de départ : comparaison en validation croisée", 2)
texte("Nous avons d'abord comparé les cinq modèles avec des réglages de départ simples : 50 composantes "
      "principales pour le bayésien naïf et le KNN, C = 0,1 pour la régression logistique, k = 3 voisins "
      "avec vote pondéré pour le KNN (réglage de l'article), 300 arbres et m = √p pour la forêt, η = 0,001 "
      "et p = 0,25 pour le CNN. Tous sont évalués sur les mêmes 5 plis stratifiés du sous-échantillon : "
      "chaque modèle apprend sur 4 plis (9 600 images, 960 par chiffre) et il est évalué sur le cinquième "
      "(2 400 images), cinq fois de suite (§tab:cv§).")
ordre = sorted(CV, key=lambda k: -CV[k]["acc"])
tableau("cv", "Comparaison des cinq modèles avec leurs réglages de départ (VC stratifiée à 5 plis, 12 000 images)",
        ["Modèle", "Accuracy (%)", "Écart-type (points)", "F1 macro (%)", "Apprentissage (s)"],
        [(k, v(CV[k]["acc"], 2), v(CV[k]["sd"], 2), v(CV[k]["f1"], 2), v(CV[k]["fit_s"], 1)) for k in ordre],
        [5.4, 2.6, 3, 2.6, 2.8])
c_cnn = CV["Réseau convolutif (CNN)"]
texte(f"Le CNN arrive nettement en tête ({v(c_cnn['acc'])} %), avec le plus petit écart-type entre plis. "
      f"Le KNN et la forêt aléatoire suivent, autour de 95 %. La régression logistique "
      f"({v(CV['Régression logistique']['acc'])} %) est limitée par ses frontières linéaires, et le bayésien "
      f"naïf ({v(CV['Bayésien naïf gaussien']['acc'])} %) par son hypothèse d'indépendance, fausse pour des "
      "pixels voisins. Le F1 macro suit l'accuracy : aucun chiffre n'est sacrifié. Le CNN est en revanche "
      "le plus long à entraîner. Ces réglages ont été choisis à la main : la partie suivante vérifie, pour "
      "chaque modèle, s'il existe de meilleurs réglages.")

titre("8.4 Réglage des hyperparamètres par grid search", 2)
texte("Un **hyperparamètre** est un réglage fixé avant l'apprentissage (k pour le KNN, C pour la "
      "régression logistique…), contrairement aux paramètres, que le modèle estime lui-même. Le grid search "
      "teste toutes les combinaisons d'une grille Θ, c'est-à-dire le produit des valeurs choisies pour chaque "
      "hyperparamètre, et garde celle qui a la meilleure accuracy en validation croisée stratifiée :")
eq("θ̂=arg max┬(θ∈Θ) Acc_CV (θ),  |Θ|=∏_(h=1)^H n_h")
texte("Ici n_{h} est le nombre de valeurs testées pour l'hyperparamètre h. Pour le KNN, par exemple, "
      "4 valeurs de K × 4 valeurs de k × 2 types de vote donnent 32 combinaisons, soit 160 apprentissages "
      "avec 5 plis. Grâce au pipeline (partie 8.1), l'ACP est refaite à chaque pli : le nombre K de "
      "composantes est donc réglé exactement comme les autres hyperparamètres. Le §tab:gs5§ donne les "
      "grilles et les combinaisons retenues. Pour le CNN, chaque apprentissage dure plusieurs minutes : sa "
      "grille est plus petite et nous avons utilisé 3 plis au lieu de 5.")
GRILLE_TXT = {
    "Bayésien naïf gaussien": ("K ∈ {20, 35, 50, 87} ; ε ∈ {10⁻⁹, 10⁻³, 10⁻¹}", "K = 87, ε = 10⁻³"),
    "Régression logistique": ("variables ∈ {717 pixels, ACP 50, ACP 87} ; C ∈ {0,01 ; 0,1 ; 1}",
                              "717 pixels, C = 0,1"),
    "KNN": ("K ∈ {20, 35, 50, 87} ; k ∈ {1, 3, 5, 7} ; vote simple ou pondéré", "K = 35, k = 5, vote pondéré"),
    "Forêt aléatoire": ("variables ∈ {717 pixels, ACP 50} ; M ∈ {100, 300} ; m ∈ {√p, log₂ p}",
                        "717 pixels, M = 300, m = √p"),
    "CNN": ("η ∈ {0,001 ; 0,003} ; p ∈ {0,1 ; 0,25 ; 0,4}", f"η = {v(cp['lr'], 3)}, p = {v(cp['dropout'], 2)}"),
}
DEPART = {"Bayésien naïf gaussien": CV["Bayésien naïf gaussien"]["acc"],
          "Régression logistique": CV["Régression logistique"]["acc"], "KNN": CV["KNN (k = 3)"]["acc"],
          "Forêt aléatoire": CV["Forêt aléatoire"]["acc"], "CNN": float(defaut.accuracy_pct)}


def nom_court(m):
    return m if m in ("KNN", "CNN") else COURT[m].capitalize()


tableau("gs5", "Grid search des cinq modèles : grilles testées et accuracy en validation croisée stratifiée "
        "(5 plis ; 3 plis pour le CNN)",
        ["Modèle", "Grille testée", "Nombre", "Combinaison retenue", "Accuracy départ → réglée (%)"],
        [(nom_court(m), GRILLE_TXT[m][0], str(GS5[m]["n_combinaisons"]), GRILLE_TXT[m][1],
          f"{v(DEPART[m], 2)} → {v(GS5[m]['acc'], 2)}") for m in ORDRE5],
        [2.6, 5.6, 1.6, 3.6, 3.1])
texte("**Ce que montre le grid search.** Les gains sont faibles pour les modèles classiques : "
      f"+{v(GS5['Bayésien naïf gaussien']['acc'] - DEPART['Bayésien naïf gaussien'], 2)} point pour le "
      f"bayésien naïf, +{v(GS5['KNN']['acc'] - DEPART['KNN'], 2)} point pour le KNN, et aucun pour la "
      "régression logistique et la forêt, dont les réglages de départ étaient déjà les meilleurs de la "
      "grille. Le grid search montre surtout ce que coûte un mauvais réglage : la pire combinaison donne "
      f"{v(GS5['Bayésien naïf gaussien']['acc_pire'], 1)} % pour le bayésien naïf et "
      f"{v(GS5['Forêt aléatoire']['acc_pire'], 1)} % pour la forêt. Pour la sélection des prédicteurs, "
      "les résultats ne vont pas tous dans le même sens. Le KNN préfère 35 composantes, car la distance "
      "euclidienne est brouillée par les variables peu utiles. Le bayésien naïf préfère 87 composantes, "
      "avec un lissage ε = 10⁻³. La régression logistique et la forêt gardent les 717 pixels, car elles "
      "font elles-mêmes le tri, par les coefficients ou par le choix des variables à chaque nœud.")
texte("Une limite est à garder en tête : la meilleure accuracy du grid search est un peu optimiste, "
      "puisqu'on a choisi la combinaison qui a eu la meilleure note sur ces mêmes plis. Des écarts de "
      "0,1 point entre combinaisons ne sont pas significatifs, avec des écarts-types entre plis de 0,3 à "
      "0,7 point. C'est pour cela que le jeu de test reste à part jusqu'à la fin.")
texte("**Le cas du CNN.** Nous avons réglé les deux hyperparamètres qui comptent le plus pour un petit "
      "réseau :")
texte("le **taux d'apprentissage η**, c'est-à-dire la taille du pas de la descente de gradient. Trop petit, "
      "le réseau apprend lentement ; trop grand, il oscille sans converger. Valeurs testées : 0,001 (valeur "
      "par défaut d'Adam) et 0,003 ;", puce=True)
texte("le **taux de dropout p**, qui règle la force de la régularisation. Trop faible, le réseau risque le "
      "surapprentissage ; trop fort, il n'apprend plus assez. Valeurs testées : 0,1, 0,25 et 0,4.", puce=True)
texte("Les autres réglages sont fixés : l'architecture décrite plus haut, des lots de 128 images, 6 époques "
      "(passages sur les données) et un taux d'apprentissage qui décroît en cosinus d'une époque à l'autre. "
      "Les 6 combinaisons × 3 plis font 18 entraînements, environ 35 minutes de calcul (§tab:gs§).")
lignes = [(v(r.lr, 3), v(r.dropout, 2), v(r.accuracy_pct, 2), v(r.ecart_type_pct, 2)) for r in gs.itertuples()]
tableau("gs", "Grid search du CNN : accuracy moyenne en validation croisée stratifiée à 3 plis",
        ["Taux d'apprentissage η", "Dropout p", "Accuracy (%)", "Écart-type (points)"], lignes, [4.4, 3, 3.6, 4])
gs_lr = gs.groupby("lr").accuracy_pct.mean()
texte(f"La meilleure combinaison est η = {v(cp['lr'], 3)} et p = {v(cp['dropout'], 2)}, avec "
      f"{v(C['cnn_gs_acc'], 2)} %, contre {v(defaut.accuracy_pct, 2)} % pour le réglage de départ. Le taux "
      f"d'apprentissage compte le plus : passer de 0,001 à 0,003 fait gagner en moyenne "
      f"{v(gs_lr[0.003] - gs_lr[0.001], 1)} point, car avec seulement 6 époques un pas plus grand permet "
      "d'aller plus loin dans l'apprentissage. Le dropout joue moins : 0,1 et 0,25 donnent des scores "
      "équivalents, alors que 0,4 régularise trop.")
texte("**Modèles finaux.** Chaque modèle est ensuite réentraîné avec sa combinaison retenue sur les "
      "59 922 images d'apprentissage. Le CNN l'est pendant 12 époques, avec une **augmentation de "
      "données** : à chaque passage, les images sont légèrement tournées (± 10°), agrandies ou réduites "
      "(± 10 %) et décalées (± 2 pixels) au hasard (Simard et al., 2003). Le réseau apprend ainsi que ces "
      "petites variations ne changent pas le chiffre, ce qui est utile pour des chiffres dessinés moins bien "
      f"centrés que ceux de MNIST. Sa perte passe de {v(pertes[0], 2)} à la première époque à "
      f"{v(pertes[-1], 2)} à la dernière.")

titre("8.5 Évaluation sur le jeu de test", 2)
texte("Les cinq modèles finaux sont évalués une seule fois sur les 10 000 images de test. Pour repérer le "
      "surapprentissage, nous calculons aussi leur accuracy sur les images d'apprentissage : un modèle qui "
      "réussit bien mieux sur les images qu'il a apprises que sur des images nouvelles a appris par cœur "
      "plutôt que généralisé (§tab:test§ et §fig:tt§).")
ordre_t = sorted(ORDRE5, key=lambda m: -BIL[m]["acc_test"])
tableau("test", "Modèles réglés : accuracy en apprentissage (59 922 images) et sur le test (10 000 images)",
        ["Modèle", "Apprentissage (%)", "Test (%)", "Écart (points)", "F1 macro test (%)", "AUC test"],
        [(nom_court(m), v(BIL[m]["acc_app"], 2), v(BIL[m]["acc_test"], 2), v(BIL[m]["ecart"], 2),
          v(BIL[m]["f1"], 2), v(AUC_CNN[0], 5) if m == "CNN" else v(BIL[m]["auc"], 4)) for m in ordre_t],
        [3.6, 2.8, 2, 2.4, 2.8, 2.4])
figure("tt", "fig8_7_train_test.png", 14, "Accuracy en apprentissage et sur le test des cinq modèles réglés, "
       "avec l'intervalle de confiance bootstrap à 95 % du test")
texte(f"**Le meilleur modèle est le CNN.** Il ne se trompe que sur {C['cnn_n_erreurs']} images sur 10 000, "
      f"soit {v(cnn['err'], 2)} % d'erreur, contre {v(sec['err'], 2)} % pour le {COURT[SECOND]}, deuxième. Il "
      f"divise par {v(2.08 / cnn['err'], 0)} l'erreur du meilleur modèle de l'article (2,08 %), alors que nous "
      "n'avons jamais utilisé le test pour le régler. Tous les modèles font mieux qu'en validation croisée, "
      "car ils apprennent cette fois sur cinq fois plus d'images.")
texte("**Surapprentissage.** Le KNN et la forêt aléatoire atteignent 100 % en apprentissage, mais perdent "
      f"{v(BIL['KNN']['ecart'], 1)} et {v(BIL['Forêt aléatoire']['ecart'], 1)} points sur le test. Pour le "
      "KNN, ce 100 % ne veut rien dire : chaque image d'apprentissage est sa propre voisine, à distance "
      "nulle. Pour la forêt, les arbres sont développés jusqu'au bout et mémorisent les images. Le bayésien "
      "naïf et la régression logistique ont presque la même accuracy en apprentissage et en test : ces "
      "modèles simples ne surapprennent pas, mais ils sont trop rigides pour bien séparer les chiffres "
      "(sous-apprentissage). Le CNN réunit les deux qualités : très bon en apprentissage "
      f"({v(BIL['CNN']['acc_app'], 2)} %) et presque autant sur le test ({v(BIL['CNN']['acc_test'], 2)} %). "
      "Le dropout et l'augmentation de données l'ont empêché d'apprendre par cœur.")
texte("**Courbes ROC.** Toutes les AUC dépassent 0,98 (§fig:roc§), car l'AUC mesure seulement si le bon "
      "chiffre reçoit une probabilité plus forte que les autres, ce qui est presque toujours le cas. Les "
      "différences apparaissent pour de très faibles taux de faux positifs, d'où l'échelle logarithmique. "
      f"Le CNN est le meilleur ({v(AUC_CNN[0], 5)}, IC bootstrap [{v(AUC_CNN[1], 5)} ; {v(AUC_CNN[2], 5)}]). "
      f"La forêt aléatoire a une AUC plus forte que le KNN ({v(BIL['Forêt aléatoire']['auc'], 4)} contre "
      f"{v(BIL['KNN']['auc'], 4)}) alors que son accuracy est plus faible : avec 5 voisins, les "
      "probabilités du KNN ne prennent que quelques valeurs, ce qui classe moins finement les images.")
figure("roc", "fig8_8_roc.png", 10, "Courbes ROC des cinq modèles sur le test (un chiffre contre les autres, "
       "toutes classes réunies)")
if NET:
    texte(f"**Effet du nettoyage.** Le retrait des 78 étiquettes suspectes n'a pas d'effet mesurable : le KNN "
          f"à 3 voisins appris sur les 60 000 images d'origine fait {NET['n_erreurs_sans']} erreurs sur le "
          f"test, contre {NET['n_erreurs_avec']} après nettoyage. 78 images sur 60 000 pèsent trop peu pour "
          "changer le résultat ; le nettoyage reste une précaution qui évite d'apprendre des associations "
          "fausses.")
conf = ", ".join(re.sub(r"\((\d+)\)", r"(\1 fois)", c) for c in C["cnn_confusions"][:3])
texte(f"**Matrice de confusion.** Celle du CNN (§fig:conf§) montre des erreurs dispersées. Les plus "
      f"fréquentes sont : {conf}. Elles concernent des chiffres de forme proche, déjà repérés lors de "
      "l'exploration. Les matrices des cinq modèles (annexe 3) montrent que la confusion du 4 avec le 9 "
      "revient pour tous les modèles, et que le bayésien naïf et la régression logistique confondent aussi "
      "souvent le 5 avec le 3 et le 2 avec le 8. Les images mal classées par le CNN "
      "(annexe 3) sont souvent difficiles à lire, même pour nous.")
figure("conf", "fig8_4_confusion_cnn.png", 8.5, "Matrice de confusion du CNN sur le test (% de chaque chiffre réel)")

titre("8.6 Test sur nos propres chiffres", 2)
texte(f"Pour vérifier le modèle hors de MNIST, nous l'avons testé sur {EXT['n_images']} chiffres écrits avec "
      f"{EXT['n_polices']} polices de Windows : {round(EXT['accuracy_pct'] * EXT['n_images'] / 100)} sont "
      f"reconnus (annexe 3). Nous avons aussi mis en ligne une [application]({APP}) (annexe 4) : on y dessine "
      f"un chiffre et le modèle le reconnaît ; {DESSIN['n_ok']} chiffres dessinés sur {DESSIN['n']} ont été "
      "bien lus. L'application refuse aussi les dessins qui ne sont pas des chiffres.")

# ===========================================================================
# CONCLUSION
# ===========================================================================
titre("Conclusion")
texte("Ce projet nous a fait parcourir toutes les étapes d'une étude de data mining. MNIST est propre sur "
      "le plan technique, mais la détection d'anomalies a tout de même révélé 78 étiquettes probablement "
      "fausses. L'exploration a montré que l'information est très redondante, ce qui a guidé la réduction "
      "par ACP.")
texte("Les cinq modèles ont été construits sous forme de pipelines et réglés par grid search en "
      "validation croisée stratifiée, le nombre de composantes principales faisant partie de la grille. Le "
      f"réseau convolutif est le meilleur : il reconnaît {v(cnn['acc'], 2)} % des 10 000 images de test, avec "
      f"un intervalle de confiance bootstrap de [{v(b_cnn[1], 2)} % ; {v(b_cnn[2], 2)} %], et son AUC est "
      "quasi égale à 1. C'est aussi le seul modèle à la fois très performant et sans surapprentissage. Le "
      "grid search a peu amélioré les modèles classiques, mais il a confirmé que nos réglages étaient "
      "solides et montré ce que coûte un mauvais réglage.")
texte("Nous en retenons trois recommandations : choisir un CNN pour ce type d'images, régler les modèles "
      "par validation croisée en gardant le test pour la fin, et donner un intervalle de confiance avec "
      "chaque performance. Il resterait à entraîner le modèle sur des écritures plus variées, européennes "
      "notamment.")

# ===========================================================================
# RÉFÉRENCES
# ===========================================================================
titre("Références bibliographiques")
for ref in [
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.",
    "Breunig, M. M., Kriegel, H.-P., Ng, R. T. & Sander, J. (2000). LOF: Identifying density-based local "
    "outliers. Proceedings of the ACM SIGMOD International Conference on Management of Data, 93-104.",
    "Cireşan, D., Meier, U. & Schmidhuber, J. (2012). Multi-column deep neural networks for image "
    "classification. IEEE Conference on Computer Vision and Pattern Recognition, 3642-3649.",
    "Deng, L. (2012). The MNIST database of handwritten digit images for machine learning research. IEEE "
    "Signal Processing Magazine, 29(6), 141-142.",
    "Efron, B. & Tibshirani, R. J. (1993). An introduction to the bootstrap. Chapman & Hall.",
    "Grother, P. J. (1995). NIST Special Database 19: Handprinted forms and characters database. National "
    "Institute of Standards and Technology.",
    "Hastie, T., Tibshirani, R. & Friedman, J. (2009). The elements of statistical learning (2e éd.). "
    "Springer.",
    "Kingma, D. P. & Ba, J. (2015). Adam: A method for stochastic optimization. International Conference on "
    "Learning Representations.",
    "LeCun, Y., Bottou, L., Bengio, Y. & Haffner, P. (1998). Gradient-based learning applied to document "
    "recognition. Proceedings of the IEEE, 86(11), 2278-2324.",
    "Liu, F. T., Ting, K. M. & Zhou, Z.-H. (2008). Isolation forest. IEEE International Conference on Data "
    "Mining, 413-422.",
    "Natural Earth (2024). Free vector and raster map data. https://www.naturalearthdata.com",
    "Northcutt, C. G., Athalye, A. & Mueller, J. (2021). Pervasive label errors in test sets destabilize "
    "machine learning benchmarks. NeurIPS Datasets and Benchmarks Track.",
    "Rana, M. S., Kabir, M. H. & Sobur, A. (2023). Comparison of the error rates of MNIST datasets using "
    "different type of machine learning model. North American Academic Research, 6(5), 173-181. "
    "https://doi.org/10.5281/zenodo.8010602",
    "Simard, P. Y., Steinkraus, D. & Platt, J. C. (2003). Best practices for convolutional neural networks "
    "applied to visual document analysis. International Conference on Document Analysis and Recognition, "
    "958-963.",
    "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. & Salakhutdinov, R. (2014). Dropout: A simple "
    "way to prevent neural networks from overfitting. Journal of Machine Learning Research, 15, 1929-1958.",
]:
    p = texte(ref)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.left_indent = Pt(14)
    p.paragraph_format.first_line_indent = Pt(-14)

# ===========================================================================
# ANNEXES
# ===========================================================================
titre("Annexes", saut=True)
titre("Annexe 1 – Diagramme de Gantt", 2)
figure("gantt", "figA1_gantt.png", 16, "Diagramme de Gantt de la SAÉ (semaines du 28 septembre au 11 décembre 2026)")

titre("Annexe 2 – Code", 2)
texte(f"Tout le code est sur [GitHub]({GH}). Chaque lien ouvre le fichier complet.")
for chemin, role in [
        ("notebooks/SAE503_MNIST_exploration.ipynb", "parties 3 à 5 : données, qualité, exploration"),
        ("notebooks/SAE503_MNIST_anomalies.ipynb", "partie 6 : détection d'anomalies"),
        ("scripts/modelisation.py", "partie 8 : ACP, cinq modèles, grid search et entraînement du CNN"),
        ("scripts/complements_p8.py", "parties 7 et 8 : pipelines et grid search des modèles classiques, "
                                      "apprentissage / test, ROC et AUC, bootstrap"),
        ("scripts/cnn.py", "architecture et entraînement du CNN (PyTorch)"),
        ("scripts/test_chiffres_externes.py", "test sur les chiffres écrits avec des polices"),
        ("app/app.py", "application Streamlit"),
]:
    texte(f"[{chemin}]({gh(chemin)}) : {role}", puce=True)
texte("Extrait 1 : pipeline et grid search du KNN en validation croisée stratifiée (partie 8.4).")
code([
    "cv5 = StratifiedKFold(5, shuffle=True, random_state=503)",
    "pipe = Pipeline([(\"acp\", PCA()), (\"modele\", KNeighborsClassifier())])",
    "grille = {\"acp__n_components\": [20, 35, 50, 87], \"modele__n_neighbors\": [1, 3, 5, 7],",
    "          \"modele__weights\": [\"uniform\", \"distance\"]}",
    "gs = GridSearchCV(pipe, grille, cv=cv5, scoring=\"accuracy\", return_train_score=True)",
    "gs.fit(Xs, ys)                    # l'ACP est réapprise sur les plis d'apprentissage",
])
texte("Extrait 2 : grid search du CNN en validation croisée stratifiée à 3 plis (partie 8.4).")
code([
    "for lr in [1e-3, 3e-3]:",
    "    for dropout in [0.1, 0.25, 0.4]:",
    "        scores = []",
    "        for a, v in StratifiedKFold(3, shuffle=True, random_state=503).split(Xs, ys):",
    "            m = cnn.entrainer(Xs_img[a], ys[a], epoques=6, lr=lr, dropout=dropout)",
    "            scores.append(accuracy_score(ys[v], cnn.probabilites(m, Xs_img[v]).argmax(1)))",
    "        resultats.append({\"lr\": lr, \"dropout\": dropout, \"accuracy\": np.mean(scores)})",
])
texte("Extrait 3 : intervalle de confiance bootstrap de l'écart d'accuracy entre deux modèles (partie 7).")
code([
    "tirages = rng.integers(0, n, size=(B, n))        # B échantillons de n images, avec remise",
    "boot_cnn = 100 * ok_cnn[tirages].mean(1)          # ok_cnn[i] = 1 si l'image i est bien classée",
    "boot_2 = 100 * ok_2[tirages].mean(1)",
    "ic = np.percentile(boot_cnn - boot_2, [2.5, 97.5])",
])

titre("Annexe 3 – Figures complémentaires", 2)
figure("ech", "fig3_1_echantillon.png", 10, "Échantillon aléatoire de 12 images par chiffre (apprentissage)")
figure("comp", "fig8_2_comparaison_modeles.png", 15.5, "Accuracy en validation croisée à 5 plis (gauche) et "
       "temps d'apprentissage (droite) des cinq modèles avec leurs réglages de départ")
figure("confs", "fig8_9_confusions.png", 16.5, "Matrices de confusion des cinq modèles réglés sur le test "
       "(% de chaque chiffre réel, hors diagonale)")
figure("err", "fig8_5_erreurs_cnn.png", 15.5, "Images du test mal classées par le CNN avec la plus forte "
       "confiance (chiffre réel → chiffre prédit)")
figure("ext", "fig8_6_chiffres_externes.png", 11, "Chiffres écrits avec 12 polices de Windows : chiffre prédit "
       "au-dessus de chaque image (vert : correct, rouge : erreur)")

titre("Annexe 4 – Application en ligne", 2)
texte(f"L'application est accessible à l'adresse [mnist-reconnaissance-chiffres.streamlit.app]({APP}). On peut "
      "y dessiner un chiffre, tirer une image du test ou importer la photo d'un chiffre écrit sur papier. Le "
      "modèle affiche le chiffre reconnu et les probabilités des dix classes (§fig:app1§). Comme un "
      "classifieur répond toujours un chiffre, l'application filtre d'abord les dessins : elle refuse un "
      "tracé qui couvre plus de 45 % du cadre, puis un second réseau, entraîné à distinguer les chiffres de "
      f"dessins quelconques, écarte le reste ({v(DET['non_chiffres_rejetes_pct'], 1)} % des dessins "
      f"quelconques refusés, {v(DET['chiffres_test_acceptes_pct'], 1)} % des chiffres du test acceptés ; "
      "§fig:app2§).")
figure("app1", "figA4_application_chiffre.png", 13.5, "Application en ligne : un 3 dessiné à la souris est reconnu")
figure("app2", "figA4_application_refus.png", 13.5, "Application en ligne : un cadre entièrement rempli est refusé")
texte("Pour les photos, le fond gris du papier était d'abord pris pour de l'encre. Nous avons ajouté une "
      "préparation propre aux photos (soustraction du fond, seuil d'Otsu, épaississement du trait) : un 7 "
      f"barré photographié au téléphone est alors reconnu à {v(PHOTO['nouveau']['confiance_pct'], 0)} % "
      "(§fig:photo§).")
figure("photo", "figA4_photo.png", 14, "Photo d'un 7 barré : image vue par le modèle avant et après la "
       "correction de la préparation des photos")

# ---------------------------------------------------------------------------
# Renvois (§fig:…§, §tab:…§) et numéros des légendes
# ---------------------------------------------------------------------------
def renvoi(m):
    genre, cle = m.group(1), m.group(2)
    n = REF[f"{genre}:{cle}"]
    return f"figure {n}" if genre == "fig" else f"tableau {n}"


for t in doc.element.body.iter(W + "t"):
    if t.text and "§" in t.text:
        t.text = re.sub(r"§(fig|tab):(\w+)§", renvoi, t.text)
for genre in ("Figure", "Tableau"):
    n = 0
    for q in doc.paragraphs:
        for f in q._p.iter(W + "fldSimple"):
            if f"SEQ {genre}" in f.get(W + "instr"):
                n += 1
                for t in f.iter(W + "t"):
                    t.text = str(n)

times_partout(doc)
sortie = P / "rapport" / "AMAVIGAN_COULIBALY_rapport_SAE503.docx"
doc.save(sortie)
print(sortie)
print({k: n for k, n in REF.items()})
