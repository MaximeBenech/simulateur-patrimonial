# -*- coding: utf-8 -*-
"""
graphiques.py
=============

Fonctions de visualisation pour un `Portefeuille` déjà projeté
(déterministe et/ou Monte-Carlo). Toutes les fonctions prennent un objet
Portefeuille en entrée (ou, pour repartition_poches, un Placement) et
utilisent matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt


# =======================================================================
# Graphiques déterministes (généralisation du script de base)
# =======================================================================

def tracer_deterministe(portefeuille, cle, titre, ylabel, avec_temoin=False):
    """
    Trace, pour chaque placement, l'évolution de `cle` (ex: "capital_reel")
    issue de la projection déterministe (placement.historique). Reprend le
    comportement du script de base fourni (une courbe par placement +
    étiquette de la valeur finale).

    Paramètres
    ----------
    portefeuille : Portefeuille
        Doit avoir déjà une projection déterministe (projeter_deterministe()).
    cle : str
        "capital_nominal", "capital_reel", "gain_nominal" ou "gain_reel".
    titre : str
    ylabel : str
    avec_temoin : bool, optionnel (défaut False)
        Ajoute, pour chaque placement, un pointillé de la même couleur : ce que vaudrait
        le même argent laissé sur un compte à 0 % (seulement pour les capitaux et le
        gain en pouvoir d'achat).
    """
    annees = list(range(1, portefeuille.annees_projection + 1))

    plt.figure(figsize=(11, 6))
    for p in portefeuille.placements:
        valeurs = [x[cle] for x in p.historique]
        plt.plot(annees, valeurs, marker="o", linewidth=2.2, label=p.nom, color=p.couleur)
        plt.annotate(
            f"{valeurs[-1]:.0f} €", (annees[-1], valeurs[-1]),
            xytext=(6, 0), textcoords="offset points", fontsize=9, color=p.couleur,
        )
        if avec_temoin:
            t = _serie_temoin_deterministe([p], cle)
            if t is not None:
                plt.plot(annees, t, linestyle="--", linewidth=1.2, color=p.couleur, alpha=0.7)

    plt.title(titre)
    plt.xlabel("Année")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# =======================================================================
# 4.2.1 / 4.2.2 — Comparaison des capitaux / gains avec incertitude (MC)
# =======================================================================

def _comparer_avec_incertitude(portefeuille, cle, titre, ylabel, avec_temoin=False):
    """Fonction interne, partagée par comparer_capitaux() et comparer_gains()."""
    if portefeuille.resultats_mc is None:
        raise ValueError("Aucune projection Monte-Carlo disponible. "
                          "Appeler portefeuille.projeter_monte_carlo() d'abord.")

    annees = np.arange(1, portefeuille.annees_projection + 1)

    fig, ax = plt.subplots(figsize=(11, 6))
    for p in portefeuille.placements:
        valeurs = p.resultats_mc[cle]          # forme (n_simulations, annees)
        moyenne = valeurs.mean(axis=0)
        ecart_type = valeurs.std(axis=0)

        ax.plot(annees, moyenne, marker="o", linewidth=2.2, label=p.nom, color=p.couleur)
        ax.fill_between(
            annees, moyenne - ecart_type, moyenne + ecart_type,
            color=p.couleur, alpha=0.15,
        )
        if avec_temoin:
            t = _temoin_mc(p.resultats_mc, cle)
            if t is not None:
                ax.plot(annees, t.mean(axis=0), linestyle="--", linewidth=1.2,
                        color=p.couleur, alpha=0.7)

    ax.set_title(titre)
    ax.set_xlabel("Année")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()


def comparer_capitaux(portefeuille, cle="capital_reel", avec_temoin=False):
    """
    Courbes d'évolution du capital de chaque placement (moyenne des
    scénarios Monte-Carlo), avec une zone ombrée représentant
    moyenne ± 1 écart-type (incertitude). avec_temoin=True ajoute, pour chaque
    placement, un pointillé de même couleur : le même argent sur un compte à 0 %.
    """
    _comparer_avec_incertitude(
        portefeuille, cle,
        titre="Évolution du capital (moyenne ± 1 écart-type, Monte-Carlo)",
        ylabel="€ constants" if "reel" in cle else "€ nominaux",
        avec_temoin=avec_temoin,
    )


def comparer_gains(portefeuille, cle="gain_reel", avec_temoin=False):
    """
    Courbes d'évolution du gain net de chaque placement (moyenne des
    scénarios Monte-Carlo), avec une zone ombrée représentant
    moyenne ± 1 écart-type (incertitude). avec_temoin=True ajoute, pour chaque
    placement, un pointillé de même couleur : le même argent sur un compte à 0 %.
    """
    _comparer_avec_incertitude(
        portefeuille, cle,
        titre="Évolution du gain net (moyenne ± 1 écart-type, Monte-Carlo)",
        ylabel="€ constants" if "reel" in cle else "€ nominaux",
        avec_temoin=avec_temoin,
    )


# =======================================================================
# 4.1 — Histogramme du patrimoine final (Monte-Carlo), décomposé par placement
# =======================================================================

def histogramme_patrimoine_final(portefeuille, cle="capital_reel", n_bins=30, titre=None, ax=None):
    """
    Histogramme (au sens usuel : x = valeur, y = nombre de scénarios) du
    patrimoine final simulé (dernière année de la projection Monte-Carlo),
    avec chaque barre découpée en sections colorées représentant la
    contribution moyenne de chaque placement dans cette tranche de valeurs.

    Méthode : on calcule d'abord un histogramme classique du total (bornes
    de bacs + effectifs). Puis, pour chaque bac, on calcule la part moyenne
    (en %) de chaque placement dans le total, parmi les scénarios tombant
    dans ce bac. La hauteur de chaque section colorée d'une barre = effectif
    du bac × part moyenne du placement. La somme des sections reconstitue
    donc exactement la hauteur totale de la barre (l'effectif du bac).

    Paramètres
    ----------
    portefeuille : Portefeuille
        Doit avoir déjà une projection Monte-Carlo.
    cle : str, optionnel (défaut "capital_reel")
        "capital_reel", "capital_nominal", "gain_reel" ou "gain_nominal".
    n_bins : int, optionnel (défaut 30)
        Nombre de bacs de l'histogramme.
    titre : str, optionnel
    ax : matplotlib Axes, optionnel
        Si fourni, le graphique est dessiné dedans (sous-graphique d'une page) et
        la fonction ne crée ni ne ferme de figure. Sinon, figure autonome.
    """
    if portefeuille.resultats_mc is None:
        raise ValueError("Aucune projection Monte-Carlo disponible. "
                          "Appeler portefeuille.projeter_monte_carlo() d'abord.")

    total = portefeuille.resultats_mc[cle][:, -1]
    n_simulations = len(total)

    # Plage tronquée aux percentiles 0,1 % – 99,9 % : quelques scénarios extrêmes
    # n'étirent plus l'axe (ils restent comptés dans les statistiques, pas dans les barres).
    bas_plage, haut_plage = np.percentile(total, [0.1, 99.9])
    effectifs, bornes = np.histogram(total, bins=n_bins, range=(bas_plage, haut_plage))
    largeur = bornes[1] - bornes[0]
    centres = (bornes[:-1] + bornes[1:]) / 2

    autonome = ax is None
    if autonome:
        fig, ax = plt.subplots(figsize=(11, 6))
    bas = np.zeros(n_bins)

    for p in portefeuille.placements:
        valeurs_p = p.resultats_mc[cle][:, -1]
        hauteurs = np.zeros(n_bins)

        for i in range(n_bins):
            if i < n_bins - 1:
                masque = (total >= bornes[i]) & (total < bornes[i + 1])
            else:
                masque = (total >= bornes[i]) & (total <= bornes[i + 1])
            if masque.sum() == 0:
                continue
            part_moyenne = (valeurs_p[masque] / total[masque]).mean()
            hauteurs[i] = effectifs[i] * part_moyenne

        ax.bar(centres, hauteurs, width=largeur * 0.95, bottom=bas,
               label=p.nom, color=p.couleur)
        bas += hauteurs

    # Compte à 0 % : ligne verticale à la valeur moyenne du témoin, et part des scénarios
    # où le portefeuille finit en dessous (même simulation).
    temoin = _temoin_mc(portefeuille.resultats_mc, cle)
    if temoin is not None:
        valeur_t = float(temoin[:, -1].mean())
        part = float(np.mean(total < temoin[:, -1]))
        ax.axvline(valeur_t, linestyle="--", linewidth=1.8, color=COULEUR_TEMOIN,
                   label=f"{LIBELLE_TEMOIN} : {valeur_t:.0f} € ({100 * part:.0f} % des scénarios en dessous)")
        # l'axe doit pouvoir montrer la ligne même si elle sort de la plage des barres
        gauche, droite = ax.get_xlim()
        marge = 0.03 * (droite - gauche)
        ax.set_xlim(min(gauche, valeur_t - marge), max(droite, valeur_t + marge))
    ax.set_title(titre or f"Distribution du patrimoine final ({n_simulations} scénarios)")
    ax.set_xlabel(f"{cle.replace('_', ' ')} (€)")
    ax.set_ylabel("Nombre de scénarios")
    ax.legend()
    if autonome:
        plt.tight_layout()
        plt.show()


# =======================================================================
# Briques réutilisables : chaque fonction dessine dans un `ax` donné
# =======================================================================
#
# Les fonctions publiques (comparer_scenarios, repartition_poches...) et les
# "pages" ci-dessous partagent ces briques : on écrit chaque graphique une seule
# fois, puis on l'assemble en figure autonome ou en sous-graphique d'une page.

# Palette lisible aussi en cas de daltonisme : vermillon / bleu / vert bleuté.
# Les autres noms de scénarios reçoivent les couleurs par défaut de matplotlib.
COULEURS_SCENARIOS = {
    "pessimiste": "#d55e00",
    "central": "#0072b2",
    "optimiste": "#009e73",
}

# Formats d'affichage des pages.
#   "ecran" : grandes figures (à faire défiler dans Spyder / une fenêtre) ;
#   "a4"    : paysage A4 (29,7 x 21 cm), pour un export PDF / un rapport.
FORMATS = {
    "ecran": {"police": 11, "page1": (16, 9), "page2": (26, 13.5), "page3": (22, 13)},
    "a4": {"police": 7, "page1": (11.69, 8.27), "page2": (11.69, 8.27), "page3": (11.69, 8.27)},
}


def _format(nom):
    if nom not in FORMATS:
        raise ValueError(f"Format {nom!r} inconnu (attendu : {list(FORMATS)}).")
    return FORMATS[nom]


def _label_unite(cle):
    return "€ constants" if "reel" in cle else "€ nominaux"


def _graduer_annees(ax, n):
    """Une graduation par année (si l'horizon est raisonnable)."""
    if n <= 15:
        ax.set_xticks(np.arange(1, n + 1))


def _annees_a_etiqueter(etiquettes, n):
    """Convertit `etiquettes` (None, "toutes" ou liste d'années 1..n) en liste d'années."""
    if etiquettes is None:
        return []
    if etiquettes == "toutes":
        return list(range(1, n + 1))
    return [a for a in etiquettes if 1 <= a <= n]


def _etiqueter_valeurs(ax, annees, valeurs, annees_choisies, couleur="black",
                       dessous=False, gras_dernier=True):
    """Écrit la valeur (sans séparateur de milliers) au-dessus (ou dessous) des points choisis."""
    n = len(annees)
    for a in annees_choisies:
        v = valeurs[a - 1]
        ax.annotate(f"{v:.0f}", (annees[a - 1], v), xytext=(0, -9 if dessous else 6),
                    textcoords="offset points", ha="center", va="top" if dessous else "bottom",
                    fontsize="small", color=couleur,
                    fontweight="bold" if (gras_dernier and a == n) else "normal")


# Témoin « compte à 0 % » : tous les versements programmés laissés sur un compte sans
# rendement (voir simulation.py). Tracé en pointillés gris sur les graphiques où la
# comparaison a un sens (capital réel, gain en pouvoir d'achat).
COULEUR_TEMOIN = "#6b6b6b"
LIBELLE_TEMOIN = "Compte à 0 %"
_CLE_TEMOIN = {
    "capital_reel": "temoin_capital_reel",
    "capital_nominal": "temoin_capital_nominal",
    "gain_reel": "temoin_gain_reel",
}


def _serie_temoin_deterministe(placements, cle):
    """Somme des témoins déterministes des `placements` (liste), année par année, ou None."""
    ck = _CLE_TEMOIN.get(cle)
    if ck is None or not placements or any(not p.historique for p in placements):
        return None
    if any(ck not in h for p in placements for h in p.historique):
        return None
    return np.sum([[h[ck] for h in p.historique] for p in placements], axis=0)


def _temoin_mc(resultats, cle):
    """Tableau (n_simulations, annees) du témoin Monte-Carlo pour `cle`, ou None."""
    ck = _CLE_TEMOIN.get(cle)
    if ck is None or resultats is None or ck not in resultats:
        return None
    return resultats[ck]


def _tracer_temoin(ax, annees, valeurs, legende=True, annoter="dessous", sous=True):
    """
    Ligne pointillée grise du compte à 0 %, avec sa valeur finale.
    legende=True : entrée dans la légende ; annoter : "dessous" (sous la courbe),
    "droite" (texte à droite, pour les graphes à marge droite) ou None ;
    sous : pour "droite", écrit le texte sous le point (True) ou au-dessus (False), afin
    de ne pas chevaucher l'étiquette d'une courbe voisine.
    """
    ax.plot(annees, valeurs, linestyle="--", linewidth=1.8, color=COULEUR_TEMOIN,
            label=LIBELLE_TEMOIN if legende else None, zorder=4)
    if annoter == "dessous":
        ax.annotate(f"{valeurs[-1]:.0f} €", (annees[-1], valeurs[-1]), xytext=(-4, -8),
                    textcoords="offset points", ha="right", va="top", fontsize="small",
                    color=COULEUR_TEMOIN, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    elif annoter == "droite":
        ax.annotate(f"{LIBELLE_TEMOIN}\n{valeurs[-1]:.0f} €", (annees[-1], valeurs[-1]),
                    xytext=(5, -7 if sous else 7), textcoords="offset points",
                    va="top" if sous else "bottom", fontsize="small",
                    color=COULEUR_TEMOIN)


def _dessiner_deterministe_total(ax, portefeuille, cle, etiquettes=None):
    """
    Projection déterministe du PORTEFEUILLE : aires empilées par placement
    (gains positifs au-dessus de zéro, négatifs en dessous), avec la ligne du total.
    """
    n = portefeuille.annees_projection
    annees = np.arange(1, n + 1)
    series = [[h[cle] for h in p.historique] for p in portefeuille.placements]
    couleurs = [p.couleur for p in portefeuille.placements]
    series_arr = np.array(series, dtype=float)
    # Parties positives empilées au-dessus de zéro, parties négatives en dessous : un
    # placement dont le gain est négatif (rendement < inflation) descend sous l'axe
    # au lieu de s'empiler à l'envers.
    ax.stackplot(annees, np.clip(series_arr, 0, None), labels=[p.nom for p in portefeuille.placements],
                 colors=couleurs, alpha=0.9)
    if (series_arr < 0).any():
        ax.stackplot(annees, np.clip(series_arr, None, 0), colors=couleurs, alpha=0.9)
        ax.axhline(0, color="#555555", linewidth=0.8)
    total = np.sum(series, axis=0)
    ax.plot(annees, total, color="black", linewidth=1.5)
    temoin = _serie_temoin_deterministe(portefeuille.placements, cle)
    if temoin is not None:
        _tracer_temoin(ax, annees, temoin)
    if etiquettes is None:
        ax.annotate(f"{total[-1]:.0f} €", (annees[-1], total[-1]), xytext=(-4, 6),
                    textcoords="offset points", ha="right", fontsize="small", fontweight="bold")
    else:
        _etiqueter_valeurs(ax, annees, total, _annees_a_etiqueter(etiquettes, n))
    ax.set_xlabel("Année")
    ax.legend(loc="upper left", fontsize="x-small", ncol=2)
    ax.grid(alpha=0.3)
    _graduer_annees(ax, n)


def _dessiner_mc_total(ax, portefeuille, cle, bande="percentiles", niveaux=(10, 90),
                       etiquettes=None, resume_final=False):
    """
    Projection Monte-Carlo du PORTEFEUILLE : moyenne des simulations et bande
    d'incertitude.

    bande = "percentiles" : zone entre les percentiles `niveaux` (10 % et 90 %
        par défaut : 80 % des simulations tombent dedans). Même définition que
        la colonne des scénarios, pour pouvoir comparer.
    bande = "ecart_type"  : moyenne ± 1 écart-type (convention de
        comparer_capitaux / comparer_gains).
    """
    if portefeuille.resultats_mc is None:
        raise ValueError("Aucune projection Monte-Carlo disponible. "
                          "Appeler portefeuille.projeter_monte_carlo() d'abord.")
    valeurs = portefeuille.resultats_mc[cle]
    annees = np.arange(1, valeurs.shape[1] + 1)
    moyenne = valeurs.mean(axis=0)
    if bande == "ecart_type":
        et = valeurs.std(axis=0)
        bas, haut = moyenne - et, moyenne + et
        etiquette = "moyenne ± 1 écart-type"
    else:
        bas, haut = np.percentile(valeurs, niveaux, axis=0)
        etiquette = f"bande {niveaux[0]}–{niveaux[1]} %"
    couleur = "#444444"
    ax.fill_between(annees, bas, haut, color=couleur, alpha=0.2, label=etiquette)
    ax.plot(annees, moyenne, marker="o", linewidth=2.2, color=couleur, label="moyenne")
    temoin = _temoin_mc(portefeuille.resultats_mc, cle)
    if temoin is not None:
        _tracer_temoin(ax, annees, temoin.mean(axis=0))
    if etiquettes is None:
        ax.annotate(f"{moyenne[-1]:.0f} €", (annees[-1], moyenne[-1]), xytext=(-4, 6),
                    textcoords="offset points", ha="right", fontsize="small", fontweight="bold")
    else:
        _etiqueter_valeurs(ax, annees, moyenne, _annees_a_etiqueter(etiquettes, len(annees)),
                           couleur="#222222")
    if resume_final:
        # Intervalle des résultats à l'horizon : écrit dans un cadre (et non tracé) car
        # le min et le max absolus sont des cas très rares qui écraseraient l'échelle.
        final = valeurs[:, -1]
        pb, ph = np.percentile(final, niveaux)
        lignes = [f"Après {len(annees)} ans ({len(final)} simulations) :",
                  f"  maximum      {final.max():.0f} €",
                  f"  percentile {niveaux[1]}   {ph:.0f} €",
                  f"  moyenne      {final.mean():.0f} €",
                  f"  percentile {niveaux[0]}   {pb:.0f} €",
                  f"  minimum      {final.min():.0f} €"]
        ax.text(0.03, 0.83, "\n".join(lignes), transform=ax.transAxes, va="top", ha="left",
                fontsize="small", family="monospace",
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="#999999", alpha=0.9))
    ax.set_xlabel("Année")
    ax.legend(loc="upper left", fontsize="small")
    ax.grid(alpha=0.3)
    _graduer_annees(ax, len(annees))


def _dessiner_scenarios(ax, portefeuille, cle, placement=None, niveaux=(10, 90),
                        etiquettes=None):
    """
    Un jeu de courbes par scénario (moyenne + bande entre percentiles), pour le
    portefeuille entier ou pour un placement donné.

    etiquettes : dict optionnel {nom du scénario: [années]} pour écrire en plus la
    valeur de la moyenne à ces années (au-dessus de la courbe pour le scénario le plus
    haut, au-dessous pour le plus bas, pour éviter les chevauchements).
    """
    if not portefeuille.resultats_scenarios:
        ax.text(0.5, 0.5, "Aucun scénario calculé\n(portefeuille.projeter_scenarios())",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    n = 0
    noms_scenarios = list(portefeuille.resultats_scenarios)
    temoin = None
    finales = []
    for i, (nom, pf_s) in enumerate(portefeuille.resultats_scenarios.items()):
        if placement is None:
            valeurs = pf_s.resultats_mc[cle]
        else:
            cibles = [p for p in pf_s.placements if p.nom == placement]
            if not cibles:
                raise ValueError(f"Placement {placement!r} introuvable dans le portefeuille.")
            valeurs = cibles[0].resultats_mc[cle]

        annees = np.arange(1, valeurs.shape[1] + 1)
        n = len(annees)
        moyenne = valeurs.mean(axis=0)
        bas, haut = np.percentile(valeurs, niveaux, axis=0)
        couleur = COULEURS_SCENARIOS.get(nom, cycle[i % len(cycle)])
        if temoin is None:
            # le témoin ne dépend pas du scénario de rendement (mêmes versements et
            # même inflation dans tous les scénarios) : on le lit dans le premier
            res = pf_s.resultats_mc if placement is None else cibles[0].resultats_mc
            temoin = _temoin_mc(res, cle)

        finales.append(moyenne[-1])
        ax.plot(annees, moyenne, marker="o", linewidth=2.2, label=nom, color=couleur)
        ax.fill_between(annees, bas, haut, color=couleur, alpha=0.15)
        ax.annotate(f"{moyenne[-1]:.0f} €", (annees[-1], moyenne[-1]),
                    xytext=(5, 0), textcoords="offset points", fontsize="small", color=couleur)
        if etiquettes and nom in etiquettes:
            dessous = nom == noms_scenarios[0] and len(noms_scenarios) > 1
            _etiqueter_valeurs(ax, annees, moyenne, _annees_a_etiqueter(etiquettes[nom], n),
                               couleur=couleur, dessous=dessous, gras_dernier=False)

    if temoin is not None:
        serie_t = temoin.mean(axis=0)
        # texte sous la courbe du témoin s'il finit sous tous les scénarios, au-dessus sinon
        _tracer_temoin(ax, np.arange(1, n + 1), serie_t, legende=False, annoter="droite",
                       sous=serie_t[-1] <= min(finales))
    ax.set_xlabel("Année")
    ax.legend(title=f"Scénario (bande {niveaux[0]}–{niveaux[1]} %)", fontsize="small",
              title_fontsize="small", loc="upper left")
    ax.grid(alpha=0.3)
    _graduer_annees(ax, n)
    ax.margins(x=0.20)


def _dessiner_poches(ax, placement):
    """Aires empilées de la composition d'un placement à poches (capital réel)."""
    if placement.poches is None:
        raise ValueError(f"{placement.nom} n'a pas de poches.")

    if placement.resultats_poches is not None:
        series = {nom: v.mean(axis=0) for nom, v in placement.resultats_poches.items()}
        source = "moyenne Monte-Carlo"
    elif placement.historique:
        series = {p.nom: np.array([h["poches_capital_reel"][p.nom] for h in placement.historique])
                  for p in placement.poches}
        source = "projection déterministe"
    else:
        raise ValueError(f"Aucune projection disponible pour {placement.nom}.")

    n = len(next(iter(series.values())))
    annees = np.arange(1, n + 1)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    couleurs = [p.couleur or cycle[i % len(cycle)] for i, p in enumerate(placement.poches)]
    ax.stackplot(annees, [series[p.nom] for p in placement.poches],
                 labels=[p.nom for p in placement.poches], colors=couleurs, alpha=0.9)
    ax.set_xlabel("Année")
    ax.legend(loc="upper left", fontsize="small")
    ax.grid(alpha=0.3)
    _graduer_annees(ax, n)
    return source


# =======================================================================
# Figures autonomes (une figure = un graphique)
# =======================================================================

def comparer_scenarios(portefeuille, cle="capital_reel", placement=None, niveaux=(10, 90)):
    """
    Compare les scénarios de rendement (Portefeuille.projeter_scenarios()) :
    pour chacun, la moyenne des simulations Monte-Carlo (courbe) et une bande
    entre deux percentiles (par défaut 10 % et 90 % des simulations).

    Lecture : l'écart ENTRE les courbes de scénarios vient de l'incertitude sur
    le rendement moyen µ lui-même ; la largeur de chaque bande vient du hasard
    pour un µ donné. Les deux sont à regarder ensemble. Comme tous les
    scénarios utilisent le même hasard (voir projeter_scenarios), les écarts
    entre courbes ne sont pas du bruit d'échantillonnage.

    Paramètres
    ----------
    portefeuille : Portefeuille
        Doit avoir déjà appelé projeter_scenarios().
    cle : str, optionnel (défaut "capital_reel")
        "capital_reel", "capital_nominal", "gain_reel" ou "gain_nominal".
    placement : str, optionnel
        Nom d'un placement à isoler (ex. "PEA"). Par défaut : le portefeuille
        entier.
    niveaux : (float, float), optionnel
        Percentiles bas et haut de la bande.
    """
    if not portefeuille.resultats_scenarios:
        raise ValueError("Aucun scénario calculé. "
                          "Appeler portefeuille.projeter_scenarios() d'abord.")
    fig, ax = plt.subplots(figsize=(11, 6))
    _dessiner_scenarios(ax, portefeuille, cle, placement, niveaux)
    grandeur = "gain net" if "gain" in cle else "capital"
    ax.set_title(f"Scénarios de rendement — {placement or 'portefeuille'}, {grandeur}")
    ax.set_ylabel(_label_unite(cle))
    plt.tight_layout()
    plt.show()


def repartition_poches(placement, titre=None):
    """
    Aires empilées de la composition d'un placement à poches (ex. assurance
    vie : fonds euros / obligations / actions), en capital réel. Utilise la
    moyenne des simulations Monte-Carlo si elle est disponible, sinon la
    projection déterministe.

    Permet de voir la dérive de la répartition quand on ne rééquilibre pas :
    la poche qui rapporte le plus prend de l'importance.
    """
    fig, ax = plt.subplots(figsize=(11, 6))
    source = _dessiner_poches(ax, placement)
    ax.set_title(titre or f"Composition de {placement.nom} par poche ({source})")
    ax.set_ylabel("€ constants")
    plt.tight_layout()
    plt.show()


# =======================================================================
# PAGES : plusieurs graphiques assemblés en une figure
# =======================================================================
#
# Trois pages :
#   page 1 : le résultat général (distribution du patrimoine final, par placement)
#   page 2 : synthèse du portefeuille, 2 lignes x 3 colonnes
#            lignes   = capital réel / gain en pouvoir d'achat
#            colonnes = déterministe / Monte-Carlo / scénarios de rendement
#   page 3 : annexes (scénarios et composition par poche)
#
# Chaque page a un paramètre `format` ("ecran" ou "a4", voir FORMATS) et
# `afficher` (False pour récupérer la figure sans l'afficher, par exemple
# pour l'exporter en PDF avec rapport_pdf()). Elle retourne la figure.

def _trouver_placement(portefeuille, placement):
    """Accepte un nom, un objet Placement, ou None (-> premier placement à poches)."""
    if placement is None:
        for p in portefeuille.placements:
            if p.poches is not None:
                return p
        return None
    if isinstance(placement, str):
        for p in portefeuille.placements:
            if p.nom == placement:
                return p
        raise ValueError(f"Placement {placement!r} introuvable dans le portefeuille.")
    return placement


def page_repartition(portefeuille, format="ecran", afficher=True):
    """Page 1 : distribution du patrimoine final, découpée par placement (un seul graphique)."""
    fmt = _format(format)
    with plt.rc_context({"font.size": fmt["police"]}):
        fig, ax = plt.subplots(figsize=fmt["page1"], layout="constrained")
        histogramme_patrimoine_final(portefeuille, cle="capital_reel", ax=ax)
        fig.suptitle(f"{portefeuille.nom} — résultat général (avant impôt sur le revenu)", fontweight="bold")
    if afficher:
        plt.show()
    return fig


def page_synthese(portefeuille, format="ecran", afficher=True, bande="percentiles",
                  etiquettes_gains=True,
                  etiquettes_scenarios_gains=None,
                  resume_gains=True,
                  echelle_commune_gains=True):
    """
    Page 2 : synthèse du portefeuille entier, 2 lignes x 3 colonnes.

        colonne 1  déterministe (aires empilées par placement, le haut = total)
        colonne 2  Monte-Carlo (moyenne + bande)
        colonne 3  scénarios de rendement (moyenne + bande par scénario)
        ligne 1 = capital réel, ligne 2 = gain en pouvoir d'achat (net de PS, euros d'aujourd'hui)

    Chaque graphe porte une ligne pointillée grise « Compte à 0 % » : tout l'argent
    programmé (capital initial + versements, avant plafonds) laissé sur un compte
    sans rendement. L'écart avec la courbe des placements est ce qu'ils rapportent ;
    sa valeur en gain est la perte de pouvoir d'achat due à la seule inflation.
    Chaque ligne partage la même échelle verticale, pour comparer directement
    les trois colonnes. `bande` : "percentiles" (10–90 %) ou "ecart_type".

    Étiquettes de valeurs sur la ligne des gains :
      etiquettes_gains = True : la valeur de chaque année sur les colonnes 1 et 2
          (False : seulement la valeur finale) ;
      etiquettes_scenarios_gains : dict {scénario: [années]} pour la colonne 3
          (défaut : pessimiste 2 et 5, optimiste 2, 4 et 6), en plus des valeurs finales ;
      echelle_commune_gains = True : le graphe déterministe des gains partage l'échelle
          verticale avec les deux autres (comparaison directe). False : échelle propre,
          utile quand le déterministe est minuscule devant la dispersion Monte-Carlo ;
      resume_gains = True : cadre « après N ans » sur le graphe Monte-Carlo des gains, avec
          gain maximal, percentiles 90 et 10, moyenne et gain minimal (intervalle des résultats).
    Formats conseillés : "a4" pour un rapport imprimé, "ecran" pour explorer.
    """
    fmt = _format(format)
    n = portefeuille.annees_projection
    if etiquettes_scenarios_gains is None:
        etiquettes_scenarios_gains = {"pessimiste": [2, 5], "optimiste": [2, 4, 6]}
    with plt.rc_context({"font.size": fmt["police"]}):
        fig, axes = plt.subplots(2, 3, figsize=fmt["page2"], layout="constrained")
        # Échelle verticale partagée sur chaque ligne (comparaison directe des 3 colonnes),
        # sauf, si demandé, pour le déterministe de la ligne des gains.
        for ligne in range(2):
            axes[ligne, 2].sharey(axes[ligne, 1])
            axes[ligne, 2].tick_params(labelleft=False)
            if ligne == 0 or echelle_commune_gains:
                axes[ligne, 0].sharey(axes[ligne, 1])
                axes[ligne, 1].tick_params(labelleft=False)

        for ligne, (cle, nom_grandeur) in enumerate([("capital_reel", "Capital réel"),
                                                      ("gain_reel", "Gain en pouvoir d'achat")]):
            etiq = "toutes" if (cle == "gain_reel" and etiquettes_gains) else None
            etiq_sc = etiquettes_scenarios_gains if cle == "gain_reel" else None
            _dessiner_deterministe_total(axes[ligne, 0], portefeuille, cle, etiquettes=etiq)
            axes[ligne, 0].set_title(f"{nom_grandeur} — déterministe")
            axes[ligne, 0].set_ylabel(_label_unite(cle))

            _dessiner_mc_total(axes[ligne, 1], portefeuille, cle, bande=bande, etiquettes=etiq,
                               resume_final=(cle == "gain_reel" and resume_gains))
            axes[ligne, 1].set_title(f"{nom_grandeur} — Monte-Carlo")

            _dessiner_scenarios(axes[ligne, 2], portefeuille, cle, etiquettes=etiq_sc)
            axes[ligne, 2].set_title(f"{nom_grandeur} — scénarios de rendement")

        fig.suptitle(f"{portefeuille.nom} — synthèse sur {n} ans (€ constants, avant impôt sur le revenu)", fontweight="bold")
    if afficher:
        plt.show()
    return fig


def page_annexes(portefeuille, placement_scenarios="PEA", placement_poches=None,
                 format="ecran", afficher=True):
    """
    Page 3 : annexes.
        ligne 1 : capital du placement `placement_scenarios` selon les scénarios
                  | composition par poche du placement `placement_poches`
        ligne 2 : gain net du placement `placement_scenarios` selon les scénarios

    placement_poches : nom ou Placement ; par défaut, le premier placement qui a
    des poches (si aucun, le cadre reste vide).
    """
    fmt = _format(format)
    poches = _trouver_placement(portefeuille, placement_poches)
    with plt.rc_context({"font.size": fmt["police"]}):
        fig, axes = plt.subplots(2, 2, figsize=fmt["page3"], layout="constrained")

        _dessiner_scenarios(axes[0, 0], portefeuille, "capital_reel", placement_scenarios)
        axes[0, 0].set_title(f"Capital réel — scénarios, {placement_scenarios}")
        axes[0, 0].set_ylabel("€ constants")

        if poches is not None:
            source = _dessiner_poches(axes[0, 1], poches)
            axes[0, 1].set_title(f"Composition de {poches.nom} par poche ({source})")
            axes[0, 1].set_ylabel("€ constants")
        else:
            axes[0, 1].set_axis_off()

        _dessiner_scenarios(axes[1, 0], portefeuille, "gain_reel", placement_scenarios)
        axes[1, 0].set_title(f"Gain en pouvoir d'achat — scénarios, {placement_scenarios}")
        axes[1, 0].set_ylabel("€ constants")

        axes[1, 1].set_axis_off()    # case volontairement vide : le graphique de gain est une annexe seule
        fig.suptitle("Annexes (avant impôt sur le revenu)", fontweight="bold")
    if afficher:
        plt.show()
    return fig


def rapport_pdf(portefeuille, chemin="rapport_patrimoine.pdf", placement_scenarios="PEA",
                placement_poches=None):
    """
    Exporte les trois pages dans un PDF multipage au format paysage A4
    (une page par figure), sans rien afficher à l'écran.
    """
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(chemin) as pdf:
        for fig in (page_repartition(portefeuille, format="a4", afficher=False),
                    page_synthese(portefeuille, format="a4", afficher=False),
                    page_annexes(portefeuille, placement_scenarios, placement_poches,
                                 format="a4", afficher=False)):
            pdf.savefig(fig)
            plt.close(fig)
    return chemin
