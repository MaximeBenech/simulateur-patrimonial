# -*- coding: utf-8 -*-
"""
simulation.py
=============

Moteur de simulation : fonctions "pures" qui calculent l'évolution d'un
placement (capital, gains) dans le temps. Résolution de calcul mensuelle en
interne (pour bien traiter les versements réguliers), résultats restitués
par année (résolution minimale demandée : annuelle).

Deux familles de projection :
    - projeter_deterministe : une seule trajectoire, hypothèses moyennes,
      aucun aléa.
    - projeter_monte_carlo  : N trajectoires aléatoires (vectorisées avec
      numpy), pour estimer une distribution de résultats possibles.

Remarque de conception importante (inflation)
----------------------------------------------
Le cahier des charges initial suggérait un paramètre d'inflation "par
placement, avec incertitude propre". Ce choix n'est pas cohérent
économiquement : l'inflation est un phénomène macroéconomique qui touche
l'ensemble du patrimoine de la même façon, à un instant donné, quel que
soit le placement considéré. Elle est donc traitée ici comme un paramètre
PARTAGÉ à l'échelle du portefeuille : une seule trajectoire d'inflation est
tirée par scénario Monte-Carlo (dans portefeuille.py), puis appliquée à
tous les placements de ce scénario. Les prélèvements sociaux et les frais,
eux, restent bien spécifiques à chaque placement (via placement.ps et
placement.frais), car chaque support a sa propre fiscalité et sa propre
grille tarifaire.

Remarque de conception (prélèvements sociaux)
----------------------------------------------
Comme dans le script de base fourni, les prélèvements sociaux sont ici
appliqués de façon simplifiée comme une ponction sur le GAIN cumulé chaque
année (et non uniquement au moment d'un retrait réel, ce qui serait plus
exact fiscalement mais demanderait de modéliser des événements de retrait).
C'est une approximation prudente (légèrement pessimiste) qui donne un ordre
de grandeur correct pour comparer des placements entre eux.
"""

import numpy as np


# =======================================================================
# TIRAGE DE VALEURS ALÉATOIRES (rendement, inflation, versement...)
# =======================================================================

def tirer_valeurs(loi, moyenne, ecart_type, taille, parametres=None, rng=None):
    """
    Tire des valeurs aléatoires suivant une loi de probabilité donnée,
    utilisée pour le rendement, l'inflation ou le versement mensuel en
    projection Monte-Carlo.

    Paramètres
    ----------
    loi : str
        "normale"    -> loi Normale(moyenne, ecart_type).
        "student"    -> loi de Student, mise à l'échelle pour avoir la
                        moyenne et l'écart-type demandés. Paramètre
                        additionnel optionnel : parametres["degres_liberte"]
                        (défaut 5). Plus ce nombre est petit, plus les
                        queues de distribution sont épaisses, c'est-à-dire
                        plus les scénarios extrêmes (krachs, envolées) sont
                        fréquents que dans une loi Normale — plus réaliste
                        pour des rendements de marchés actions.
        "lognormale" -> loi Log-normale (moment matching pour retrouver la
                        moyenne/écart-type arithmétiques demandés). Utile
                        pour des rendements qui ne doivent jamais descendre
                        en dessous de -100 %.
    moyenne : float
        Moyenne visée de la distribution.
    ecart_type : float
        Écart-type visé (volatilité). Si 0, retourne un tableau constant
        égal à `moyenne` (aucun aléa, quelle que soit la loi demandée).
    taille : tuple[int, ...]
        Forme du tableau à générer, typiquement (n_simulations, n_annees).
    parametres : dict, optionnel
        Paramètres additionnels spécifiques à la loi choisie.
    rng : numpy.random.Generator, optionnel
        Générateur aléatoire. Si None, un générateur par défaut est créé
        (résultats alors non reproductibles d'un appel à l'autre).

    Retour
    ------
    numpy.ndarray de forme `taille`.
    """
    parametres = parametres or {}
    rng = rng if rng is not None else np.random.default_rng()

    if ecart_type == 0:
        return np.full(taille, moyenne, dtype=float)

    if loi == "normale":
        return rng.normal(loc=moyenne, scale=ecart_type, size=taille)

    elif loi == "student":
        degres_liberte = parametres.get("degres_liberte", 5)
        bruit = rng.standard_t(df=degres_liberte, size=taille)
        # rng.standard_t a une variance théorique de ddl/(ddl-2) (ddl > 2) :
        # on remet à l'échelle pour obtenir exactement l'écart-type demandé.
        variance_theorique = degres_liberte / (degres_liberte - 2) if degres_liberte > 2 else 1.0
        bruit = bruit / np.sqrt(variance_theorique)
        return moyenne + ecart_type * bruit

    elif loi == "lognormale":
        variance = ecart_type ** 2
        mu = np.log(moyenne ** 2 / np.sqrt(variance + moyenne ** 2))
        sigma = np.sqrt(np.log(1 + variance / moyenne ** 2))
        return rng.lognormal(mean=mu, sigma=sigma, size=taille)

    else:
        raise ValueError(
            f"Loi de probabilité inconnue : {loi!r} "
            f"(attendu : 'normale', 'student' ou 'lognormale')"
        )


# =======================================================================
# PROJECTION DÉTERMINISTE
# =======================================================================

def projeter_deterministe(placement, annees, inflation, ps_global):
    """
    Projette un placement sur `annees` années avec des hypothèses
    constantes (aucun aléa) : rendement = placement.taux_moyen, versement
    = placement.versement_mensuel, inflation constante = `inflation`.

    Reprend la logique du script de base fourni (compounding mensuel,
    ponction des prélèvements sociaux sur le gain, actualisation par
    l'inflation), généralisée pour être appelable sur n'importe quel
    Placement.

    Paramètres
    ----------
    placement : Placement
        Placement à projeter (lecture de capital_initial, versement_mensuel,
        taux_moyen, frais, ps).
    annees : int
        Horizon de projection, en années.
    inflation : float
        Taux d'inflation annuel constant (ex: 0.02).
    ps_global : float
        Taux de prélèvements sociaux (ex: 0.172).

    Retour
    ------
    list[dict] : une entrée par année, avec les clés "annee",
    "capital_nominal", "capital_reel", "gain_nominal", "gain_reel".
    """
    facteur_annuel = (1 + placement.taux_moyen) * (1 - placement.frais)
    rendement_mensuel = facteur_annuel ** (1 / 12) - 1

    capital = placement.capital_initial
    total_verse = placement.capital_initial
    historique = []

    for annee in range(1, annees + 1):

        for _ in range(12):
            capital *= (1 + rendement_mensuel)
            capital += placement.versement_mensuel
            total_verse += placement.versement_mensuel

        gain = capital - total_verse
        if placement.ps:
            gain *= (1 - ps_global)

        facteur_inflation = (1 + inflation) ** annee

        historique.append({
            "annee": annee,
            "capital_nominal": capital,
            "capital_reel": capital / facteur_inflation,
            "gain_nominal": gain,
            "gain_reel": gain / facteur_inflation,
        })

    return historique


# =======================================================================
# PROJECTION MONTE-CARLO
# =======================================================================

def projeter_monte_carlo(placement, annees, inflations_annuelles, ps_global,
                          n_simulations, rng=None):
    """
    Projette un placement sur `annees` années via `n_simulations` scénarios
    aléatoires (vectorisé avec numpy : toutes les simulations sont
    calculées en parallèle, une année à la fois).

    Pour chaque année de chaque scénario :
        - un rendement annuel est tiré selon placement.loi_rendement,
          placement.taux_moyen, placement.volatilite ;
        - un versement mensuel est tiré selon une loi Normale de moyenne
          placement.versement_mensuel et d'écart-type
          placement.versement_incertitude (identique sur les 12 mois de
          l'année, ce qui est cohérent avec la résolution annuelle minimale
          demandée et limite le nombre de tirages aléatoires) ;
        - le capital est composé mensuellement comme dans la version
          déterministe.

    Paramètres
    ----------
    placement : Placement
        Placement à projeter.
    annees : int
        Horizon de projection, en années.
    inflations_annuelles : numpy.ndarray, forme (n_simulations, annees)
        Taux d'inflation ANNUELLE (non cumulés) pour chaque année de chaque
        scénario. Tirés au niveau du portefeuille et partagés entre tous
        les placements d'un même scénario (voir remarque en tête de
        fichier).
    ps_global : float
        Taux de prélèvements sociaux.
    n_simulations : int
        Nombre de scénarios simulés.
    rng : numpy.random.Generator, optionnel

    Retour
    ------
    dict[str, numpy.ndarray] avec les clés "capital_nominal",
    "capital_reel", "gain_nominal", "gain_reel", chacune un tableau de
    forme (n_simulations, annees).
    """
    rng = rng if rng is not None else np.random.default_rng()

    # Rendements annuels bruts (avant frais), un par simulation et par année
    rendements = tirer_valeurs(
        placement.loi_rendement,
        placement.taux_moyen,
        placement.volatilite,
        (n_simulations, annees),
        parametres=placement.parametres_loi,
        rng=rng,
    )

    # Versements mensuels (supposés constants sur les 12 mois d'une même
    # année, mais variables d'une année/simulation à l'autre)
    versements = tirer_valeurs(
        "normale",
        placement.versement_mensuel,
        placement.versement_incertitude,
        (n_simulations, annees),
        rng=rng,
    )
    versements = np.maximum(versements, 0.0)  # un versement ne peut pas être négatif

    # Facteur d'inflation cumulé, année par année, pour chaque simulation
    facteurs_inflation_cumules = np.cumprod(1 + inflations_annuelles, axis=1)

    capital = np.full(n_simulations, float(placement.capital_initial))
    total_verse = np.full(n_simulations, float(placement.capital_initial))

    capital_nominal_hist = np.zeros((n_simulations, annees))
    capital_reel_hist = np.zeros((n_simulations, annees))
    gain_nominal_hist = np.zeros((n_simulations, annees))
    gain_reel_hist = np.zeros((n_simulations, annees))

    for i in range(annees):
        facteur_annuel = (1 + rendements[:, i]) * (1 - placement.frais)
        # borne basse pour éviter un facteur négatif/nul (racine 1/12 non définie)
        facteur_annuel = np.clip(facteur_annuel, 1e-6, None)
        rendement_mensuel = facteur_annuel ** (1 / 12) - 1

        v = versements[:, i]

        for _ in range(12):
            capital = capital * (1 + rendement_mensuel) + v
            total_verse = total_verse + v

        gain = capital - total_verse
        if placement.ps:
            gain = gain * (1 - ps_global)

        f_inflation = facteurs_inflation_cumules[:, i]

        capital_nominal_hist[:, i] = capital
        capital_reel_hist[:, i] = capital / f_inflation
        gain_nominal_hist[:, i] = gain
        gain_reel_hist[:, i] = gain / f_inflation

    return {
        "capital_nominal": capital_nominal_hist,
        "capital_reel": capital_reel_hist,
        "gain_nominal": gain_nominal_hist,
        "gain_reel": gain_reel_hist,
    }


# =======================================================================
# Points d'extension future : autres types de projection
# =======================================================================
#
# D'autres approches de projection pourraient être ajoutées ici sans
# modifier Placement ni Portefeuille, par exemple :
#   - projeter_bootstrap_historique(placement, sequences_historiques, ...) :
#     tirer, pour chaque simulation, une séquence contiguë de rendements
#     (et éventuellement d'inflation) réellement observés dans le passé,
#     plutôt que des tirages indépendants issus d'une loi paramétrique.
#     Cela capture la corrélation temporelle (années de crise consécutives,
#     retour à la moyenne...) qu'une loi Normale/Student indépendante d'une
#     année sur l'autre ne peut pas représenter.
#   - projeter_scenarios_correles(placements, matrice_correlation, ...) :
#     tirer des rendements corrélés entre placements (ex: PEA et Assurance
#     Vie en unités de compte qui montent/baissent souvent ensemble),
#     plutôt que de simuler chaque placement indépendamment.
