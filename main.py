# -*- coding: utf-8 -*-
"""
main.py
=======

Script d'exécution principal : définit le portefeuille (snapshot des
placements réels), lance les projections déterministe et Monte-Carlo,
affiche les résultats (tableaux texte) et les graphiques.

C'est le seul fichier à modifier pour changer les hypothèses d'une
simulation (placements, horizon, nombre de scénarios, seuils de risque...).
"""

import numpy as np

from placement import Placement
from portefeuille import Portefeuille
import graphiques


# ===========================================================================
# PARAMÈTRES GLOBAUX
# ===========================================================================

ANNEES = 8                    # horizon de projection, en années
N_SIMULATIONS = 32000            # nombre de scénarios Monte-Carlo

INFLATION_MOYENNE = 0.02        # inflation annuelle moyenne
INFLATION_VOLATILITE = 0.01     # écart-type annuel de l'inflation (Monte-Carlo)

PS_GLOBAL = 0.172               # taux de prélèvements sociaux

# Seuils de risque choisis par l'utilisateur (jusqu'à 5), en euros constants
SEUILS_CAPITAL = [50_000, 75_000, 100_000, 125_000, 150_000]
SEUILS_GAIN = [10_000, 20_000, 30_000, 40_000, 50_000]

# Générateur aléatoire à seed fixe : résultats Monte-Carlo reproductibles
# d'une exécution à l'autre. Retirer le seed (ou en changer) pour obtenir
# des tirages différents à chaque exécution.
GENERATEUR_ALEATOIRE = np.random.default_rng(seed=40)


# ===========================================================================
# SNAPSHOT DES PLACEMENTS (valeurs d'entrée réelles)
# ===========================================================================

pea = Placement(
    nom="PEA",
    capital_initial=9437.07,
    versement_mensuel=856.74,
    versement_incertitude=250,       # ± 150 €/mois d'incertitude sur le versement
    taux_moyen=0.03,
    volatilite=0.15,                # support actions -> volatilité annuelle élevée
    loi_rendement="student",        # queues épaisses, plus réaliste pour des actions
    parametres_loi={"degres_liberte": 5},
    frais=0.006,
    ps=True,
    couleur="#2ca02c",
)

pel = Placement(
    nom="PEL",
    capital_initial=20660.18,
    versement_mensuel=289.58,
    versement_incertitude=300,
    taux_moyen=0.02,
    volatilite=0.0,                 # taux réglementé -> pas de volatilité de rendement
    frais=0.0,
    ps=True,
    duree_blocage=4,                # rappel : PEL bloqué en pratique (non exploité pour l'instant)
    couleur="#ff7f0e",
)

assurance_vie = Placement(
    nom="Assurance Vie",
    capital_initial=7999.98,
    versement_mensuel=194.24,
    versement_incertitude=50,
    taux_moyen=0.025,
    volatilite=0.03,
    loi_rendement="normale",
    frais=0.006,
    ps=True,
    couleur="#9467bd",
)

lep = Placement(
    nom="LEP",
    capital_initial=10000,
    versement_mensuel=0,
    versement_incertitude=0,
    taux_moyen=0.025,
    volatilite=0.0,                 # taux réglementé -> pas de volatilité de rendement
    frais=0.0,
    ps=False,
    duree_blocage=0,                
    couleur="#0effcf",
)

ldds = Placement(
    nom="LDDS",
    capital_initial=10,
    versement_mensuel=0,
    versement_incertitude=0,
    taux_moyen=0.015,
    volatilite=0.0,                 # taux réglementé -> pas de volatilité de rendement
    frais=0.0,
    ps=False,
    duree_blocage=0,                
    couleur="#2F2876",
)

la = Placement(
    nom="Livret A",
    capital_initial=6461.93,
    versement_mensuel=137.68,
    versement_incertitude=50,
    taux_moyen=0.015,
    volatilite=0.0,                 # taux réglementé -> pas de volatilité de rendement
    frais=0.0,
    ps=False,
    duree_blocage=0,                
    couleur="#9894C5",
)


# Exemples d'extension pour d'autres supports mentionnés dans les objectifs
# (non activés ici faute de valeurs d'entrée réelles - à compléter et
# décommenter si besoin) :
#
# livret_a = Placement(nom="Livret A", capital_initial=..., versement_mensuel=...,
#                       taux_moyen=0.03, volatilite=0.0, frais=0.0, ps=False,
#                       couleur="#1f77b4")
# ldds = Placement(nom="LDDS", capital_initial=..., versement_mensuel=..., ...)
# cel = Placement(nom="CEL", capital_initial=..., versement_mensuel=..., ...)


# ===========================================================================
# PORTEFEUILLE
# ===========================================================================

pf = Portefeuille(
    nom="Portefeuille principal",
    inflation_moyenne=INFLATION_MOYENNE,
    inflation_volatilite=INFLATION_VOLATILITE,
    ps_global=PS_GLOBAL,
)

pf.ajouter_placement(pea)
pf.ajouter_placement(pel)
pf.ajouter_placement(assurance_vie)
pf.ajouter_placement(lep)
pf.ajouter_placement(ldds)
pf.ajouter_placement(la)


# ===========================================================================
# PROJECTION DÉTERMINISTE
# ===========================================================================

pf.projeter_deterministe(ANNEES)

print("=" * 80)
print("PROJECTION DÉTERMINISTE")
print("=" * 80)
print(f"{'Placement':18}{'Capital réel':>18}{'Gain réel':>18}")
for p in pf.placements:
    print(f"{p.nom:18}{p.capital_final():18.0f}{p.gain_final():18.0f}")
print(f"{'TOTAL':18}{pf.capital_total():18.0f}{pf.gain_total():18.0f}")


# ===========================================================================
# PROJECTION MONTE-CARLO + STATISTIQUES DE RISQUE
# ===========================================================================

pf.projeter_monte_carlo(ANNEES, N_SIMULATIONS, rng=GENERATEUR_ALEATOIRE)

stats = pf.statistiques_risque(seuils_capital=SEUILS_CAPITAL, seuils_gain=SEUILS_GAIN)

print()
print("=" * 80)
print(f"STATISTIQUES DE RISQUE (Monte-Carlo, {N_SIMULATIONS} scénarios, année {ANNEES})")
print("=" * 80)
print(f"Capital réel moyen : {stats['capital_moyen']:.0f} € "
      f"(écart-type {stats['capital_ecart_type']:.0f} €, "
      f"minimum observé {stats['capital_minimum']:.0f} €)")
print(f"Gain réel moyen    : {stats['gain_moyen']:.0f} € "
      f"(écart-type {stats['gain_ecart_type']:.0f} €, "
      f"minimum observé {stats['gain_minimum']:.0f} €)")
print()
print("Probabilité que le capital réel final soit sous le seuil :")
for seuil, proba in stats["proba_capital_sous_seuil"].items():
    print(f"  < {seuil:>10.0f} € : {proba * 100:5.1f} %")
print()
print("Probabilité que le gain réel final soit sous le seuil :")
for seuil, proba in stats["proba_gain_sous_seuil"].items():
    print(f"  < {seuil:>10.0f} € : {proba * 100:5.1f} %")


# ===========================================================================
# GRAPHIQUES
# ===========================================================================

graphiques.tracer_deterministe(pf, "capital_reel", "Capital réel (déterministe)", "€ constants")
graphiques.tracer_deterministe(pf, "gain_reel", "Gain réel (déterministe)", "€ constants")

graphiques.comparer_capitaux(pf)
graphiques.comparer_gains(pf)

graphiques.histogramme_patrimoine_final(pf, cle="capital_reel")
