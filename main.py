# -*- coding: utf-8 -*-
"""
main.py
=======

Script d'exécution principal : définit le portefeuille (snapshot des
placements réels), lance les projections déterministe et Monte-Carlo,
affiche les résultats (tableaux texte) et les graphiques.

C'est le seul fichier à modifier pour changer les hypothèses d'une
simulation (placements, horizon, nombre de scénarios, seuils de risque...).

Fonctionnalités optionnelles utilisées ci-dessous (chacune se désactive en
supprimant simplement le paramètre correspondant du Placement) :
    taux_ps      prélèvements sociaux propres à chaque placement
    scenarios    trois hypothèses de rendement pour le PEA
    poches       assurance vie découpée en fonds euros / obligations / actions
    plafond      plafonds légaux de versement (livrets, PEL, PEA)
"""

import numpy as np

from placement import Placement, Poche
from portefeuille import Portefeuille
import graphiques


# ===========================================================================
# PARAMÈTRES GLOBAUX
# ===========================================================================

ANNEES = 8                    # horizon de projection, en années
N_SIMULATIONS = 32000         # nombre de scénarios Monte-Carlo

INFLATION_MOYENNE = 0.02        # inflation annuelle moyenne
INFLATION_VOLATILITE = 0.01     # écart-type annuel de l'inflation (Monte-Carlo)

# --- Prélèvements sociaux (France, depuis le 1er janvier 2026) -------------
# Le taux n'est plus unique : la CSG a été relevée de 9,2 % à 10,6 % sur le
# PEA et les revenus mobiliers (-> 18,6 %), mais pas sur l'assurance vie ni le
# PEL (17,2 %). Les livrets réglementés restent exonérés.
PS_DEFAUT = 0.186               # taux utilisé pour un placement sans taux_ps propre
PS_PEA = 0.186
PS_ASSURANCE_VIE = 0.172
PS_PEL = 0.172
PS_LIVRETS = 0.0                # Livret A, LDDS, LEP

# --- Plafonds de versements cumulés (hors intérêts), en € ------------------
PLAFOND_LIVRET_A = 22_950
PLAFOND_LDDS = 12_000
PLAFOND_LEP = 10_000
PLAFOND_PEL = 61_200
PLAFOND_PEA = 150_000

# --- Hypothèse de rendement sur les actions --------------------------------
# Une seule "croyance" pour toutes les actions : elle sert au PEA (scénario
# central) ET à la poche actions de l'assurance vie.
TAUX_ACTIONS_PESSIMISTE = 0.015
TAUX_ACTIONS_CENTRAL = 0.035
TAUX_ACTIONS_OPTIMISTE = 0.055
VOLATILITE_ACTIONS = 0.15

# Seuils de risque choisis par l'utilisateur (liste libre), en euros constants
SEUILS_CAPITAL = [50_000, 75_000, 100_000, 125_000, 150_000]
# Gains en pouvoir d'achat : négatifs possibles (rendement < inflation, ou pertes de marché)
SEUILS_GAIN = [-20_000, -10_000, 0, 5_000, 10_000, 20_000, 30_000]

# Générateur aléatoire à seed fixe : résultats Monte-Carlo reproductibles
# d'une exécution à l'autre. Retirer le seed (ou en changer) pour obtenir
# des tirages différents à chaque exécution.
GENERATEUR_ALEATOIRE = np.random.default_rng(seed=40)


# ===========================================================================
# SNAPSHOT DES PLACEMENTS (valeurs d'entrée réelles)
# ===========================================================================

pea = Placement(
    nom="PEA",
    capital_initial=9994.08,
    versement_mensuel=500,
    versement_incertitude=100,       # ± 200 €/mois d'incertitude sur le versement
    taux_moyen=TAUX_ACTIONS_CENTRAL,
    # Trois hypothèses sur le rendement moyen (voir Portefeuille.projeter_scenarios).
    # Le "central" doit rester égal à taux_moyen ci-dessus.
    scenarios={
        "pessimiste": TAUX_ACTIONS_PESSIMISTE,
        "central": TAUX_ACTIONS_CENTRAL,
        "optimiste": TAUX_ACTIONS_OPTIMISTE,
    },
    volatilite=VOLATILITE_ACTIONS,   # support actions -> volatilité annuelle élevée
    # (valeur initiale 0.015 dans l'ancienne version : coquille probable pour 0.15,
    #  remettre 0.015 si c'était voulu)
    loi_rendement="student",         # queues épaisses, plus réaliste pour des actions
    parametres_loi={"degres_liberte": 5},
    frais=0.006,                     # à vérifier : frais du mandat + frais des fonds
    taux_ps=PS_PEA,
    plafond=PLAFOND_PEA,
    couleur="#2ca02c",
)

pel = Placement(
    nom="PEL",
    capital_initial=20660.18,
    versement_mensuel=200,
    versement_incertitude=50,
    taux_moyen=0.02,
    volatilite=0.0,                 # taux réglementé -> pas de volatilité de rendement
    frais=0.0,
    taux_ps=PS_PEL,
    plafond=PLAFOND_PEL,
    duree_blocage=4,                # rappel : PEL bloqué en pratique (non exploité pour l'instant)
    couleur="#ff7f0e",
)

# Assurance vie découpée en 3 poches. Répartition réelle (relevé) :
#   66,34 %  ACTIF EURO                          -> poche "Fonds euros"
#   14,54 %  AM OBLIG EURO REVENU-ANNUELS   \
#    7,89 %  AF-GLOBAL AGGREGATE BOND-A HGD  /    -> poche "Obligations" (22,43 %)
#    4,17 %  AF-EUROLAND EQUITY-A            \
#    4,17 %  AF-GLOBAL EQUITY-A              |    -> poche "Actions" (11,23 %)
#    2,89 %  AF-EUROPE EQUITY INCOME SELECT-A2 /
# Les poids sont relatifs (normalisés à 1) : on peut les saisir en %.
# Le capital initial et chaque versement mensuel sont répartis selon ces poids.
# Toutes les valeurs de rendement / volatilité / frais sont des HYPOTHÈSES DE
# DÉPART à remplacer par celles de ton contrat (relevé annuel, DIC des fonds).
poches_assurance_vie = [
    Poche(
        nom="Fonds euros",
        poids=66.34,
        taux_moyen=0.014,            # 1,40 % : taux 2025 relevé pour "Actif Euro FG 0.60"
        volatilite=0.002,            # taux servi lissé par l'assureur -> quasi certain
        loi_rendement="normale",
        frais=0.0,                   # le taux servi est DÉJÀ net des frais de gestion
        plancher=0.0,                # capital garanti : rendement jamais négatif
        couleur="#8c7ab8",
        description="Capital garanti, taux servi par l'assureur (déjà net de frais, "
                    "brut de PS). Quasi sans risque : volatilité très faible, plancher à 0 %.",
    ),
    Poche(
        nom="Obligations",
        poids=14.54 + 7.89,
        taux_moyen=0.030,            # hypothèse : ordre de grandeur du rendement des fonds obligataires
        volatilite=0.05,             # durée ~5-6 ans : une variation de taux de 1 pt ≈ -5 % de prix
        loi_rendement="student",
        parametres_loi={"degres_liberte": 5},
        frais=0.012,                 # hypothèse : frais UC du contrat + frais courants du fonds
        couleur="#f0a202",
        description="Fonds obligataires (zone euro + monde couvert en change). Rendement "
                    "supérieur au fonds euros mais valeur qui fluctue avec les taux ; "
                    "frais d'unité de compte.",
    ),
    Poche(
        nom="Actions",
        poids=4.17 + 4.17 + 2.89,
        taux_moyen=TAUX_ACTIONS_CENTRAL,   # même hypothèse que le PEA
        volatilite=VOLATILITE_ACTIONS,     # même hypothèse que le PEA
        loi_rendement="student",
        parametres_loi={"degres_liberte": 5},
        frais=0.019,                 # hypothèse : frais UC + frais courants d'un fonds actions part "A"
        couleur="#d1495b",
        description="Fonds actions (zone euro, monde, Europe dividendes). Mêmes hypothèses de "
                    "rendement et de risque que le PEA, mais frais plus élevés.",
    ),
]

assurance_vie = Placement(
    nom="Assurance Vie",
    capital_initial=7999.98,
    versement_mensuel=100,
    versement_incertitude=50,
    poches=poches_assurance_vie,
    # Corrélations entre poches (ordre : Fonds euros, Obligations, Actions).
    # Fonds euros ~ indépendant des marchés ; obligations/actions : hypothèse
    # de corrélation modérée (0.3). Mettre None = poches indépendantes (sous-estime le risque).
    correlation_poches=[[1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.3],
                        [0.0, 0.3, 1.0]],
    rebalancement="aucun",          # pas d'arbitrage : seuls les versements suivent la répartition cible
    frais=0.0,                      # frais de contrat : ici portés par chaque poche
    taux_ps=PS_ASSURANCE_VIE,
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
    taux_ps=PS_LIVRETS,
    plafond=PLAFOND_LEP,
    duree_blocage=0,
    couleur="#0effcf",
)

ldds = Placement(
    nom="LDDS",
    capital_initial=10,
    versement_mensuel=0,
    versement_incertitude=0,
    taux_moyen=0.017,
    volatilite=0.0,                 # taux réglementé -> pas de volatilité de rendement
    frais=0.0,
    taux_ps=PS_LIVRETS,
    plafond=PLAFOND_LDDS,
    duree_blocage=0,
    couleur="#2F2876",
)

la = Placement(
    nom="Livret A",
    capital_initial=6461.93,
    versement_mensuel=70,
    versement_incertitude=20,
    taux_moyen=0.017,
    volatilite=0.0,                 # taux réglementé -> pas de volatilité de rendement
    frais=0.0,
    taux_ps=PS_LIVRETS,
    plafond=PLAFOND_LIVRET_A,
    # debordement="LDDS",           # décommenter : quand le Livret A est plein, les versements
    #                               # suivants vont sur le LDDS (sinon : non investis, signalé plus bas)
    duree_blocage=0,
    couleur="#9894C5",
)


# ===========================================================================
# PORTEFEUILLE
# ===========================================================================

pf = Portefeuille(
    nom="Portefeuille principal",
    inflation_moyenne=INFLATION_MOYENNE,
    inflation_volatilite=INFLATION_VOLATILITE,
    ps_global=PS_DEFAUT,
)

pf.ajouter_placement(pea)
pf.ajouter_placement(pel)
pf.ajouter_placement(assurance_vie)
pf.ajouter_placement(lep)
pf.ajouter_placement(ldds)
pf.ajouter_placement(la)


# ===========================================================================
# HYPOTHÈSES (rappel lisible de ce qui est simulé)
# ===========================================================================

print("Résultats après prélèvements sociaux, AVANT impôt sur le revenu (non modélisé :\n"
      "il dépend du foyer, de l'année, de la législation et des options choisies, ex. case 2OP).")
print()
print("=" * 80)
print("HYPOTHÈSES PAR PLACEMENT")
print("=" * 80)
for p in pf.placements:
    print(p.decrire(pf.ps_global))
    print()


# ===========================================================================
# PROJECTION DÉTERMINISTE
# ===========================================================================

pf.projeter_deterministe(ANNEES)

print("=" * 80)
print("PROJECTION DÉTERMINISTE")
print("=" * 80)
print(f"{'Placement':18}{'PS':>8}{'Capital réel':>18}{'Gain pouv. achat':>18}")
for p in pf.placements:
    taux = 100 * p.taux_ps_effectif(pf.ps_global)
    print(f"{p.nom:18}{taux:7.1f}%{p.capital_final():18.0f}{round(p.gain_final()):18.0f}")
print(f"{'TOTAL':18}{'':8}{pf.capital_total():18.0f}{pf.gain_total():18.0f}")
print(f"{'Compte à 0 %':18}{'':8}{pf.temoin_capital_total():18.0f}{pf.temoin_gain_total():18.0f}"
      "   <- tout l'argent programmé laissé sans rendement")

print()
print("Assurance vie, capital réel final par poche (déterministe) :")
for nom_poche, valeur in assurance_vie.historique[-1]["poches_capital_reel"].items():
    print(f"  {nom_poche:14}{valeur:10.0f} €")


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
print(f"Gain (pouvoir d'achat) moyen : {stats['gain_moyen']:.0f} € "
      f"(écart-type {stats['gain_ecart_type']:.0f} €, "
      f"minimum observé {stats['gain_minimum']:.0f} €)")
print(f"Compte à 0 % (tous les versements programmés, sans rendement) : capital réel "
      f"{stats['temoin_capital_moyen']:.0f} €, gain en pouvoir d'achat {stats['temoin_gain_moyen']:.0f} €")
print(f"Le portefeuille finit sous le compte à 0 % dans {100 * stats['proba_sous_temoin']:.1f} % des scénarios")
print()
print("Probabilité que le capital réel final soit sous le seuil :")
for seuil, proba in stats["proba_capital_sous_seuil"].items():
    print(f"  < {seuil:>10.0f} € : {proba * 100:5.1f} %")
print()
print("Probabilité que le gain en pouvoir d'achat final soit sous le seuil :")
for seuil, proba in stats["proba_gain_sous_seuil"].items():
    print(f"  < {seuil:>10.0f} € : {proba * 100:5.1f} %")


# ===========================================================================
# PLAFONDS DE VERSEMENT : sont-ils atteints sur cet horizon ?
# ===========================================================================

print()
print("=" * 80)
print("PLAFONDS DE VERSEMENT")
print("=" * 80)
for r in pf.rapport_plafonds():
    sortie = f"vers {r['debordement']}" if r["debordement"] else "NON INVESTI"
    print(f"{r['nom']:14} plafond {r['plafond']:>9.0f} € | atteint dans "
          f"{100 * r['proba_plafond_atteint']:5.1f} % des scénarios | "
          f"excédent moyen {r['excedent_mc_moyen']:8.0f} € ({sortie})")


# ===========================================================================
# SCÉNARIOS DE RENDEMENT (pessimiste / central / optimiste)
# ===========================================================================
# Même hasard dans les trois scénarios : seul le rendement moyen du PEA change.

pf.projeter_scenarios(ANNEES, N_SIMULATIONS, rng=GENERATEUR_ALEATOIRE)

print()
print("=" * 80)
print(f"SCÉNARIOS DE RENDEMENT DU PEA (année {ANNEES}, € constants, portefeuille entier)")
print("=" * 80)
print(f"{'Scénario':14}{'PEA µ brut':>12}{'Capital moyen':>16}{'p10':>10}{'p50':>10}{'p90':>10}{'Gain moyen':>13}")
for nom, pf_s in pf.resultats_scenarios.items():
    capitaux = pf_s.resultats_mc["capital_reel"][:, -1]
    gains = pf_s.resultats_mc["gain_reel"][:, -1]
    p10, p50, p90 = np.percentile(capitaux, [10, 50, 90])
    taux_pea = pea.scenarios.get(nom, pea.taux_moyen)
    print(f"{nom:14}{100 * taux_pea:11.1f}%{capitaux.mean():16.0f}{p10:10.0f}"
          f"{p50:10.0f}{p90:10.0f}{gains.mean():13.0f}")

print()
print(f"{'Scénario':14}{'Gain moyen':>13}{'p10':>10}{'p50':>10}{'p90':>10}   (gain en pouvoir d'achat, net de PS)")
for nom, pf_s in pf.resultats_scenarios.items():
    gains = pf_s.resultats_mc["gain_reel"][:, -1]
    p10, p50, p90 = np.percentile(gains, [10, 50, 90])
    print(f"{nom:14}{gains.mean():13.0f}{p10:10.0f}{p50:10.0f}{p90:10.0f}")

noms_scen = list(pf.resultats_scenarios)
stats_scen = {n: s.statistiques_risque(seuils_capital=SEUILS_CAPITAL, seuils_gain=SEUILS_GAIN)
              for n, s in pf.resultats_scenarios.items()}

print()
print("Probabilité que le capital réel final soit sous le seuil, par scénario :")
print(f"{'seuil':>12}" + "".join(f"{n:>14}" for n in noms_scen))
for seuil in SEUILS_CAPITAL:
    ligne = "".join(f"{100 * stats_scen[n]['proba_capital_sous_seuil'][seuil]:13.1f}%" for n in noms_scen)
    print(f"{seuil:>10.0f} €{ligne}")

print()
print("Probabilité que le gain en pouvoir d'achat final soit sous le seuil, par scénario :")
print(f"{'seuil':>12}" + "".join(f"{n:>14}" for n in noms_scen))
for seuil in SEUILS_GAIN:
    ligne = "".join(f"{100 * stats_scen[n]['proba_gain_sous_seuil'][seuil]:13.1f}%" for n in noms_scen)
    print(f"{seuil:>10.0f} €{ligne}")


# ===========================================================================
# GRAPHIQUES : 3 pages
# ===========================================================================
#   page 1 : résultat général (distribution du patrimoine final, par placement)
#   page 2 : synthèse du portefeuille, 2 lignes (capital / gain net) x 3 colonnes
#            (déterministe / Monte-Carlo / scénarios de rendement)
#   page 3 : annexes (scénarios du PEA, composition de l'assurance vie, gain du PEA)

# "ecran" : grandes figures, à faire défiler ; "a4" : paysage A4 (rapport imprimé)
FORMAT_GRAPHIQUES = "ecran"
EXPORTER_RAPPORT_PDF = True     # True : écrit aussi un PDF de 3 pages (paysage A4)

graphiques.page_repartition(pf, format=FORMAT_GRAPHIQUES)
graphiques.page_synthese(pf, format=FORMAT_GRAPHIQUES)
graphiques.page_annexes(pf, placement_scenarios="PEA", placement_poches="Assurance Vie",
                        format=FORMAT_GRAPHIQUES)

if EXPORTER_RAPPORT_PDF:
    graphiques.rapport_pdf(pf, "rapport_patrimoine.pdf",
                           placement_scenarios="PEA", placement_poches="Assurance Vie")

# Graphiques détaillés par placement (décommenter si besoin) :
# graphiques.tracer_deterministe(pf, "capital_reel", "Capital réel (déterministe)", "€ constants")
# graphiques.tracer_deterministe(pf, "gain_reel", "Gain en pouvoir d'achat (déterministe)", "€ constants")
# graphiques.comparer_capitaux(pf)     # une courbe + bande ± 1 écart-type par placement
# graphiques.comparer_gains(pf)
