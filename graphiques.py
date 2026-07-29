# -*- coding: utf-8 -*-
"""
graphiques.py
=============

Fonctions de visualisation pour un `Portefeuille` déjà projeté
(déterministe et/ou Monte-Carlo). Toutes les fonctions prennent un objet
Portefeuille en entrée et utilisent matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt


# =======================================================================
# Graphiques déterministes (généralisation du script de base)
# =======================================================================

def tracer_deterministe(portefeuille, cle, titre, ylabel):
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

def _comparer_avec_incertitude(portefeuille, cle, titre, ylabel):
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

    ax.set_title(titre)
    ax.set_xlabel("Année")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()


def comparer_capitaux(portefeuille, cle="capital_reel"):
    """
    Courbes d'évolution du capital de chaque placement (moyenne des
    scénarios Monte-Carlo), avec une zone ombrée représentant
    moyenne ± 1 écart-type (incertitude).
    """
    _comparer_avec_incertitude(
        portefeuille, cle,
        titre="Évolution du capital (moyenne ± 1 écart-type, Monte-Carlo)",
        ylabel="€ constants" if "reel" in cle else "€ nominaux",
    )


def comparer_gains(portefeuille, cle="gain_reel"):
    """
    Courbes d'évolution du gain net de chaque placement (moyenne des
    scénarios Monte-Carlo), avec une zone ombrée représentant
    moyenne ± 1 écart-type (incertitude).
    """
    _comparer_avec_incertitude(
        portefeuille, cle,
        titre="Évolution du gain net (moyenne ± 1 écart-type, Monte-Carlo)",
        ylabel="€ constants" if "reel" in cle else "€ nominaux",
    )


# =======================================================================
# 4.1 — Histogramme du patrimoine final (Monte-Carlo), décomposé par placement
# =======================================================================

def histogramme_patrimoine_final(portefeuille, cle="capital_reel", n_bins=30, titre=None):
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
    """
    if portefeuille.resultats_mc is None:
        raise ValueError("Aucune projection Monte-Carlo disponible. "
                          "Appeler portefeuille.projeter_monte_carlo() d'abord.")

    total = portefeuille.resultats_mc[cle][:, -1]
    n_simulations = len(total)

    effectifs, bornes = np.histogram(total, bins=n_bins)
    largeur = bornes[1] - bornes[0]
    centres = (bornes[:-1] + bornes[1:]) / 2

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

    ax.set_title(titre or f"Distribution du patrimoine final ({n_simulations} scénarios)")
    ax.set_xlabel(f"{cle.replace('_', ' ')} (€)")
    ax.set_ylabel("Nombre de scénarios")
    ax.legend()
    plt.tight_layout()
    plt.show()
