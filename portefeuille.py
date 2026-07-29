# -*- coding: utf-8 -*-
"""
portefeuille.py
================

Définit la classe `Portefeuille`, qui regroupe plusieurs `Placement` et
fournit les vues agrégées (capital total, répartition, statistiques de
risque...).

C'est ce module qui pilote les projections Monte-Carlo à l'échelle globale,
et en particulier le tirage PARTAGÉ des trajectoires d'inflation (voir la
remarque de conception dans simulation.py) : une seule trajectoire
d'inflation est tirée par scénario, puis distribuée à tous les placements
de ce scénario.
"""

import numpy as np

import simulation


class Portefeuille:
    """
    Regroupe plusieurs Placement et calcule des vues agrégées.

    Paramètres
    ----------
    nom : str, optionnel (défaut "Portefeuille")
        Nom du portefeuille (affichage uniquement).
    inflation_moyenne : float, optionnel (défaut 0.02)
        Taux d'inflation annuel moyen, utilisé pour toutes les projections
        (déterministe et Monte-Carlo).
    inflation_volatilite : float, optionnel (défaut 0)
        Écart-type annuel de l'inflation, utilisé uniquement en
        Monte-Carlo (0 = inflation supposée constante).
    inflation_loi : str, optionnel (défaut "normale")
        Loi de probabilité de l'inflation en Monte-Carlo (voir
        simulation.tirer_valeurs pour les lois disponibles).
    ps_global : float, optionnel (défaut 0.172)
        Taux de prélèvements sociaux (France : 17.2 % au moment de
        l'écriture de ce script).

    Attributs calculés
    -------------------
    placements : list[Placement]
    annees_projection : int ou None
        Horizon de la dernière projection effectuée (déterministe ou
        Monte-Carlo).
    resultats_mc : dict[str, numpy.ndarray] ou None
        Résultats Monte-Carlo agrégés du PORTEFEUILLE (somme des
        placements, scénario par scénario). Même structure que
        Placement.resultats_mc.
    """

    def __init__(self,
                 nom="Portefeuille",
                 inflation_moyenne=0.02,
                 inflation_volatilite=0.0,
                 inflation_loi="normale",
                 ps_global=0.172):

        self.nom = nom
        self.inflation_moyenne = inflation_moyenne
        self.inflation_volatilite = inflation_volatilite
        self.inflation_loi = inflation_loi
        self.ps_global = ps_global

        self.placements = []

        self.annees_projection = None
        self.resultats_mc = None

    # -----------------------------------------------------------------
    def ajouter_placement(self, placement):
        """Ajoute un Placement au portefeuille."""
        self.placements.append(placement)

    def supprimer_placement(self, nom):
        """Retire du portefeuille le(s) placement(s) portant ce nom."""
        self.placements = [p for p in self.placements if p.nom != nom]

    # -----------------------------------------------------------------
    def projeter_deterministe(self, annees):
        """
        Lance la projection déterministe de tous les placements du
        portefeuille (remplit placement.historique pour chacun) et
        mémorise `annees` pour les méthodes d'agrégation ci-dessous.

        Paramètres
        ----------
        annees : int
            Horizon de projection, en années.
        """
        self.annees_projection = annees
        for p in self.placements:
            p.projeter_deterministe(annees, self.inflation_moyenne, self.ps_global)

    # -----------------------------------------------------------------
    def projeter_monte_carlo(self, annees, n_simulations, rng=None):
        """
        Lance la projection Monte-Carlo de tous les placements du
        portefeuille.

        Tire UNE trajectoire d'inflation par simulation, PARTAGÉE par tous
        les placements de cette simulation (voir remarque de conception
        dans simulation.py), puis appelle placement.projeter_monte_carlo()
        pour chaque placement avec cette trajectoire commune.

        Paramètres
        ----------
        annees : int
            Horizon de projection, en années.
        n_simulations : int
            Nombre de scénarios simulés.
        rng : numpy.random.Generator, optionnel
            Générateur aléatoire (pour reproductibilité).

        Retour
        ------
        dict[str, numpy.ndarray] : self.resultats_mc (résultats du
        portefeuille = somme des placements, scénario par scénario),
        également stocké sur l'instance. Chaque placement.resultats_mc est
        aussi rempli individuellement.
        """
        rng = rng if rng is not None else np.random.default_rng()
        self.annees_projection = annees

        inflations = simulation.tirer_valeurs(
            self.inflation_loi,
            self.inflation_moyenne,
            self.inflation_volatilite,
            (n_simulations, annees),
            rng=rng,
        )

        for p in self.placements:
            p.projeter_monte_carlo(annees, inflations, self.ps_global,
                                    n_simulations, rng=rng)

        cles = ["capital_nominal", "capital_reel", "gain_nominal", "gain_reel"]
        self.resultats_mc = {
            cle: sum(p.resultats_mc[cle] for p in self.placements)
            for cle in cles
        }
        return self.resultats_mc

    # -----------------------------------------------------------------
    def capital_total(self, annee=None):
        """
        Capital réel total (somme des placements) à une année donnée de la
        projection déterministe. `annee` est le numéro d'année (1 =
        première année projetée) ; par défaut, dernière année.
        """
        idx = self._index_annee(annee)
        return sum(p.historique[idx]["capital_reel"] for p in self.placements)

    def gain_total(self, annee=None):
        """Gain réel total à une année donnée (projection déterministe)."""
        idx = self._index_annee(annee)
        return sum(p.historique[idx]["gain_reel"] for p in self.placements)

    def historique_capital_total(self):
        """Liste du capital réel total, année par année (déterministe)."""
        n = self.annees_projection
        return [
            sum(p.historique[i]["capital_reel"] for p in self.placements)
            for i in range(n)
        ]

    def historique_gain_total(self):
        """Liste du gain réel total, année par année (déterministe)."""
        n = self.annees_projection
        return [
            sum(p.historique[i]["gain_reel"] for p in self.placements)
            for i in range(n)
        ]

    def repartition(self, annee=None):
        """
        Répartition du capital réel entre placements à une année donnée
        (projection déterministe), sous forme de dict {nom: pourcentage}.
        """
        idx = self._index_annee(annee)
        total = self.capital_total(annee)
        if total == 0:
            return {p.nom: 0.0 for p in self.placements}
        return {
            p.nom: 100 * p.historique[idx]["capital_reel"] / total
            for p in self.placements
        }

    def valeur(self, annee):
        """Alias de capital_total(annee) : capital réel total à une année donnée."""
        return self.capital_total(annee)

    def _index_annee(self, annee):
        """
        Convertit un numéro d'année (1-indexé, comme dans placement.historique)
        en index de liste (0-indexé). Si `annee` est None, retourne l'index
        de la dernière année projetée.
        """
        n = self.annees_projection
        if n is None:
            raise ValueError("Aucune projection déterministe disponible. "
                              "Appeler projeter_deterministe() d'abord.")
        if annee is None:
            return n - 1
        if not (1 <= annee <= n):
            raise ValueError(f"annee doit être comprise entre 1 et {n}")
        return annee - 1

    # -----------------------------------------------------------------
    # AJOUT IMPORTANT (objectifs du projet) : statistiques de risque à
    # partir de la projection Monte-Carlo — probabilité d'être sous des
    # seuils de capital/gain choisis par l'utilisateur, capital minimal
    # observé, écart-type des résultats, gain moyen. Cette méthode n'était
    # pas listée dans la structure hiérarchique initiale mais est
    # explicitement requise par les objectifs.
    # -----------------------------------------------------------------
    def statistiques_risque(self, seuils_capital=None, seuils_gain=None, annee=None):
        """
        Calcule des statistiques de risque à partir de la dernière
        projection Monte-Carlo (self.resultats_mc), pour une année donnée.

        Paramètres
        ----------
        seuils_capital : list[float], optionnel
            Seuils de capital réel total (€) choisis par l'utilisateur
            (par exemple 5 seuils). Pour chacun, on calcule la probabilité
            que le capital réel total soit STRICTEMENT INFÉRIEUR à ce seuil.
        seuils_gain : list[float], optionnel
            Idem pour le gain réel total.
        annee : int, optionnel
            Année (1-indexée) à analyser. Par défaut, dernière année de la
            projection Monte-Carlo.

        Retour
        ------
        dict avec :
            "capital_moyen", "capital_ecart_type", "capital_minimum",
            "gain_moyen", "gain_ecart_type", "gain_minimum",
            "proba_capital_sous_seuil" : {seuil: probabilité, ...},
            "proba_gain_sous_seuil"    : {seuil: probabilité, ...}
        """
        if self.resultats_mc is None:
            raise ValueError("Aucune projection Monte-Carlo disponible. "
                              "Appeler projeter_monte_carlo() d'abord.")

        idx = self._index_annee(annee)
        capitaux = self.resultats_mc["capital_reel"][:, idx]
        gains = self.resultats_mc["gain_reel"][:, idx]

        resultat = {
            "capital_moyen": float(np.mean(capitaux)),
            "capital_ecart_type": float(np.std(capitaux)),
            "capital_minimum": float(np.min(capitaux)),
            "gain_moyen": float(np.mean(gains)),
            "gain_ecart_type": float(np.std(gains)),
            "gain_minimum": float(np.min(gains)),
            "proba_capital_sous_seuil": {},
            "proba_gain_sous_seuil": {},
        }

        for seuil in (seuils_capital or []):
            resultat["proba_capital_sous_seuil"][seuil] = float(np.mean(capitaux < seuil))

        for seuil in (seuils_gain or []):
            resultat["proba_gain_sous_seuil"][seuil] = float(np.mean(gains < seuil))

        return resultat

    def __repr__(self):
        return f"Portefeuille({self.nom!r}, {len(self.placements)} placement(s))"
