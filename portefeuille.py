# -*- coding: utf-8 -*-
"""
portefeuille.py
================

Définit la classe `Portefeuille`, qui regroupe plusieurs `Placement` et
fournit les vues agrégées (capital total, répartition, statistiques de
risque...).

C'est ce module qui pilote les projections Monte-Carlo à l'échelle globale,
et en particulier :
    - le tirage PARTAGÉ des trajectoires d'inflation (voir la remarque de
      conception dans simulation.py) : une seule trajectoire d'inflation est
      tirée par scénario, puis distribuée à tous les placements de ce scénario ;
    - l'application des PLAFONDS de versement et des DÉBORDEMENTS d'un
      placement plein vers un autre (cela suppose de voir tous les placements
      à la fois, d'où sa place ici) ;
    - les SCÉNARIOS (pessimiste / central / optimiste...) : le portefeuille est
      relancé une fois par scénario.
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
    ps_global : float, optionnel (défaut 0.186)
        Taux de prélèvements sociaux PAR DÉFAUT, appliqué aux placements qui
        n'ont pas leur propre `taux_ps` (ou `ps=False`). Depuis le 1er janvier
        2026 : 18,6 % sur le PEA et les revenus mobiliers, mais 17,2 % sur
        l'assurance vie et le PEL, et 0 % sur les livrets réglementés : le plus
        sûr est de renseigner `taux_ps` placement par placement.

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
    resultats_scenarios : dict[str, Portefeuille] ou None
        Rempli par projeter_scenarios() : un portefeuille COMPLET (copies des
        placements, projections déterministe et Monte-Carlo) par scénario.
    """

    def __init__(self,
                 nom="Portefeuille",
                 inflation_moyenne=0.02,
                 inflation_volatilite=0.0,
                 inflation_loi="normale",
                 ps_global=0.186):

        self.nom = nom
        self.inflation_moyenne = inflation_moyenne
        self.inflation_volatilite = inflation_volatilite
        self.inflation_loi = inflation_loi
        self.ps_global = ps_global

        self.placements = []

        self.annees_projection = None
        self.resultats_mc = None
        self.resultats_scenarios = None

    # -----------------------------------------------------------------
    def ajouter_placement(self, placement):
        """Ajoute un Placement au portefeuille (les noms doivent être uniques)."""
        if any(p.nom == placement.nom for p in self.placements):
            raise ValueError(f"Il y a déjà un placement nommé {placement.nom!r}.")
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

        # Plafonds et débordements (vue d'ensemble nécessaire : l'excédent d'un
        # placement plein devient un versement d'un autre).
        flux, excedents = {}, {}
        if any(p.plafond is not None for p in self.placements):
            demandes = {p.nom: np.full((1, annees), float(p.versement_mensuel))
                        for p in self.placements}
            flux, excedents = simulation.repartir_versements(self.placements, demandes, annees)

        for p in self.placements:
            effectifs = flux.get(p.nom)
            p.projeter_deterministe(
                annees, self.inflation_moyenne, self.ps_global,
                versements_effectifs=None if effectifs is None else effectifs[0],
            )
            if p.nom in excedents:
                p.excedent_deterministe = float(excedents[p.nom].sum())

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

        # Phase 1 : tirage des aléas de chaque placement, dans l'ordre de la
        # liste (même flux de nombres aléatoires que dans les versions sans
        # plafond : à seed fixe, les résultats sont identiques).
        aleas = {p.nom: p.tirer_aleas_mc(annees, n_simulations, rng)
                 for p in self.placements}

        # Phase 2 : plafonds et débordements entre placements.
        flux, excedents = {}, {}
        if any(p.plafond is not None for p in self.placements):
            flux, excedents = simulation.repartir_versements(
                self.placements,
                {nom: a["versements"] for nom, a in aleas.items()},
                annees,
            )

        # Phase 3 : calcul des trajectoires de capital.
        for p in self.placements:
            p.projeter_monte_carlo(
                annees, inflations, self.ps_global, n_simulations, rng=rng,
                aleas=aleas[p.nom], versements_effectifs=flux.get(p.nom),
            )
            p.excedent_mc = (excedents[p.nom].sum(axis=1)
                             if p.nom in excedents else None)

        cles = ["capital_nominal", "capital_reel", "gain_nominal", "gain_reel",
                "gain_nominal_deflate",
                "temoin_capital_nominal", "temoin_capital_reel", "temoin_gain_reel"]
        self.resultats_mc = {
            cle: sum(p.resultats_mc[cle] for p in self.placements)
            for cle in cles
        }
        return self.resultats_mc

    # -----------------------------------------------------------------
    # SCÉNARIOS (pessimiste / central / optimiste...)
    # -----------------------------------------------------------------
    def noms_scenarios(self):
        """Noms des scénarios définis par au moins un placement, dans l'ordre d'apparition."""
        noms = []
        for p in self.placements:
            for nom in (p.scenarios or {}):
                if nom not in noms:
                    noms.append(nom)
        return noms

    def projeter_scenarios(self, annees, n_simulations, rng=None, noms=None):
        """
        Relance TOUTE la simulation (déterministe + Monte-Carlo) une fois par
        scénario, en ne changeant que le rendement moyen des placements qui
        définissent ce scénario (Placement.scenarios). Les autres placements
        gardent leurs hypothèses.

        Pourquoi des scénarios en plus de la bande "moyenne ± écart-type" : la
        bande mesure l'effet du HASARD pour un rendement moyen µ fixé. Mais µ
        n'est pas connu : estimé sur quelques années, il est entaché d'une
        erreur de l'ordre de σ/√T, souvent plus grande que l'écart entre deux
        placements. Les scénarios montrent ce qui change si µ est plus bas ou
        plus haut que l'hypothèse centrale.

        Même hasard dans tous les scénarios : on tire UNE graine à partir de
        `rng`, et chaque scénario repart de cette même graine. Les trajectoires
        aléatoires (krachs, mauvaises années, versements) sont donc
        identiques d'un scénario à l'autre, et seul µ change : les écarts
        observés sont dus à µ, pas au bruit d'échantillonnage.

        Les placements originaux ne sont pas modifiés (on travaille sur des
        copies).

        Paramètres
        ----------
        annees, n_simulations : comme projeter_monte_carlo().
        rng : numpy.random.Generator, optionnel
        noms : list[str], optionnel
            Scénarios à calculer (par défaut : tous ceux de noms_scenarios()).

        Retour
        ------
        dict {nom_scenario: Portefeuille}, aussi stocké dans
        self.resultats_scenarios. Chaque Portefeuille est complet : on peut lui
        appliquer statistiques_risque(), capital_total(), les graphiques...
        """
        rng = rng if rng is not None else np.random.default_rng()
        noms = list(noms) if noms is not None else self.noms_scenarios()
        if not noms:
            raise ValueError(
                "Aucun scénario défini : renseigner `scenarios={...}` sur au moins "
                "un placement."
            )

        graine = int(rng.integers(0, 2 ** 32))
        self.resultats_scenarios = {}
        for nom in noms:
            pf = Portefeuille(
                nom=f"{self.nom} — {nom}",
                inflation_moyenne=self.inflation_moyenne,
                inflation_volatilite=self.inflation_volatilite,
                inflation_loi=self.inflation_loi,
                ps_global=self.ps_global,
            )
            for p in self.placements:
                pf.ajouter_placement(p.avec_scenario(nom))
            pf.projeter_deterministe(annees)
            pf.projeter_monte_carlo(annees, n_simulations,
                                    rng=np.random.default_rng(graine))
            self.resultats_scenarios[nom] = pf

        return self.resultats_scenarios

    # -----------------------------------------------------------------
    def rapport_plafonds(self):
        """
        Résumé de l'effet des plafonds de versement, pour les placements qui en
        ont un. À appeler après projeter_deterministe() et/ou
        projeter_monte_carlo().

        Retour : list[dict] (une entrée par placement à plafond) avec :
            "nom", "plafond", "debordement" (nom de la cible ou None),
            "excedent_deterministe" (€ au-dessus du plafond, projection
            déterministe), "excedent_mc_moyen" (€, moyenne des scénarios) et
            "proba_plafond_atteint" (part des scénarios Monte-Carlo où le
            plafond est atteint avant la fin de l'horizon).
        """
        rapport = []
        for p in self.placements:
            if p.plafond is None:
                continue
            entree = {
                "nom": p.nom,
                "plafond": p.plafond,
                "debordement": p.debordement,
                "excedent_deterministe": p.excedent_deterministe,
                "excedent_mc_moyen": None,
                "proba_plafond_atteint": None,
            }
            if p.excedent_mc is not None:
                entree["excedent_mc_moyen"] = float(np.mean(p.excedent_mc))
                entree["proba_plafond_atteint"] = float(np.mean(p.excedent_mc > 1e-9))
            rapport.append(entree)
        return rapport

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

    def temoin_capital_total(self, annee=None):
        """
        Capital réel (euros d'aujourd'hui) d'un compte à 0 % qui aurait reçu tous
        les versements programmés de tous les placements (projection déterministe).
        """
        idx = self._index_annee(annee)
        return sum(p.historique[idx]["temoin_capital_reel"] for p in self.placements)

    def temoin_gain_total(self, annee=None):
        """
        Gain en pouvoir d'achat du compte à 0 % (déterministe) : négatif dès que
        l'inflation est positive. C'est la perte due à l'inflation seule.
        """
        idx = self._index_annee(annee)
        return sum(p.historique[idx]["temoin_gain_reel"] for p in self.placements)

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
            "proba_gain_sous_seuil"    : {seuil: probabilité, ...},
            "temoin_capital_moyen", "temoin_gain_moyen" : capital réel et gain en
                pouvoir d'achat moyens du compte à 0 % (tous les versements
                programmés laissés sans rendement),
            "proba_sous_temoin" : part des scénarios où le capital réel du
                portefeuille finit SOUS celui du compte à 0 % (même simulation).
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
        if "temoin_capital_reel" in self.resultats_mc:
            temoin_cap = self.resultats_mc["temoin_capital_reel"][:, idx]
            resultat["temoin_capital_moyen"] = float(np.mean(temoin_cap))
            resultat["temoin_gain_moyen"] = float(np.mean(self.resultats_mc["temoin_gain_reel"][:, idx]))
            resultat["proba_sous_temoin"] = float(np.mean(capitaux < temoin_cap))

        for seuil in (seuils_capital or []):
            resultat["proba_capital_sous_seuil"][seuil] = float(np.mean(capitaux < seuil))

        for seuil in (seuils_gain or []):
            resultat["proba_gain_sous_seuil"][seuil] = float(np.mean(gains < seuil))

        return resultat

    def __repr__(self):
        return f"Portefeuille({self.nom!r}, {len(self.placements)} placement(s))"
