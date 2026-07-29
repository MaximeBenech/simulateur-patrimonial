# -*- coding: utf-8 -*-
"""
placement.py
============

Définit la classe `Placement`, qui représente un support d'investissement
individuel (PEA, PEL, Assurance Vie, Livret A, etc.).

Un `Placement` connaît ses propres paramètres financiers (capital initial,
versement mensuel, taux de rendement, frais, volatilité...) mais délègue le
calcul de son évolution dans le temps aux fonctions du module
`simulation.py`. Cela sépare clairement :
    - les DONNÉES du placement (ce fichier)  -> paramètres + résultats
    - le MOTEUR DE SIMULATION                -> simulation.py
    - le REGROUPEMENT en portefeuille        -> portefeuille.py
    - la VISUALISATION                       -> graphiques.py

Cette séparation permet de faire évoluer le moteur de simulation (nouvelles
lois de probabilité, nouveaux types de projection...) sans toucher à la
classe Placement, et d'ajouter de nouveaux attributs/fonctionnalités au
placement (liquidité, retrait partiel, rente viagère...) sans toucher au
moteur de calcul.
"""

import simulation


class Placement:
    """
    Représente un placement financier individuel.

    Paramètres d'entrée (snapshot + hypothèses)
    --------------------------------------------
    nom : str
        Nom du placement (ex: "PEA").
    capital_initial : float
        Capital déjà investi au moment du snapshot (€).
    versement_mensuel : float
        Versement mensuel MOYEN prévu (€). En projection déterministe il
        est appliqué tel quel ; en Monte-Carlo, il est tiré aléatoirement
        chaque année autour de cette moyenne si `versement_incertitude` > 0.
    versement_incertitude : float, optionnel (défaut 0)
        Écart-type du versement mensuel autour de sa moyenne (€), utilisé
        uniquement en Monte-Carlo. Modélise le fait qu'un versement "libre"
        n'est pas identique d'une année sur l'autre (épargne résiduelle
        variable). 0 = versement supposé parfaitement constant.
    taux_moyen : float
        Rendement annuel moyen espéré, hors frais (ex: 0.07 pour 7 %/an).
    volatilite : float, optionnel (défaut 0)
        Écart-type annuel du rendement, utilisé uniquement en Monte-Carlo
        (0 = pas d'aléa : le rendement tiré est alors toujours égal à
        taux_moyen, quelle que soit la loi choisie).
    loi_rendement : str, optionnel (défaut "normale")
        Loi de probabilité suivie par le rendement annuel tiré en
        Monte-Carlo. Valeurs possibles : "normale", "student", "lognormale".
        Voir simulation.tirer_valeurs() pour le détail de chaque loi et de
        ses paramètres additionnels.
    parametres_loi : dict, optionnel
        Paramètres additionnels de la loi choisie (ex: {"degres_liberte": 5}
        pour une loi de Student — plus la valeur est petite, plus les
        scénarios extrêmes sont fréquents que dans une loi Normale, ce qui
        est réaliste pour des marchés actions).
    frais : float, optionnel (défaut 0)
        Frais annuels de gestion, en fraction du rendement brut (ex: 0.006
        = 0.6 %/an), appliqués comme dans le script de base :
        facteur_net = (1 + taux) * (1 - frais).
    ps : bool, optionnel (défaut True)
        Indique si les prélèvements sociaux s'appliquent aux gains de ce
        placement (certains supports en sont partiellement exonérés). Le
        TAUX de prélèvements sociaux, lui, est un paramètre économique
        global, passé lors de la projection (voir portefeuille.py).
    duree_blocage : int, optionnel (défaut 0)
        Durée de blocage/indisponibilité des fonds, en années (0 = liquide
        à tout moment). Point d'extension future — non exploité dans les
        calculs actuels, mais conservé pour préparer la prise en compte de
        la liquidité (cf. objectifs du projet).
    liquide : bool, optionnel (défaut True)
        Indique si un retrait partiel est en principe possible. Point
        d'extension future (voir méthode `retrait_partiel`).
    couleur : str, optionnel
        Couleur matplotlib utilisée pour les graphiques (ex: "#2ca02c").

    Attributs calculés
    -------------------
    historique : list[dict]
        Rempli par projeter_deterministe(). Une entrée par année :
        {"annee", "capital_nominal", "capital_reel",
         "gain_nominal", "gain_reel"}.
    resultats_mc : dict[str, numpy.ndarray] ou None
        Rempli par projeter_monte_carlo(). Clés "capital_nominal",
        "capital_reel", "gain_nominal", "gain_reel", chacune un tableau de
        forme (n_simulations, n_annees).
    """

    def __init__(self,
                 nom,
                 capital_initial,
                 versement_mensuel,
                 taux_moyen,
                 volatilite=0.0,
                 loi_rendement="normale",
                 parametres_loi=None,
                 versement_incertitude=0.0,
                 frais=0.0,
                 ps=True,
                 duree_blocage=0,
                 liquide=True,
                 couleur=None):

        self.nom = nom
        self.capital_initial = capital_initial
        self.versement_mensuel = versement_mensuel
        self.versement_incertitude = versement_incertitude
        self.taux_moyen = taux_moyen
        self.volatilite = volatilite
        self.loi_rendement = loi_rendement
        self.parametres_loi = parametres_loi or {}
        self.frais = frais
        self.ps = ps
        self.duree_blocage = duree_blocage
        self.liquide = liquide
        self.couleur = couleur

        # Résultats de projection (remplis par les méthodes projeter_*)
        self.historique = []       # projection déterministe (liste de dicts)
        self.resultats_mc = None   # projection Monte-Carlo (dict de tableaux numpy)

    # -----------------------------------------------------------------
    def projeter_deterministe(self, annees, inflation, ps_global):
        """
        Projection déterministe (une seule trajectoire, rendement et
        versement constants égaux à leur moyenne). Délègue le calcul à
        simulation.projeter_deterministe().

        Paramètres
        ----------
        annees : int
            Horizon de projection, en années.
        inflation : float
            Taux d'inflation annuel moyen constant (ex: 0.02).
        ps_global : float
            Taux de prélèvements sociaux (ex: 0.172).

        Retour
        ------
        list[dict] : self.historique (également stocké sur l'instance).
        """
        self.historique = simulation.projeter_deterministe(
            self, annees, inflation, ps_global
        )
        return self.historique

    # -----------------------------------------------------------------
    def projeter_monte_carlo(self, annees, inflations_annuelles, ps_global,
                              n_simulations, rng=None):
        """
        Projection stochastique (Monte-Carlo). Délègue le calcul à
        simulation.projeter_monte_carlo().

        Paramètres
        ----------
        annees : int
            Horizon de projection, en années.
        inflations_annuelles : numpy.ndarray, forme (n_simulations, annees)
            Trajectoires d'inflation ANNUELLE déjà tirées au niveau du
            portefeuille (voir remarque de conception dans simulation.py :
            l'inflation est partagée entre tous les placements d'un même
            scénario, car c'est un phénomène macroéconomique commun).
        ps_global : float
            Taux de prélèvements sociaux.
        n_simulations : int
            Nombre de scénarios simulés.
        rng : numpy.random.Generator, optionnel
            Générateur aléatoire (pour reproductibilité). Si None, un
            générateur par défaut est créé.

        Retour
        ------
        dict[str, numpy.ndarray] : self.resultats_mc (également stocké sur
        l'instance).
        """
        self.resultats_mc = simulation.projeter_monte_carlo(
            self, annees, inflations_annuelles, ps_global, n_simulations, rng
        )
        return self.resultats_mc

    # -----------------------------------------------------------------
    def capital_final(self):
        """Capital réel en fin de projection déterministe (dernière année)."""
        if not self.historique:
            raise ValueError(
                f"Aucune projection déterministe pour {self.nom}. "
                f"Appeler projeter_deterministe() d'abord."
            )
        return self.historique[-1]["capital_reel"]

    def gain_final(self):
        """Gain réel en fin de projection déterministe (dernière année)."""
        if not self.historique:
            raise ValueError(
                f"Aucune projection déterministe pour {self.nom}. "
                f"Appeler projeter_deterministe() d'abord."
            )
        return self.historique[-1]["gain_reel"]

    # -----------------------------------------------------------------
    # Points d'extension future (volontairement non implémentés)
    # -----------------------------------------------------------------
    def retrait_partiel(self, montant, annee):
        """
        Point d'extension future : simuler un retrait partiel à une année
        donnée (impact sur le capital, et éventuellement sur la fiscalité
        si retiré avant la fin de `duree_blocage`). Non implémenté à ce
        stade — les attributs `liquide` et `duree_blocage` sont prévus
        pour préparer cette fonctionnalité.
        """
        raise NotImplementedError(
            "Retrait partiel non implémenté - point d'extension future."
        )

    def convertir_rente_viagere(self, age_conversion):
        """
        Point d'extension future : convertir tout ou partie du capital en
        rente viagère à un âge donné. Non implémenté à ce stade.
        """
        raise NotImplementedError(
            "Conversion en rente viagère non implémentée - point d'extension future."
        )

    def __repr__(self):
        return f"Placement({self.nom!r}, capital_initial={self.capital_initial})"
