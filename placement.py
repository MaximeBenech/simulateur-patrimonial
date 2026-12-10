# -*- coding: utf-8 -*-
"""
placement.py
============

Définit la classe `Placement`, qui représente un support d'investissement
individuel (PEA, PEL, Assurance Vie, Livret A, etc.), et la petite classe de
données `Poche`, qui décrit un sous-support OPTIONNEL à l'intérieur d'un
placement (ex. fonds euros / obligations / actions dans une assurance vie).

Un `Placement` connaît ses propres paramètres financiers (capital initial,
versement mensuel, taux de rendement, frais, volatilité...) mais délègue le
calcul de son évolution dans le temps aux fonctions du module
`simulation.py`. Cela sépare clairement :
    - les DONNÉES du placement (ce fichier)  -> paramètres + résultats
    - le MOTEUR DE SIMULATION                -> simulation.py
    - le REGROUPEMENT en portefeuille        -> portefeuille.py
    - la VISUALISATION                       -> graphiques.py

Principe : "tout est dans Placement, les détails sont optionnels"
------------------------------------------------------------------
Il n'y a qu'UNE classe de placement. Les raffinements se branchent dessus par
des paramètres optionnels, tous désactivés par défaut :

    taux_ps        taux de prélèvements sociaux propre au placement
    scenarios      plusieurs hypothèses de rendement (pessimiste/central/optimiste)
    poches         découpage en sous-supports (assurance vie, PEA multi-fonds...)
    plafond        plafond légal de versements (livrets, PEL, PEA...)
    debordement    où part l'excédent quand le plafond est atteint

Un placement simple (livret, PEL) ignore tout cela ; une assurance vie ou un
PEA peut activer ce dont il a besoin. En interne, un placement sans poches est
traité comme un placement à UNE poche de poids 1 : le moteur est le même.
"""

import copy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import simulation

LOIS_POCHES = ("normale", "student")
REBALANCEMENTS = ("aucun", "annuel")


# =======================================================================
# POCHE : sous-support d'un placement (donnée pure)
# =======================================================================

@dataclass
class Poche:
    """
    Sous-support d'un placement. Exemple pour une assurance vie : une poche
    "Fonds euros", une poche "Obligations", une poche "Actions".

    Paramètres
    ----------
    nom : str
        Nom de la poche (unique dans le placement).
    poids : float
        Part du placement investie dans cette poche. Ce sont des poids
        RELATIFS : ils sont normalisés pour sommer à 1, donc on peut les
        saisir en pourcentages (66.34, 22.43, 11.23) ou en fractions.
        Le capital initial ET chaque versement mensuel sont répartis selon ces
        poids.
    taux_moyen : float
        Rendement annuel moyen espéré de la poche, AVANT les frais de la poche
        (ex. 0.014 = 1,4 %/an). Pour un fonds euros, c'est le taux servi
        (déjà net des frais de gestion de l'assureur, brut de prélèvements
        sociaux) : on met alors frais=0.
    volatilite : float
        Écart-type annuel du rendement (0 = rendement certain).
    loi_rendement : str
        "normale" ou "student" (queues épaisses, krachs plus fréquents qu'avec
        une Normale). Pas de lognormale pour les poches.
    parametres_loi : dict
        Ex. {"degres_liberte": 5} pour Student.
    frais : float
        Frais annuels propres à cette poche : frais courants du fonds, et frais
        de gestion de l'assureur sur les unités de compte. S'ajoutent aux
        éventuels frais du placement (Placement.frais). Même convention que
        Placement.frais : facteur net = (1 + rendement) * (1 - frais).
    plancher : float ou None
        Rendement annuel minimal possible. Sert à modéliser une garantie en
        capital : fonds euros -> plancher=0.0 (le rendement tiré ne peut pas
        être négatif). None = pas de garantie.
    couleur : str, optionnel
        Couleur matplotlib pour les graphiques de composition.
    description : str
        Texte libre : ce que contient la poche et pourquoi ces hypothèses.
        Affiché par Placement.decrire().
    """
    nom: str
    poids: float
    taux_moyen: float
    volatilite: float = 0.0
    loi_rendement: str = "normale"
    parametres_loi: dict = field(default_factory=dict)
    frais: float = 0.0
    plancher: Optional[float] = None
    couleur: Optional[str] = None
    description: str = ""


# =======================================================================
# PLACEMENT
# =======================================================================

class Placement:
    """
    Représente un placement financier individuel.

    Paramètres d'entrée de base (snapshot + hypothèses)
    ----------------------------------------------------
    nom : str
        Nom du placement (ex: "PEA"). Unique dans un portefeuille (il sert
        aussi à désigner la cible d'un débordement).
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
        À omettre (None) si le placement est découpé en `poches` : chaque
        poche a alors son propre taux.
    volatilite : float, optionnel (défaut 0)
        Écart-type annuel du rendement, utilisé uniquement en Monte-Carlo
        (0 = pas d'aléa : le rendement tiré est alors toujours égal à
        taux_moyen, quelle que soit la loi choisie). Sans poches uniquement.
    loi_rendement : str, optionnel (défaut "normale")
        Loi de probabilité suivie par le rendement annuel tiré en
        Monte-Carlo. Valeurs possibles : "normale", "student", "lognormale".
        Voir simulation.tirer_valeurs() pour le détail de chaque loi et de
        ses paramètres additionnels. Sans poches uniquement.
    parametres_loi : dict, optionnel
        Paramètres additionnels de la loi choisie (ex: {"degres_liberte": 5}
        pour une loi de Student — plus la valeur est petite, plus les
        scénarios extrêmes sont fréquents que dans une loi Normale, ce qui
        est réaliste pour des marchés actions). Sans poches uniquement.
    frais : float, optionnel (défaut 0)
        Frais annuels, appliqués comme dans le script de base :
        facteur_net = (1 + taux) * (1 - frais). (Ce sont des points de
        pourcentage de capital par an : 0.006 = 0,6 %/an du capital, pas
        0,6 % du rendement.) Avec des poches, ce sont des frais de CONTRAT
        communs à toutes les poches, qui s'ajoutent aux frais de chaque poche.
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

    Prélèvements sociaux
    --------------------
    ps : bool, optionnel (défaut True)
        Interrupteur historique. ps=False = aucun prélèvement social (raccourci
        pour les livrets), quel que soit `taux_ps`.
    taux_ps : float ou None, optionnel
        Taux de prélèvements sociaux PROPRE à ce placement (ex. 0.186 pour un
        PEA, 0.172 pour une assurance vie ou un PEL, 0.0 pour un livret).
        None = on utilise le taux par défaut du portefeuille (ps_global).
        Voir taux_ps_effectif().

    Scénarios (optionnel)
    ---------------------
    scenarios : dict {nom: taux_moyen} ou None
        Plusieurs hypothèses de rendement moyen pour ce placement, par exemple
        {"pessimiste": 0.015, "central": 0.035, "optimiste": 0.055}.
        Portefeuille.projeter_scenarios() relance alors toute la simulation une
        fois par scénario, en changeant UNIQUEMENT ce taux. Les placements qui
        n'ont pas de scénario du même nom gardent leur taux_moyen.
        Les scénarios répondent à une autre question que la bande
        "moyenne ± écart-type" : la bande dit "à µ donné, quelle dispersion
        due au hasard ?" ; les scénarios disent "et si µ lui-même était
        différent de ce que je suppose ?" (µ n'est jamais connu avec précision).
        Non combinable avec `poches` pour l'instant.

    Poches (optionnel)
    ------------------
    poches : list[Poche] ou None
        Découpage du placement en sous-supports (voir la classe Poche). None
        = placement simple (comportement historique).
    correlation_poches : None, float ou matrice (nb_poches x nb_poches)
        Corrélation entre les rendements annuels des poches.
        None = poches indépendantes ; un nombre = même corrélation pour toutes
        les paires ; une matrice = corrélations paire par paire (symétrique,
        diagonale de 1). Attention : des poches indépendantes sous-estiment le
        risque réel, car actions et obligations bougent souvent ensemble.
        Avec des poches de loi Student, les krachs sont simultanés (voir
        simulation.tirer_rendements_poches) ; la corrélation est exacte entre
        deux poches de même loi, et un peu atténuée (~8 % pour nu = 5) entre
        une poche normale et une poche Student.
    rebalancement : "aucun" (défaut) ou "annuel"
        "aucun" : chaque poche évolue librement ; seuls les NOUVEAUX versements
        suivent la répartition cible (comportement d'une assurance vie sans
        arbitrage). "annuel" : en fin d'année, on rétablit les poids cibles.

    Plafond (optionnel)
    -------------------
    plafond : float ou None
        Plafond légal de VERSEMENTS CUMULÉS (capital initial inclus), en €.
        Une fois atteint, les versements sont refusés. Les intérêts/gains,
        eux, peuvent faire dépasser le plafond au solde (règle réelle des
        livrets, du PEL et du PEA). Chiffres 2026 : Livret A 22 950 €, LDDS
        12 000 €, LEP 10 000 €, PEL 61 200 €, PEA 150 000 €.
    debordement : str ou None
        Nom d'un autre placement du portefeuille qui reçoit l'excédent quand le
        plafond est atteint (ex. "LDDS" pour le Livret A). None = l'excédent
        n'est pas investi dans la simulation (il apparaît seulement dans
        rapport_plafonds()). Nécessite `plafond`.

    Attributs calculés
    -------------------
    historique : list[dict]
        Rempli par projeter_deterministe(). Une entrée par année :
        {"annee", "capital_nominal", "capital_reel", "gain_nominal",
         "gain_reel", "gain_nominal_deflate", "verse_reel", "temoin_capital_nominal",
         "temoin_capital_reel", "temoin_gain_reel"} (+
        "poches_capital_reel" s'il y a des poches). "gain_reel" est le gain en
        pouvoir d'achat (euros d'aujourd'hui, versements déflatés à leur date).
        Les clés "temoin_*" décrivent un compte à 0 % qui recevrait tous les
        versements programmés (voir simulation.py).
    resultats_mc : dict[str, numpy.ndarray] ou None
        Rempli par projeter_monte_carlo(). Clés "capital_nominal",
        "capital_reel", "gain_nominal", "gain_reel", "gain_nominal_deflate" et les
        trois clés "temoin_*", chacune un tableau de forme (n_simulations, n_annees).
    resultats_poches : dict[str, numpy.ndarray] ou None
        Capital réel de chaque poche, (n_simulations, n_annees), s'il y a des
        poches.
    excedent_deterministe : float
        Total des versements au-dessus du plafond (projection déterministe).
    excedent_mc : numpy.ndarray (n_simulations,) ou None
        Idem, scénario par scénario, en Monte-Carlo.
    """

    def __init__(self,
                 nom,
                 capital_initial,
                 versement_mensuel,
                 taux_moyen=None,
                 volatilite=0.0,
                 loi_rendement="normale",
                 parametres_loi=None,
                 versement_incertitude=0.0,
                 frais=0.0,
                 ps=True,
                 duree_blocage=0,
                 liquide=True,
                 couleur=None,
                 taux_ps=None,
                 scenarios=None,
                 poches=None,
                 correlation_poches=None,
                 rebalancement="aucun",
                 plafond=None,
                 debordement=None):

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
        self.taux_ps = taux_ps
        self.duree_blocage = duree_blocage
        self.liquide = liquide
        self.couleur = couleur

        self.scenarios = dict(scenarios) if scenarios else None
        self.poches = list(poches) if poches else None
        self.correlation_poches = correlation_poches
        self.rebalancement = rebalancement
        self.plafond = plafond
        self.debordement = debordement

        self._valider()

        # Résultats de projection (remplis par les méthodes projeter_*)
        self.historique = []       # projection déterministe (liste de dicts)
        self.resultats_mc = None   # projection Monte-Carlo (dict de tableaux numpy)
        self.resultats_poches = None
        self.excedent_deterministe = 0.0
        self.excedent_mc = None
        self.scenario_actif = None

    # -----------------------------------------------------------------
    def _valider(self):
        """Vérifie la cohérence des paramètres : on préfère une erreur claire
        à un paramètre silencieusement ignoré."""
        if self.rebalancement not in REBALANCEMENTS:
            raise ValueError(
                f"{self.nom} : rebalancement {self.rebalancement!r} inconnu "
                f"(attendu : {REBALANCEMENTS})."
            )
        if self.plafond is not None and self.plafond <= 0:
            raise ValueError(f"{self.nom} : le plafond doit être strictement positif.")
        if self.debordement is not None and self.plafond is None:
            raise ValueError(f"{self.nom} : 'debordement' n'a de sens que si 'plafond' est défini.")
        if self.taux_ps is not None and not (0.0 <= self.taux_ps < 1.0):
            raise ValueError(f"{self.nom} : taux_ps doit être une fraction entre 0 et 1 (ex. 0.186).")

        if self.poches is None:
            if self.taux_moyen is None:
                raise ValueError(f"{self.nom} : il faut un taux_moyen (ou des poches).")
            if self.correlation_poches is not None:
                raise ValueError(f"{self.nom} : correlation_poches n'a de sens qu'avec des poches.")
            return

        # --- Placement à poches ---
        if self.taux_moyen is not None:
            raise ValueError(
                f"{self.nom} : avec des poches, retire taux_moyen "
                f"(chaque poche a le sien)."
            )
        if self.volatilite != 0.0 or self.loi_rendement != "normale" or self.parametres_loi:
            raise ValueError(
                f"{self.nom} : avec des poches, volatilite / loi_rendement / "
                f"parametres_loi se règlent poche par poche."
            )
        if self.scenarios:
            raise ValueError(
                f"{self.nom} : les scénarios ne sont pas encore combinables avec "
                f"des poches."
            )
        noms = [p.nom for p in self.poches]
        if len(set(noms)) != len(noms):
            raise ValueError(f"{self.nom} : les noms de poches doivent être uniques.")
        for p in self.poches:
            if p.poids <= 0:
                raise ValueError(f"{self.nom}/{p.nom} : le poids doit être > 0.")
            if p.loi_rendement not in LOIS_POCHES:
                raise ValueError(
                    f"{self.nom}/{p.nom} : loi {p.loi_rendement!r} non gérée pour les "
                    f"poches (attendu : {LOIS_POCHES})."
                )
            if p.volatilite < 0:
                raise ValueError(f"{self.nom}/{p.nom} : la volatilité doit être >= 0.")
            if not (0.0 <= p.frais < 1.0):
                raise ValueError(f"{self.nom}/{p.nom} : frais doit être une fraction entre 0 et 1.")
        # Vérifie que la matrice de corrélation est valide (lève ValueError sinon)
        simulation.facteur_correlation(self.matrice_correlation())

    # -----------------------------------------------------------------
    # Accesseurs utilisés par le moteur
    # -----------------------------------------------------------------
    def taux_ps_effectif(self, ps_global):
        """
        Taux de prélèvements sociaux réellement appliqué à ce placement :
            - 0 si ps=False (interrupteur historique) ;
            - sinon self.taux_ps s'il est défini ;
            - sinon le taux par défaut du portefeuille, `ps_global`.
        """
        if not self.ps:
            return 0.0
        return self.taux_ps if self.taux_ps is not None else ps_global

    def poches_effectives(self):
        """
        Liste des poches utilisées par le moteur : les poches définies, ou, pour
        un placement simple, UNE poche équivalente de poids 1 (même taux,
        volatilité, loi), ce qui permet un moteur unique.
        """
        if self.poches is not None:
            return self.poches
        return [Poche(
            nom=self.nom,
            poids=1.0,
            taux_moyen=self.taux_moyen,
            volatilite=self.volatilite,
            loi_rendement=self.loi_rendement,
            parametres_loi=self.parametres_loi,
            frais=0.0,
        )]

    def poids_poches(self):
        """Poids normalisés (somme = 1) des poches effectives."""
        poches = self.poches_effectives()
        total = sum(p.poids for p in poches)
        return [p.poids / total for p in poches]

    def matrice_correlation(self):
        """Matrice de corrélation (nb_poches x nb_poches) entre les poches."""
        k = len(self.poches_effectives())
        c = self.correlation_poches
        if c is None:
            return np.eye(k)
        if np.isscalar(c):
            m = np.full((k, k), float(c))
            np.fill_diagonal(m, 1.0)
            return m
        m = np.array(c, dtype=float)
        if m.shape != (k, k):
            raise ValueError(
                f"{self.nom} : correlation_poches doit être de taille {k}x{k} "
                f"(une ligne/colonne par poche)."
            )
        return m

    def taux_net_equivalent(self):
        """
        Rendement annuel moyen net de frais, moyenné sur les poches selon leurs
        poids (avant prélèvements sociaux, hors effet de la volatilité et du
        plancher). Utile pour comparer à un taux unique : c'est ce que serait
        le "taux_moyen" (net) d'un placement simple équivalent.
        """
        total = 0.0
        for p, w in zip(self.poches_effectives(), self.poids_poches()):
            total += w * ((1 + p.taux_moyen) * (1 - self.frais) * (1 - p.frais) - 1)
        return total

    # -----------------------------------------------------------------
    def avec_scenario(self, nom_scenario):
        """
        Copie de ce placement dans laquelle taux_moyen est remplacé par celui du
        scénario demandé (si le placement définit ce scénario ; sinon le taux
        est inchangé). L'original n'est pas modifié. Utilisé par
        Portefeuille.projeter_scenarios().
        """
        clone = copy.copy(self)
        clone.historique = []
        clone.resultats_mc = None
        clone.resultats_poches = None
        clone.excedent_deterministe = 0.0
        clone.excedent_mc = None
        if self.scenarios and nom_scenario in self.scenarios:
            clone.taux_moyen = self.scenarios[nom_scenario]
        clone.scenarios = None
        clone.scenario_actif = nom_scenario
        return clone

    # -----------------------------------------------------------------
    def projeter_deterministe(self, annees, inflation, ps_global,
                               versements_effectifs=None):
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
            Taux de prélèvements sociaux par défaut (utilisé si le placement
            n'a pas son propre `taux_ps`).
        versements_effectifs : séquence de 12 * annees montants, optionnel
            Versements réellement acceptés après plafonds et débordements
            (fourni par Portefeuille). Si None : versement constant, avec le
            plafond du placement appliqué seul s'il en a un.

        Retour
        ------
        list[dict] : self.historique (également stocké sur l'instance).
        """
        if versements_effectifs is None and self.plafond is not None:
            acceptes, refuses = simulation.plafonner_seul(
                self, np.full((1, annees), float(self.versement_mensuel))
            )
            versements_effectifs = acceptes[0]
            self.excedent_deterministe = float(refuses.sum())

        self.historique = simulation.projeter_deterministe(
            self, annees, inflation, ps_global,
            versements_effectifs=versements_effectifs,
        )
        return self.historique

    # -----------------------------------------------------------------
    def tirer_aleas_mc(self, annees, n_simulations, rng):
        """Tire les aléas Monte-Carlo de ce placement (voir simulation.tirer_aleas_mc)."""
        return simulation.tirer_aleas_mc(self, annees, n_simulations, rng)

    def projeter_monte_carlo(self, annees, inflations_annuelles, ps_global,
                              n_simulations, rng=None, aleas=None,
                              versements_effectifs=None):
        """
        Projection stochastique (Monte-Carlo). Délègue le calcul à
        simulation.calculer_mc().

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
            Taux de prélèvements sociaux par défaut.
        n_simulations : int
            Nombre de scénarios simulés.
        rng : numpy.random.Generator, optionnel
            Générateur aléatoire (pour reproductibilité). Si None, un
            générateur par défaut est créé.
        aleas : dict, optionnel
            Aléas déjà tirés (simulation.tirer_aleas_mc). Utilisé par
            Portefeuille pour appliquer les plafonds entre placements.
        versements_effectifs : tableau (n_simulations, 12 * annees), optionnel
            Versements réellement acceptés après plafonds/débordements. Si
            None, versements tirés tels quels (avec plafond propre éventuel).

        Retour
        ------
        dict[str, numpy.ndarray] : self.resultats_mc (également stocké sur
        l'instance).
        """
        rng = rng if rng is not None else np.random.default_rng()
        if aleas is None:
            aleas = simulation.tirer_aleas_mc(self, annees, n_simulations, rng)

        if versements_effectifs is None and self.plafond is not None:
            versements_effectifs, refuses = simulation.plafonner_seul(
                self, aleas["versements"]
            )
            self.excedent_mc = refuses.sum(axis=1)

        self.resultats_mc, self.resultats_poches = simulation.calculer_mc(
            self, annees, aleas, inflations_annuelles, ps_global,
            versements_effectifs=versements_effectifs,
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
        """Gain en pouvoir d'achat en fin de projection déterministe (euros d'aujourd'hui)."""
        if not self.historique:
            raise ValueError(
                f"Aucune projection déterministe pour {self.nom}. "
                f"Appeler projeter_deterministe() d'abord."
            )
        return self.historique[-1]["gain_reel"]

    # -----------------------------------------------------------------
    def decrire(self, ps_global=None):
        """
        Description lisible du placement et de toutes ses hypothèses (texte).
        Pour un placement à poches, détaille chaque poche : poids, rendement,
        volatilité, frais, garantie, et la description saisie par l'utilisateur.

        ps_global : taux par défaut du portefeuille, pour afficher le taux de PS
        réellement appliqué (facultatif).
        """
        lignes = []
        lignes.append(
            f"{self.nom} — capital initial {self.capital_initial:.2f} €, "
            f"versement {self.versement_mensuel:.2f} €/mois"
            + (f" (± {self.versement_incertitude:g})" if self.versement_incertitude else "")
        )

        if not self.ps:
            ps_txt = "0 % (ps=False)"
        elif self.taux_ps is not None:
            ps_txt = f"{100 * self.taux_ps:.1f} % (propre à ce placement)"
        elif ps_global is not None:
            ps_txt = f"{100 * ps_global:.1f} % (défaut du portefeuille)"
        else:
            ps_txt = "défaut du portefeuille"
        lignes.append(f"  Prélèvements sociaux : {ps_txt}")

        if self.plafond is not None:
            suite = (f", excédent redirigé vers {self.debordement!r}"
                     if self.debordement else ", excédent non investi")
            lignes.append(f"  Plafond de versements : {self.plafond:.0f} €{suite}")

        if self.scenarios:
            txt = ", ".join(f"{n} {100 * t:.2f} %" for n, t in self.scenarios.items())
            lignes.append(f"  Scénarios de rendement brut : {txt}")

        if self.poches is None:
            lignes.append(
                f"  Rendement brut {100 * self.taux_moyen:.2f} %, volatilité "
                f"{100 * self.volatilite:.2f} % ({self.loi_rendement}), "
                f"frais {100 * self.frais:.2f} %"
            )
        else:
            lignes.append(
                f"  Frais de contrat communs : {100 * self.frais:.2f} % ; "
                f"rééquilibrage : {self.rebalancement} ; "
                f"rendement net moyen pondéré : {100 * self.taux_net_equivalent():.2f} %"
            )
            matrice = self.matrice_correlation()
            lignes.append("  Poches :")
            for p, w in zip(self.poches, self.poids_poches()):
                garantie = f", plancher {100 * p.plancher:.1f} %" if p.plancher is not None else ""
                lignes.append(
                    f"    - {p.nom} : {100 * w:.1f} % du placement | rendement brut "
                    f"{100 * p.taux_moyen:.2f} %, volatilité {100 * p.volatilite:.2f} % "
                    f"({p.loi_rendement}), frais {100 * p.frais:.2f} %{garantie}"
                )
                if p.description:
                    lignes.append(f"        {p.description}")
            if len(self.poches) > 1 and not np.allclose(matrice, np.eye(len(self.poches))):
                lignes.append("  Corrélations entre poches :")
                for i in range(len(self.poches)):
                    for j in range(i + 1, len(self.poches)):
                        if matrice[i, j] != 0:
                            lignes.append(
                                f"    {self.poches[i].nom} / {self.poches[j].nom} : {matrice[i, j]:.2f}"
                            )
        return "\n".join(lignes)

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
