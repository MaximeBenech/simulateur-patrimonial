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

Fonctionnalités optionnelles (toutes désactivées par défaut : un Placement
"simple" se calcule exactement comme avant)
-----------------------------------------------------------------------
    - POCHES : un placement peut être découpé en sous-supports (ex. fonds
      euros / obligations / actions pour une assurance vie), chacun avec son
      rendement, sa volatilité, ses frais, et des rendements CORRÉLÉS entre
      poches. Un placement simple est traité comme un placement à UNE seule
      poche de poids 1 : c'est le même code, il n'y a pas deux moteurs.
    - PLAFONDS : les versements s'arrêtent quand le plafond légal est atteint
      (Livret A, LDDS, LEP, PEL, PEA...). L'excédent peut être redirigé vers
      un autre placement ("débordement") ou simplement non investi.
    - PRÉLÈVEMENTS SOCIAUX PAR PLACEMENT : chaque placement porte son propre
      taux (voir Placement.taux_ps_effectif).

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
eux, restent bien spécifiques à chaque placement (via placement.taux_ps et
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
Précision : la ponction ne s'applique qu'à un gain POSITIF. Une moins-value
n'est pas "réduite" par les prélèvements sociaux (l'État ne rembourse pas les
pertes). Cela compte dès qu'on simule un support volatil : sinon la queue de
distribution des pertes serait artificiellement adoucie.

Remarque de conception (gain réel = gain en pouvoir d'achat)
-------------------------------------------------------------
Avant : "gain_reel" = gain nominal net divisé par l'inflation cumulée finale.
Le total versé n'était donc pas converti en euros d'une même date : tout se
passait comme si chaque versement avait été fait à la dernière minute. Résultat :
le signe du gain ne dépendait jamais de l'inflation (un livret à 1,5 % avec 2 %
d'inflation affichait un gain positif) et le gain était surestimé.

Maintenant : on exprime capital et versements en euros d'AUJOURD'HUI (date 0).
    gain_reel(T) = (capital_net(T)) / F(T)  -  ( K + somme_k v_k / F(t_k) )
où F(t) est l'inflation cumulée jusqu'à t, K le capital initial (F(0) = 1) et
capital_net = capital - prélèvements sociaux (calculés sur le gain NOMINAL,
comme dans la loi). Chaque versement mensuel est déflaté à son mois, avec une
interpolation géométrique de l'inflation à l'intérieur de l'année. Sans
inflation, gain_reel == gain_nominal. L'ancienne définition reste disponible
sous la clé "gain_nominal_deflate".

Remarque de conception (témoin « compte à 0 % »)
-------------------------------------------------
Pour juger ce que rapportent les placements, on calcule aussi un TÉMOIN : tout
l'argent programmé (capital initial + tous les versements mensuels demandés, AVANT
plafond) laissé sur un compte courant sans aucun rendement ni prélèvement. Clés
"temoin_capital_nominal" (le versé cumulé), "temoin_capital_reel" (divisé par
l'inflation cumulée) et "temoin_gain_reel" (capital réel du témoin moins les
versements déflatés à leur date : la perte de pouvoir d'achat due à la seule
inflation). Un placement à 0 % sans prélèvement retombe exactement sur ce témoin
tant qu'aucun plafond n'est atteint. En Monte-Carlo, le témoin d'une simulation
utilise les mêmes versements tirés que les placements de cette simulation.
"""

import numpy as np

MOIS_PAR_AN = 12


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
# POCHES : rendements corrélés entre sous-supports d'un même placement
# =======================================================================

def facteur_correlation(matrice):
    """
    Renvoie une matrice A telle que A @ A.T = matrice de corrélation.

    On passe par la décomposition en valeurs propres plutôt que par Cholesky,
    car elle accepte aussi les matrices "limites" (semi-définies positives
    mais singulières, par exemple deux poches parfaitement corrélées).
    Lève ValueError si la matrice n'est pas une vraie matrice de corrélation
    (symétrique, diagonale de 1, semi-définie positive).
    """
    m = np.asarray(matrice, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("La matrice de corrélation doit être carrée.")
    if not np.allclose(m, m.T, atol=1e-9):
        raise ValueError("La matrice de corrélation doit être symétrique.")
    if not np.allclose(np.diag(m), 1.0, atol=1e-9):
        raise ValueError("La diagonale de la matrice de corrélation doit valoir 1.")
    valeurs, vecteurs = np.linalg.eigh(m)
    if valeurs.min() < -1e-8:
        raise ValueError(
            "Cette matrice n'est pas une matrice de corrélation valide "
            "(elle n'est pas semi-définie positive : corrélations incohérentes "
            "entre elles)."
        )
    return vecteurs * np.sqrt(np.clip(valeurs, 0.0, None))


def tirer_rendements_poches(poches, facteur, taille, rng):
    """
    Tire les rendements annuels de TOUTES les poches d'un placement en une
    fois, avec une corrélation entre poches.

    Méthode
    -------
    1. On tire des gaussiennes standard indépendantes puis on les corrèle avec
       la matrice `facteur` (voir facteur_correlation) -> z, de corrélation
       voulue entre poches.
    2. Poche "normale"  : rendement = taux_moyen + volatilite * z.
       Poche "student"  : on divise z par sqrt(W / nu), avec W ~ khi-deux(nu)
       TIRÉ UNE SEULE FOIS par (simulation, année) et partagé par toutes les
       poches de même nu. Résultat : un Student multivarié. Conséquence
       voulue : les krachs sont SIMULTANÉS entre poches Student (un mauvais
       tirage de W grossit toutes les poches d'un coup), ce qui est plus
       réaliste que des queues épaisses indépendantes.
       Ensuite on remet à l'échelle pour que l'écart-type soit bien
       `volatilite` (même convention que tirer_valeurs).
    3. Une poche de volatilité 0 est constante (= taux_moyen).
    4. Si la poche a un `plancher`, le rendement tiré est borné par le bas
       (ex. fonds euros : capital garanti -> plancher 0).

    Seules les lois "normale" et "student" sont gérées pour les poches.

    Lecture de la corrélation demandée : c'est celle des gaussiennes z de
    l'étape 1. La corrélation réellement observée sur les rendements est :
        - exacte entre deux poches normales ;
        - exacte entre deux poches Student de même nombre de degrés de liberté ;
        - légèrement atténuée entre une poche normale et une poche Student
          (environ -8 % pour nu = 5 : 0,40 demandé -> 0,37 observé), parce que
          le facteur de queue épaisse W n'agit que sur la poche Student.

    Retour : tableau de forme (*taille, nb_poches).
    """
    nb = len(poches)
    g = rng.standard_normal(size=tuple(taille) + (nb,))
    z = g @ facteur.T
    resultat = np.empty_like(z)
    w_par_nu = {}

    for k, p in enumerate(poches):
        if p.volatilite == 0:
            resultat[..., k] = p.taux_moyen
        elif p.loi_rendement == "normale":
            resultat[..., k] = p.taux_moyen + p.volatilite * z[..., k]
        elif p.loi_rendement == "student":
            nu = p.parametres_loi.get("degres_liberte", 5)
            if nu not in w_par_nu:
                w_par_nu[nu] = rng.chisquare(nu, size=taille)
            t = z[..., k] / np.sqrt(w_par_nu[nu] / nu)
            variance_theorique = nu / (nu - 2) if nu > 2 else 1.0
            resultat[..., k] = p.taux_moyen + p.volatilite * t / np.sqrt(variance_theorique)
        else:
            raise ValueError(
                f"Poche {p.nom!r} : loi {p.loi_rendement!r} non gérée pour les "
                f"poches (attendu : 'normale' ou 'student')."
            )
        if p.plancher is not None:
            resultat[..., k] = np.maximum(resultat[..., k], p.plancher)

    return resultat


def tirer_aleas_mc(placement, annees, n_simulations, rng):
    """
    Tire tous les aléas d'un placement pour la projection Monte-Carlo :
    rendements annuels (par poche) et versements mensuels (par année).

    Cette étape est séparée du calcul du capital pour que Portefeuille puisse
    (1) tirer les aléas de tous les placements dans l'ordre de la liste (ce qui
    garantit que le flux de nombres aléatoires, donc les résultats à seed fixe,
    ne change pas d'une version à l'autre), puis (2) appliquer les plafonds et
    les débordements entre placements avant de calculer les capitaux.

    Retour : dict {"rendements": (n_sim, annees, nb_poches),
                   "versements": (n_sim, annees)}
    """
    taille = (n_simulations, annees)

    if placement.poches is None:
        # Placement simple : même tirage qu'auparavant (une "poche" unique).
        rendements = tirer_valeurs(
            placement.loi_rendement,
            placement.taux_moyen,
            placement.volatilite,
            taille,
            parametres=placement.parametres_loi,
            rng=rng,
        )[:, :, None]
    else:
        facteur = facteur_correlation(placement.matrice_correlation())
        rendements = tirer_rendements_poches(placement.poches, facteur, taille, rng)

    # Versements mensuels (supposés constants sur les 12 mois d'une même
    # année, mais variables d'une année/simulation à l'autre)
    versements = tirer_valeurs(
        "normale",
        placement.versement_mensuel,
        placement.versement_incertitude,
        taille,
        rng=rng,
    )
    versements = np.maximum(versements, 0.0)  # un versement ne peut pas être négatif

    return {"rendements": rendements, "versements": versements}


# =======================================================================
# PLAFONDS DE VERSEMENT
# =======================================================================

def appliquer_plafond(versements, capital_initial, plafond):
    """
    Applique un plafond de versements cumulés, MOIS PAR MOIS.

    Règle : le plafond porte sur la somme des versements (capital initial
    inclus), PAS sur le solde. C'est la règle légale du PEL, du PEA et des
    livrets ("hors capitalisation des intérêts") : les intérêts et les gains
    peuvent faire dépasser le plafond au solde, mais plus aucun versement
    n'est accepté une fois le plafond de versements atteint.

    Paramètres
    ----------
    versements : numpy.ndarray (n, M)
        Montants mensuels DEMANDÉS (M = 12 * annees).
    capital_initial : float
    plafond : float ou None
        None = pas de plafond (tout est accepté).

    Retour
    ------
    (acceptes, refuses) : deux tableaux (n, M), avec acceptes + refuses = versements.
    """
    if plafond is None:
        return versements, np.zeros_like(versements)

    n = versements.shape[0]
    capital_initial = float(capital_initial)
    # Si le capital initial dépasse déjà le plafond, plus rien n'est accepté.
    borne = max(float(plafond), capital_initial)

    cumul_demande = capital_initial + np.cumsum(versements, axis=1)
    cumul_accepte = np.minimum(cumul_demande, borne)
    precedent = np.concatenate(
        [np.full((n, 1), capital_initial), cumul_accepte[:, :-1]], axis=1
    )
    acceptes = np.minimum(cumul_accepte - precedent, versements)
    # Tant que le plafond n'est pas touché, on reprend le versement EXACT
    # (pas la différence de deux cumuls, qui introduirait des erreurs d'arrondi) :
    # un plafond jamais atteint ne change donc rien, au bit près.
    acceptes = np.where(cumul_demande <= borne, versements, acceptes)
    return acceptes, versements - acceptes


def plafonner_seul(placement, versements_annuels):
    """
    Plafond d'un placement pris isolément (sans débordement vers un autre
    placement : l'excédent est simplement non investi).

    versements_annuels : (n, annees), montant mensuel de chaque année.
    Retour : (acceptes, refuses), tableaux (n, 12 * annees).
    """
    demandes = np.repeat(versements_annuels, MOIS_PAR_AN, axis=1)
    return appliquer_plafond(demandes, placement.capital_initial, placement.plafond)


def repartir_versements(placements, versements_annuels, annees):
    """
    Applique les plafonds à l'ensemble d'un portefeuille et fait "déborder"
    l'excédent d'un placement plein vers le placement désigné par son attribut
    `debordement` (en cascade si besoin : Livret A -> LDDS -> PEA...).

    Les placements sont traités dans l'ordre des débordements (une source avant
    sa cible), de sorte que ce qu'une cible reçoit s'ajoute à ses propres
    versements AVANT qu'on lui applique son propre plafond.

    Paramètres
    ----------
    placements : list[Placement]
    versements_annuels : dict {nom: tableau (n, annees)}
        Montant mensuel demandé de chaque année, pour chaque placement
        (n = 1 pour la projection déterministe).
    annees : int

    Retour
    ------
    (effectifs, excedents) : deux dicts {nom: tableau (n, 12 * annees)}, qui ne
    contiennent que les placements "concernés" (ayant un plafond ou recevant un
    débordement). Pour les autres, le moteur utilise directement leurs
    versements annuels, sans rien changer.
        effectifs[nom] : versements réellement acceptés, mois par mois.
        excedents[nom] : ce qui a dépassé le plafond de ce placement
                         (redirigé vers `debordement`, ou perdu si None).
    """
    noms = [p.nom for p in placements]
    if len(set(noms)) != len(noms):
        raise ValueError("Les noms de placements doivent être uniques dans un portefeuille.")
    par_nom = dict(zip(noms, placements))

    for p in placements:
        if p.debordement is None:
            continue
        if p.plafond is None:
            raise ValueError(f"{p.nom} : 'debordement' n'a de sens que si 'plafond' est défini.")
        if p.debordement == p.nom:
            raise ValueError(f"{p.nom} : un placement ne peut pas déborder sur lui-même.")
        if p.debordement not in par_nom:
            raise ValueError(
                f"{p.nom} : le placement de débordement {p.debordement!r} "
                f"n'est pas dans le portefeuille."
            )

    cibles = {p.debordement for p in placements if p.debordement is not None}
    concernes = {p.nom for p in placements if p.plafond is not None} | cibles
    if not concernes:
        return {}, {}

    # Ordre de traitement : une source avant sa cible (tri topologique).
    sources_de = {nom: {q.nom for q in placements if q.debordement == nom} for nom in noms}
    ordre = []
    while len(ordre) < len(noms):
        prets = [nom for nom in noms
                 if nom not in ordre and not (sources_de[nom] - set(ordre))]
        if not prets:
            raise ValueError("Les débordements forment un cycle (A déborde sur B qui déborde sur A...).")
        ordre.extend(prets)

    effectifs, excedents, recu = {}, {}, {}
    for nom in ordre:
        if nom not in concernes:
            continue
        p = par_nom[nom]
        demande = np.repeat(versements_annuels[nom], MOIS_PAR_AN, axis=1)
        if nom in recu:
            demande = demande + recu[nom]
        acceptes, refuses = appliquer_plafond(demande, p.capital_initial, p.plafond)
        effectifs[nom] = acceptes
        excedents[nom] = refuses
        if p.debordement is not None:
            recu[p.debordement] = recu.get(p.debordement, 0.0) + refuses

    return effectifs, excedents


# =======================================================================
# PROJECTION DÉTERMINISTE
# =======================================================================

def projeter_deterministe(placement, annees, inflation, ps_global,
                           versements_effectifs=None):
    """
    Projette un placement sur `annees` années avec des hypothèses
    constantes (aucun aléa) : rendement = taux_moyen (de chaque poche s'il y
    en a), versement = placement.versement_mensuel, inflation constante.

    Reprend la logique du script de base fourni (compounding mensuel,
    ponction des prélèvements sociaux sur le gain, actualisation par
    l'inflation), généralisée à des placements à poches.

    Paramètres
    ----------
    placement : Placement
        Placement à projeter.
    annees : int
        Horizon de projection, en années.
    inflation : float
        Taux d'inflation annuel constant (ex: 0.02).
    ps_global : float
        Taux de prélèvements sociaux PAR DÉFAUT, utilisé si le placement n'a
        pas son propre taux (voir Placement.taux_ps_effectif).
    versements_effectifs : séquence de 12 * annees montants, optionnel
        Versements mensuels réellement acceptés (après plafond et
        débordements, calculés par Portefeuille). Si None : versement
        constant, et plafond du placement appliqué seul s'il en a un.

    Retour
    ------
    list[dict] : une entrée par année, avec les clés "annee",
    "capital_nominal", "capital_reel", "gain_nominal" (net de PS, en euros du
    moment), "gain_reel" (gain en pouvoir d'achat : capital net et versements
    en euros d'aujourd'hui, voir en-tête du fichier), "gain_nominal_deflate"
    (ancienne définition : gain nominal / inflation cumulée), "verse_reel" (total
    versé en euros d'aujourd'hui) et "poches_capital_reel" si le placement a des
    poches. Trois clés « témoin » décrivent un compte à 0 % qui recevrait tous les
    versements programmés (capital initial + versements mensuels, avant plafond) :
    "temoin_capital_nominal", "temoin_capital_reel" et "temoin_gain_reel" (gain en
    pouvoir d'achat du témoin : toujours <= 0 si l'inflation est positive).
    """
    poches = placement.poches_effectives()
    poids = placement.poids_poches()
    nb = len(poches)

    rendements_mensuels = []
    for pk in poches:
        taux = pk.taux_moyen if pk.plancher is None else max(pk.taux_moyen, pk.plancher)
        facteur_annuel = (1 + taux) * (1 - placement.frais) * (1 - pk.frais)
        rendements_mensuels.append(facteur_annuel ** (1 / 12) - 1)

    if versements_effectifs is None and placement.plafond is not None:
        acceptes, _ = plafonner_seul(
            placement, np.full((1, annees), float(placement.versement_mensuel))
        )
        versements_effectifs = acceptes[0]
    if versements_effectifs is not None:
        versements_effectifs = [float(x) for x in versements_effectifs]

    taux_ps = placement.taux_ps_effectif(ps_global)

    capitaux = [placement.capital_initial * w for w in poids]
    total_verse = placement.capital_initial
    verse_reel = float(placement.capital_initial)   # en euros d'aujourd'hui (F(0) = 1)
    # Témoin « compte à 0 % » : TOUS les versements programmés du placement (avant
    # plafond), laissés sans aucun rendement.
    verse_prevu = float(placement.capital_initial)
    verse_prevu_reel = float(placement.capital_initial)
    historique = []

    for annee in range(1, annees + 1):

        for mois in range(MOIS_PAR_AN):
            if versements_effectifs is None:
                v = placement.versement_mensuel
            else:
                v = versements_effectifs[(annee - 1) * MOIS_PAR_AN + mois]
            for k in range(nb):
                capitaux[k] = capitaux[k] * (1 + rendements_mensuels[k]) + v * poids[k]
            total_verse += v
            # versement en fin de mois, déflaté à son mois (inflation constante)
            verse_reel += v / (1 + inflation) ** (annee - 1 + (mois + 1) / MOIS_PAR_AN)
            # témoin : le versement programmé, même si le plafond le refuse
            verse_prevu += placement.versement_mensuel
            verse_prevu_reel += placement.versement_mensuel / (
                (1 + inflation) ** (annee - 1 + (mois + 1) / MOIS_PAR_AN))

        if placement.rebalancement == "annuel" and nb > 1:
            total = sum(capitaux)
            capitaux = [total * w for w in poids]

        capital = sum(capitaux)
        gain = capital - total_verse
        if gain > 0:
            gain *= (1 - taux_ps)

        facteur_inflation = (1 + inflation) ** annee

        entree = {
            "annee": annee,
            "capital_nominal": capital,
            "capital_reel": capital / facteur_inflation,
            "gain_nominal": gain,
            "gain_reel": (gain + total_verse) / facteur_inflation - verse_reel,
            "gain_nominal_deflate": gain / facteur_inflation,
            "verse_reel": verse_reel,
            "temoin_capital_nominal": verse_prevu,
            "temoin_capital_reel": verse_prevu / facteur_inflation,
            "temoin_gain_reel": verse_prevu / facteur_inflation - verse_prevu_reel,
        }
        if nb > 1:
            entree["poches_capital_reel"] = {
                pk.nom: c / facteur_inflation for pk, c in zip(poches, capitaux)
            }
        historique.append(entree)

    return historique


# =======================================================================
# PROJECTION MONTE-CARLO
# =======================================================================

def calculer_mc(placement, annees, aleas, inflations_annuelles, ps_global,
                versements_effectifs=None):
    """
    Calcule les trajectoires de capital d'un placement à partir d'aléas DÉJÀ
    tirés (voir tirer_aleas_mc). Vectorisé : toutes les simulations sont
    calculées en parallèle, une année à la fois, 12 mois par an.

    Pour chaque année de chaque scénario, chaque poche est composée
    mensuellement avec son propre rendement net de frais :
        facteur = (1 + rendement_poche) * (1 - frais_placement) * (1 - frais_poche)
    et reçoit sa part (poids) du versement mensuel. Si rebalancement="annuel",
    les poids cibles sont rétablis en fin d'année ; sinon (défaut) chaque poche
    évolue librement et seuls les nouveaux versements suivent la répartition
    cible — c'est ce qui se passe quand on ne fait pas d'arbitrage.

    Paramètres
    ----------
    placement : Placement
    annees : int
    aleas : dict issu de tirer_aleas_mc
    inflations_annuelles : numpy.ndarray (n_simulations, annees)
        Inflation ANNUELLE partagée entre placements (voir en-tête du fichier).
    ps_global : float
        Taux de prélèvements sociaux par défaut.
    versements_effectifs : tableau (n_simulations, 12 * annees), optionnel
        Versements mensuels réellement acceptés (après plafonds/débordements).
        Si None, on utilise les versements annuels de `aleas` tels quels.

    Retour
    ------
    (resultats, poches_reel)
        resultats   : dict avec "capital_nominal", "capital_reel",
                      "gain_nominal", "gain_reel" (en pouvoir d'achat, voir
                      en-tête), "gain_nominal_deflate" (ancienne définition),
                      et les trois clés « témoin » "temoin_capital_nominal",
                      "temoin_capital_reel", "temoin_gain_reel" (compte à 0 %
                      recevant tous les versements programmés, avant plafond),
                      chacun (n_simulations, annees).
        poches_reel : dict {nom_poche: capital réel (n_simulations, annees)}
                      si le placement a plusieurs poches, sinon None.
    """
    rendements = aleas["rendements"]
    n_simulations = rendements.shape[0]
    poches = placement.poches_effectives()
    nb = len(poches)

    poids = np.array(placement.poids_poches(), dtype=float)
    frais_poches = np.array([pk.frais for pk in poches], dtype=float)
    taux_ps = placement.taux_ps_effectif(ps_global)

    versements_annuels = aleas["versements"]

    # Facteur d'inflation cumulé, année par année, pour chaque simulation
    facteurs_inflation_cumules = np.cumprod(1 + inflations_annuelles, axis=1)

    capital = np.broadcast_to(float(placement.capital_initial) * poids, (n_simulations, nb)).copy()
    total_verse = np.full(n_simulations, float(placement.capital_initial))
    verse_reel = np.full(n_simulations, float(placement.capital_initial))  # euros d'aujourd'hui
    # Témoin « compte à 0 % » : tous les versements programmés (tirés), avant plafond
    verse_prevu = np.full(n_simulations, float(placement.capital_initial))
    verse_prevu_reel = np.full(n_simulations, float(placement.capital_initial))

    capital_nominal_hist = np.zeros((n_simulations, annees))
    capital_reel_hist = np.zeros((n_simulations, annees))
    gain_nominal_hist = np.zeros((n_simulations, annees))
    gain_reel_hist = np.zeros((n_simulations, annees))
    gain_deflate_hist = np.zeros((n_simulations, annees))
    temoin_nominal_hist = np.zeros((n_simulations, annees))
    temoin_reel_hist = np.zeros((n_simulations, annees))
    temoin_gain_hist = np.zeros((n_simulations, annees))
    poches_hist = ({pk.nom: np.zeros((n_simulations, annees)) for pk in poches}
                   if nb > 1 else None)

    for i in range(annees):
        # inflation cumulée au début de l'année et inflation de l'année (par simulation)
        f_debut = facteurs_inflation_cumules[:, i - 1] if i > 0 else np.ones(n_simulations)
        facteur_infl_annee = np.clip(1 + inflations_annuelles[:, i], 1e-6, None)

        facteur_annuel = (1 + rendements[:, i, :]) * (1 - placement.frais) \
            * (1 - frais_poches[None, :])
        # borne basse pour éviter un facteur négatif/nul (racine 1/12 non définie)
        facteur_annuel = np.clip(facteur_annuel, 1e-6, None)
        rendement_mensuel = facteur_annuel ** (1 / 12) - 1

        for mois in range(MOIS_PAR_AN):
            if versements_effectifs is None:
                v = versements_annuels[:, i]
            else:
                v = versements_effectifs[:, i * MOIS_PAR_AN + mois]
            capital = capital * (1 + rendement_mensuel) + v[:, None] * poids[None, :]
            total_verse = total_verse + v
            # versement en fin de mois, déflaté à son mois (interpolation géométrique)
            verse_reel = verse_reel + v / (f_debut * facteur_infl_annee ** ((mois + 1) / MOIS_PAR_AN))
            # témoin : le versement programmé de ce placement (hors débordement reçu
            # d'un autre placement, qui est déjà programmé chez lui), plafond ignoré
            v_prevu = versements_annuels[:, i]
            verse_prevu = verse_prevu + v_prevu
            verse_prevu_reel = verse_prevu_reel + v_prevu / (
                f_debut * facteur_infl_annee ** ((mois + 1) / MOIS_PAR_AN))

        if placement.rebalancement == "annuel" and nb > 1:
            capital = capital.sum(axis=1, keepdims=True) * poids[None, :]

        capital_total = capital.sum(axis=1)
        gain = capital_total - total_verse
        # PS uniquement sur un gain positif (voir en-tête du fichier)
        gain = np.where(gain > 0, gain * (1 - taux_ps), gain)

        f_inflation = facteurs_inflation_cumules[:, i]

        capital_nominal_hist[:, i] = capital_total
        capital_reel_hist[:, i] = capital_total / f_inflation
        gain_nominal_hist[:, i] = gain
        gain_reel_hist[:, i] = (gain + total_verse) / f_inflation - verse_reel
        gain_deflate_hist[:, i] = gain / f_inflation
        temoin_nominal_hist[:, i] = verse_prevu
        temoin_reel_hist[:, i] = verse_prevu / f_inflation
        temoin_gain_hist[:, i] = verse_prevu / f_inflation - verse_prevu_reel
        if poches_hist is not None:
            for k, pk in enumerate(poches):
                poches_hist[pk.nom][:, i] = capital[:, k] / f_inflation

    resultats = {
        "capital_nominal": capital_nominal_hist,
        "capital_reel": capital_reel_hist,
        "gain_nominal": gain_nominal_hist,
        "gain_reel": gain_reel_hist,
        "gain_nominal_deflate": gain_deflate_hist,
        "temoin_capital_nominal": temoin_nominal_hist,
        "temoin_capital_reel": temoin_reel_hist,
        "temoin_gain_reel": temoin_gain_hist,
    }
    return resultats, poches_hist


def projeter_monte_carlo(placement, annees, inflations_annuelles, ps_global,
                          n_simulations, rng=None):
    """
    Projette un placement ISOLÉ sur `annees` années via `n_simulations`
    scénarios aléatoires : tire les aléas (tirer_aleas_mc), applique le
    plafond du placement s'il en a un (sans débordement vers un autre
    placement), puis calcule les trajectoires (calculer_mc).

    Pour un portefeuille complet avec débordements entre placements, c'est
    Portefeuille.projeter_monte_carlo qui orchestre ces trois étapes.

    Retour
    ------
    dict[str, numpy.ndarray] avec les clés "capital_nominal",
    "capital_reel", "gain_nominal", "gain_reel", chacune un tableau de
    forme (n_simulations, annees).
    """
    rng = rng if rng is not None else np.random.default_rng()
    aleas = tirer_aleas_mc(placement, annees, n_simulations, rng)
    effectifs = None
    if placement.plafond is not None:
        effectifs, _ = plafonner_seul(placement, aleas["versements"])
    resultats, _ = calculer_mc(placement, annees, aleas, inflations_annuelles,
                               ps_global, versements_effectifs=effectifs)
    return resultats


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
#   - rendements corrélés ENTRE placements (ex: PEA et poche actions de
#     l'assurance vie, qui montent/baissent ensemble). Les poches ont déjà une
#     corrélation interne (tirer_rendements_poches) ; l'étendre à un facteur
#     de marché commun à tout le portefeuille serait l'étape suivante.
