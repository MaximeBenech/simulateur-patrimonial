# Simulateur patrimonial

Simulateur Python de projection de portefeuille financier (PEA, PEL, Assurance Vie, livrets...),
avec deux approches complémentaires :

- une **projection déterministe** (hypothèses moyennes, une seule trajectoire) ;
- une **projection Monte-Carlo** (des milliers de scénarios aléatoires, pour estimer
  une distribution de résultats possibles et des indicateurs de risque : probabilité
  de passer sous un seuil de capital, écart-type, capital minimal observé...).

Par-dessus, des **détails optionnels** que l'on active placement par placement (voir plus bas) :
prélèvements sociaux propres à chaque placement, scénarios de rendement, poches
(assurance vie en fonds euros / obligations / actions), plafonds de versement.

## Nouveautés du 10 décembre 2026 : le « compte à 0 % » comme témoin

**Ce qui est ajouté.** Une ligne de comparaison : que vaudrait tout l'argent programmé s'il était
simplement laissé sur un compte courant, sans aucun rendement ? Ce témoin reçoit le capital initial de
chaque placement et **tous les versements mensuels programmés, avant plafonds** (même si un plafond
refuserait une partie de l'argent dans le placement). Il ne subit ni frais ni prélèvements sociaux, et
ne perd que par l'inflation.

**Pourquoi.** Le gain en pouvoir d'achat d'un placement n'est lisible que par rapport à une référence :
« ne rien faire » n'est pas « garder son pouvoir d'achat », car l'inflation grignote déjà l'argent
dormant. L'écart entre la courbe des placements et le témoin mesure ce que les placements rapportent
réellement ; la valeur du témoin sur le graphe des gains est la perte due à l'inflation seule.

**Les formules** (F(t) = inflation cumulée jusqu'à t, K le capital initial, v_k les versements programmés
à la date t_k, tous en euros) :

    capital nominal du témoin  = K + somme_k v_k
    capital réel du témoin     = (K + somme_k v_k) / F(T)
    gain du témoin (pouvoir d'achat) = (K + somme_k v_k) / F(T)  -  ( K + somme_k v_k / F(t_k) )

Un placement à 0 % sans prélèvement ni frais retombe exactement sur ce témoin tant qu'aucun plafond
n'est atteint ; en Monte-Carlo, le témoin d'une simulation utilise les mêmes versements tirés et la
même inflation que les placements de cette simulation (comparaison sur le même argent).

**Où il apparaît.**

| Graphique | Rendu |
|---|---|
| Page 1, distribution du patrimoine final | ligne verticale pointillée grise, avec la part des scénarios qui finissent en dessous |
| Page 2, déterministe (capital et gain) | ligne pointillée grise et sa valeur finale |
| Page 2, Monte-Carlo (capital et gain) | moyenne du témoin en pointillés |
| Page 2, scénarios de rendement (capital et gain) | même ligne, étiquetée à droite (elle ne dépend pas du scénario) |
| Page 3, scénarios du PEA | témoin calculé sur les seuls versements du PEA |
| Console | ligne « Compte à 0 % » du tableau déterministe, moyenne Monte-Carlo et part des scénarios sous le témoin |

`comparer_capitaux`, `comparer_gains` et `tracer_deterministe` acceptent `avec_temoin=True` (un
pointillé de la couleur de chaque placement).

**Exemple (configuration de `main.py`, 8 ans).** Gain déterministe en pouvoir d'achat : environ
-14 000 € pour le témoin contre -335 € pour le portefeuille : laisser l'argent dormir perd environ
14 000 € de pouvoir d'achat, et les placements en récupèrent presque la totalité. En Monte-Carlo, le
portefeuille finit sous le témoin dans environ 13 % des scénarios.

**Ce qui est dans le code.** `simulation.py` : trois nouvelles clés par année (`temoin_capital_nominal`,
`temoin_capital_reel`, `temoin_gain_reel`) dans `historique` et dans les résultats Monte-Carlo ;
`portefeuille.py` : `temoin_capital_total()`, `temoin_gain_total()` et trois nouvelles entrées de
`statistiques_risque()` (`temoin_capital_moyen`, `temoin_gain_moyen`, `proba_sous_temoin`) ;
`graphiques.py` : tracé commun du témoin. **Aucun résultat existant n'est modifié** (sorties de
`main.py` identiques à la version précédente, aux lignes ajoutées près). Tests : T16a à T16i dans
`test_fonctionnalites.py`.

## Nouveautés du 26 novembre 2026

Cette version regroupe des ajouts, des corrections et une correction de fond sur le calcul
du gain. Les **capitaux sont strictement identiques à ceux de la version précédente** (vérifié
sur toute la configuration de départ, déterministe et Monte-Carlo) ; seuls les **gains**
changent, volontairement.

### Correction importante : le gain « réel » tient maintenant compte de l'inflation

**Le problème.** Depuis le script de départ, le gain réel était calculé ainsi :

    gain_réel = (capital_final - total_versé) / inflation_cumulée_finale

Seul le résultat final était divisé par l'inflation ; les euros versés, eux, étaient comptés
comme si tous avaient été versés au dernier moment. Conséquences : le signe du gain ne dépendait
jamais de l'inflation (un livret à 1,5 % avec 2 % d'inflation affichait un gain positif) et le
gain était **surestimé**, d'autant plus que les versements sont étalés dans le temps.

**Pourquoi c'est faux.** Un gain est une différence entre ce qu'on a et ce qu'on a mis. Pour que
la différence ait un sens, les deux termes doivent être exprimés en euros de la même date. Un
euro de l'année 8 n'achète pas ce qu'achète un euro d'aujourd'hui : l'inflation se cumule par
multiplication (à 2 % par an, un euro de l'année 8 vaut 0,85 € d'aujourd'hui). Le capital était
bien converti, pas les versements.

**La solution.** Capital et versements sont exprimés en euros d'aujourd'hui (date 0, inflation
cumulée `F(0) = 1`) :

    gain_réel(T) = capital_net(T) / F(T)  -  ( K + somme_k v_k / F(t_k) )

avec `K` le capital initial, `v_k` le versement du mois `k`, `F(t)` l'inflation cumulée jusqu'à
la date `t`, et `capital_net` = capital - prélèvements sociaux (les PS restent calculés sur le
gain **nominal**, comme dans la loi ; on déflate ensuite). Chaque versement mensuel est déflaté
à son mois, avec une interpolation géométrique de l'inflation à l'intérieur de l'année. Cela
s'applique aux deux projections :

- **déterministe** : inflation constante (`INFLATION_MOYENNE`), `F(t) = (1 + π)^t` ;
- **Monte-Carlo** : une trajectoire d'inflation aléatoire par simulation (partagée entre
  placements), `F(t)` = produit des inflations tirées, versements déflatés par simulation.

Sans inflation, le nouveau gain est identique à l'ancien. Un test vérifie, par exemple, que
1000 € placés à 0 % pendant 8 ans avec 2 % d'inflation donnent exactement `1000/1,02^8 - 1000`
= -147 € (l'ancienne formule donnait 0).

Le gain porte maintenant le nom de **« gain en pouvoir d'achat »** (titres des graphiques,
sorties console). La clé de données reste `gain_reel` (le code existant continue de fonctionner),
et l'ancienne définition reste disponible sous `gain_nominal_deflate` pour comparer. L'historique
déterministe expose aussi `verse_reel` (total versé en euros d'aujourd'hui).

**Impact sur la configuration de départ (8 ans, euros d'aujourd'hui, avant impôt sur le revenu).**

| Gain à 8 ans | Ancienne définition | Nouvelle définition |
|---|---:|---:|
| PEA (déterministe) | 8603 | 1417 |
| PEL | 4130 | -858 |
| Assurance vie | 1520 | -967 |
| LEP | 1864 | 399 |
| LDDS (10 € de capital) | 1 | 0 |
| Livret A | 1390 | -490 |
| **Total déterministe** | **17509** | **-499** |
| Moyenne Monte-Carlo | 16856 | -1260 |
| Percentile 10 / 90 (Monte-Carlo) | -7035 / 41513 | -25546 / 23697 |
| Minimum / maximum observés | -72280 / 272332 | -93921 / 255607 |
| Moyenne, scénario pessimiste / central / optimiste | 10328 / 16836 / 23822 | -7787 / -1280 / 5706 |

Lecture : avec ces hypothèses (rendements de 1,5 % à 3,5 %, inflation à 2 %), le portefeuille
dans son ensemble ne fait que préserver son pouvoir d'achat ; les placements dont le rendement net
est inférieur à l'inflation (PEL, assurance vie, Livret A) perdent. La probabilité que le gain en
pouvoir d'achat soit négatif après 8 ans est d'environ 55 %. Le capital réel, lui, est inchangé :
188342 € (déterministe), 190348 € (moyenne Monte-Carlo).

**Seuils de risque.** Les seuils de gain (`SEUILS_GAIN`) passent de `5000 ... 50000` à
`-20000, -10000, 0, 5000, 10000, 20000, 30000` : les gains peuvent être négatifs et les anciens
seuils n'avaient plus de sens (98 % des cas sous 50000 €). Le seuil 0 donne directement la
probabilité de perdre du pouvoir d'achat.

### Autres corrections

- **Prélèvements sociaux uniquement sur un gain positif.** Une moins-value n'est plus « réduite »
  par les PS (l'État ne rembourse pas les pertes), ce qui adoucissait artificiellement la queue
  de pertes des supports volatils.
- **Volatilité du PEA** : `0.015` corrigé en `0.15` dans `main.py` (probable faute de frappe ;
  réversible).
- **Taux de PS par défaut** : 18,6 % (PEA, taux 2026), 17,2 % pour le PEL et l'assurance vie,
  0 % pour les livrets, par placement via `taux_ps`.

### Ajouts

- **Prélèvements sociaux par placement** (`taux_ps`, `ps=False` pour exonérer).
- **Scénarios de rendement du PEA** : pessimiste / central / optimiste (1,5 % / 3,5 % / 5,5 %),
  avec les mêmes tirages aléatoires pour tous (comparaison à aléa constant), capital et gain.
- **Assurance vie par poches** (fonds euros, obligations, actions) : poids, rendement, volatilité,
  loi (normale ou Student), frais et plancher par poche ; corrélations entre poches ; chute
  simultanée possible pour les poches Student.
- **Plafonds de versement** (Livret A, LDDS, LEP, PEL, PEA) avec **débordement** optionnel vers un
  autre placement et rapport (`rapport_plafonds`).
- **Pages de graphiques** (voir « Sorties ») : résultat général, synthèse 2 x 3 (capital / gain en
  pouvoir d'achat, déterministe / Monte-Carlo / scénarios), annexes ; formats écran et A4 paysage,
  export PDF ; valeurs annuelles sur les gains, cadre « minimum / maximum après N ans ».
- **Mention « avant impôt sur le revenu »** dans les titres de graphiques, la console et le README.
- Plus de séparateur de milliers dans les affichages (`188342` et non `188,342`).

### Tests

Nouveau fichier `test_fonctionnalites.py` (lancer `python test_fonctionnalites.py` depuis le
dossier du projet) : une soixantaine de vérifications des nouveautés ci-dessus (PS par placement,
poches, corrélations, plafonds et débordements, scénarios, et la nouvelle définition du gain :
inflation nulle, cas analytique, déflation mensuelle, cohérence déterministe / Monte-Carlo, PS calculés
sur le gain nominal). Il se termine par `TOUS LES TESTS PASSENT` ou par la liste des échecs.

## Architecture

Le projet est volontairement découpé en 5 modules à responsabilité unique, pour
pouvoir faire évoluer chaque brique indépendamment des autres :

| Fichier | Rôle | Ce qu'on peut modifier sans toucher au reste |
|---|---|---|
| `placement.py` | Représente **un** support d'investissement (capital, versement, taux, volatilité, loi de rendement...) et, en option, ses poches (`Poche`), son plafond, ses scénarios | Ajouter un attribut (liquidité, durée de blocage...) sans toucher au moteur de calcul |
| `simulation.py` | Moteur de calcul pur : projection déterministe, projection Monte-Carlo, tirage de lois de probabilité (Normale, Student, Log-normale), rendements corrélés entre poches, plafonds | Ajouter une nouvelle loi de probabilité, ou un nouveau type de projection (bootstrap historique, scénarios corrélés...) |
| `portefeuille.py` | Regroupe plusieurs `Placement`, calcule les vues agrégées (capital total, répartition, statistiques de risque), orchestre les plafonds/débordements et les scénarios | Ajouter une nouvelle statistique agrégée sans toucher aux placements individuels |
| `graphiques.py` | Toutes les visualisations (pages de sous-graphiques, courbes, histogramme empilé, bandes d'incertitude, scénarios, composition par poche, export PDF) | Ajouter un nouveau type de graphique sans toucher aux calculs |
| `main.py` | Le seul fichier à éditer pour lancer une simulation : définit les placements réels, l'horizon, le nombre de scénarios, les seuils de risque | — |

**Principe directeur** : les classes (`Placement`, `Portefeuille`) ne contiennent que
des *données* et délèguent tout calcul au moteur (`simulation.py`). Ça permet de faire
évoluer la façon dont on simule (nouvelle loi, nouveau type de projection) sans jamais
modifier les classes, et inversement d'enrichir les classes (nouveaux attributs,
nouvelles méthodes) sans toucher au moteur de calcul.

**Il n'y a qu'une seule classe de placement.** Les raffinements (poches, plafond, scénarios,
taux de prélèvements propre) sont des paramètres *optionnels* de `Placement`, désactivés par
défaut : un livret les ignore, une assurance vie ou un PEA active ce dont il a besoin. En
interne, un placement sans poches est calculé comme un placement à une seule poche de poids 1 :
c'est le même moteur.

## Détails optionnels d'un placement

### Prélèvements sociaux par placement : `taux_ps`

Chaque placement peut porter son propre taux ; sinon il prend le taux par défaut du portefeuille
(`ps_global`, 18,6 %). `ps=False` force 0 % (raccourci historique).

| Placement | Taux (depuis le 1er janvier 2026) |
|---|---|
| PEA (gains retirés) | 18,6 % |
| Assurance vie, PEL | 17,2 % |
| Livret A, LDDS, LEP | 0 % |

Les prélèvements sociaux sont appliqués comme une ponction annuelle sur le gain cumulé **positif**
(une moins-value n'est pas réduite par les PS). L'impôt sur le revenu n'est pas modélisé (voir Limites).

### Scénarios de rendement : `scenarios`

```python
Placement(..., taux_moyen=0.035,
          scenarios={"pessimiste": 0.015, "central": 0.035, "optimiste": 0.055})
```

`pf.projeter_scenarios(ANNEES, N_SIMULATIONS, rng=...)` relance toute la simulation une fois
par scénario en ne changeant que ce taux, avec **le même hasard** dans chaque scénario (les écarts
viennent donc du rendement moyen, pas du bruit d'échantillonnage). Résultat : un portefeuille
complet par scénario dans `pf.resultats_scenarios`.

Pourquoi en plus de la bande « moyenne ± écart-type » ? La bande dit *à rendement moyen donné,
quelle dispersion due au hasard*. Les scénarios disent *et si le rendement moyen lui-même était
différent de mon hypothèse* : estimé sur quelques années, il est entaché d'une erreur de l'ordre
de σ/√T, souvent plus grande que ce qu'on voudrait trancher.

### Poches : `poches`, `correlation_poches`, `rebalancement`

Découpe un placement en sous-supports (ex. assurance vie : fonds euros / obligations / actions).
Chaque `Poche` a son poids (relatif, saisissable en %), son rendement, sa volatilité, sa loi
(`normale` ou `student`), ses frais, un éventuel `plancher` (garantie en capital : 0 % pour un fonds
euros) et une `description`. Le capital initial **et chaque versement** sont répartis selon les poids.

- `correlation_poches` : `None` (indépendantes), un nombre (même corrélation partout) ou une
  matrice. Des poches indépendantes sous-estiment le risque. Les poches Student ont des krachs
  *simultanés*.
- `rebalancement` : `"aucun"` (défaut, = assurance vie sans arbitrage : seuls les nouveaux
  versements suivent la répartition cible) ou `"annuel"` (poids cibles rétablis chaque fin d'année).
- `pf.placements[i].decrire()` affiche toutes les hypothèses, poche par poche.

Avec des poches, on ne renseigne pas `taux_moyen`, `volatilite`, `loi_rendement` (ils se règlent
poche par poche) ; le programme refuse les combinaisons ambiguës plutôt que d'ignorer un paramètre.

### Plafonds : `plafond`, `debordement`

```python
Placement("Livret A", ..., plafond=22_950, debordement="LDDS")
```

Le plafond porte sur les **versements cumulés** (capital initial inclus), pas sur le solde : les
intérêts peuvent le dépasser, comme dans la réalité. Une fois atteint, les versements sont refusés ;
si `debordement` désigne un autre placement, il reçoit l'excédent (en cascade possible : Livret A →
LDDS → PEA...), sinon l'excédent n'est pas investi dans la simulation. `pf.rapport_plafonds()`
indique si le plafond est atteint et pour quel montant.

Plafonds de versements (2026) : Livret A 22 950 €, LDDS 12 000 €, LEP 10 000 €, PEL 61 200 €,
PEA 150 000 € (225 000 € avec un PEA-PME).

## Points d'extension déjà prévus

Certains attributs et méthodes existent déjà en tant que points d'ancrage pour des
fonctionnalités futures, sans nécessiter de refonte :

- `Placement.duree_blocage`, `Placement.liquide` → préparent la prise en compte de la
  liquidité et des retraits partiels (`Placement.retrait_partiel()`, actuellement un
  stub qui lève `NotImplementedError`) ;
- `Placement.convertir_rente_viagere()` → stub pour une future conversion en rente ;
- `simulation.py` documente aussi des pistes pour de nouveaux types de projection :
  bootstrap sur des séquences historiques réelles, et rendements corrélés entre placements
  (les poches ont déjà une corrélation interne ; reste à la généraliser à tout le portefeuille).

## Installation

Nécessite Python 3.8+, `numpy` et `matplotlib` :

```bash
pip install numpy matplotlib
```

## Utilisation

### En local

```bash
python main.py
```

### Sur Google Colab

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/chemin/vers/le/dossier
%run main.py
```

## Personnaliser une simulation

Tout se règle dans `main.py` :

- `ANNEES`, `N_SIMULATIONS` : horizon et nombre de scénarios Monte-Carlo (compter ~2 Go de
  mémoire pour 30 ans × 32 000 scénarios avec plafonds) ;
- `INFLATION_MOYENNE`, `INFLATION_VOLATILITE` : hypothèses d'inflation ;
- `PS_*`, `PLAFOND_*` : taux de prélèvements sociaux et plafonds légaux (à revérifier chaque année) ;
- pour chaque `Placement` : `capital_initial`, `versement_mensuel`,
  `versement_incertitude`, `taux_moyen`, `volatilite`, `loi_rendement`, `frais`, `taux_ps`,
  et en option `scenarios`, `poches`, `plafond`, `debordement` ;
- `SEUILS_CAPITAL`, `SEUILS_GAIN` : les seuils de risque à tester (probabilité de
  passer en dessous).

## Sorties

- hypothèses de chaque placement, tableau déterministe (avec le taux de PS appliqué),
  statistiques de risque Monte-Carlo, état des plafonds, comparaison des scénarios ;
- 3 pages de graphiques (sous-graphiques, grandes figures à faire défiler), chacune avec la ligne
  pointillée grise « Compte à 0 % » là où la comparaison a un sens (voir plus haut) :
  - **page 1** (`page_repartition`) : résultat général, distribution du patrimoine final
    décomposée par placement (plage tronquée aux percentiles 0,1–99,9 %) ;
  - **page 2** (`page_synthese`) : 2 lignes (capital réel / gain en pouvoir d'achat) x 3 colonnes
    (déterministe empilé par placement avec total / Monte-Carlo avec bande 10–90 % /
    scénarios de rendement du portefeuille). Axe vertical partagé sur chaque ligne.
    `bande="ecart_type"` remplace les percentiles par moyenne ± 1 écart-type ;
    Sur la ligne des gains, les colonnes 1 et 2 portent la valeur de chaque année, et la
    colonne 3 les valeurs de certaines années par scénario (réglable avec
    `etiquettes_gains` et `etiquettes_scenarios_gains` de `page_synthese`). Le graphe Monte-Carlo des gains porte aussi un cadre
    « après N ans » : gain maximal, percentiles 90 et 10, moyenne, gain minimal (`resume_gains`).
    Le min et le max sont des cas extrêmes très rares, d'où un cadre plutôt qu'une courbe.
    Le graphe déterministe des gains empile les gains positifs au-dessus de zéro et les négatifs en
    dessous ; `echelle_commune_gains=False` lui donne sa propre échelle verticale (utile quand il est
    minuscule devant la dispersion Monte-Carlo) ;
  - **page 3** (`page_annexes`) : scénarios de capital du PEA, composition de l'assurance vie
    par poche, scénarios de gain du PEA (case en bas à droite laissée vide).
- `FORMAT_GRAPHIQUES` dans `main.py` : `"ecran"` (grandes figures, police 11) ou `"a4"`
  (paysage A4, police 7). `EXPORTER_RAPPORT_PDF = True` écrit `rapport_patrimoine.pdf`
  (3 pages A4 paysage) dans le dossier courant, via `graphiques.rapport_pdf(...)`.
- Les anciennes fonctions par placement (`tracer_deterministe`, `comparer_capitaux`,
  `comparer_gains`) restent disponibles, en commentaire dans `main.py`.

## Limites connues

- **Convention du gain en pouvoir d'achat** : référence = euros d'aujourd'hui ; capital initial à la
  date 0 ; versement mensuel en fin de mois, déflaté par interpolation géométrique de l'inflation de
  l'année. L'écart avec une convention annuelle est de l'ordre de 1 % des versements d'une année.
- Cash en attente d'investissement non-modélisé (compte espèces PEA par exemple)
- **Écart déterministe / Monte-Carlo sur les gains** : la moyenne Monte-Carlo du gain est plus basse que
  le déterministe (ex. PEA : 640 contre 1417). Les PS ne portent que sur les gains positifs (fonction
  concave du gain) : avec une forte dispersion, la moyenne des gains nets est inférieure au gain net du
  scénario moyen. Ce n'est pas une erreur de calcul.

- **Compte à 0 %** : témoin sans frais ni fiscalité, qui suppose que l'argent programmé est effectivement
  mis de côté chaque mois (en réalité, de l'argent dormant sur un compte peut aussi être dépensé).
  En Monte-Carlo, c'est la moyenne du témoin qui est tracée ; il varie peu, car seule l'inflation
  (commune à tous) et les versements tirés l'affectent.
- **Impôt sur le revenu non modélisé, volontairement** : il varie selon les revenus du foyer, l'année, la législation, le produit et les options choisies (ex. barème progressif ou PFU, case 2OP). Tous les résultats et graphiques sont donc *après prélèvements sociaux, avant impôt sur le revenu* (c'est aussi écrit dans les titres). Même remarque pour tout placement ajouté (ex. PER, dont la fiscalité est propre).
  Seuls les prélèvements sociaux sont modélisés. Le PEL ouvert
  depuis 2018 est soumis chaque année au PFU (12,8 % d'IR en plus des 17,2 % de PS) ; l'assurance
  vie a un régime d'IR propre (selon l'âge du contrat) ; le PEA est exonéré d'IR après 5 ans.
- Les prélèvements sociaux sont ponctionnés chaque année sur le gain cumulé (approximation
  prudente), pas au moment d'un retrait réel.
- Les versements aléatoires sont tirés selon une Normale **tronquée à 0** : quand
  `versement_incertitude` est grand devant `versement_mensuel`, la moyenne réellement simulée est
  supérieure à celle annoncée (ex. 289,58 ± 300 → ~316 en moyenne, soit +9 %).
- Les placements sont simulés indépendamment les uns des autres (la corrélation n'existe qu'entre
  les poches d'un même placement) : le risque du portefeuille total est sous-estimé si le PEA et la
  poche actions de l'assurance vie bougent ensemble.
- Les scénarios ne se combinent pas encore avec les poches.
- Les valeurs par défaut de `main.py` (rendements, volatilités, frais des poches) sont des
  hypothèses de départ, pas des mesures : à remplacer par celles du contrat réel (relevé annuel, documents d'information des fonds).
