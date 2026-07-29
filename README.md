# Simulateur patrimonial

Simulateur Python de projection de portefeuille financier (PEA, PEL, Assurance Vie...),
avec deux approches complémentaires :

- une **projection déterministe** (hypothèses moyennes, une seule trajectoire) ;
- une **projection Monte-Carlo** (des milliers de scénarios aléatoires, pour estimer
  une distribution de résultats possibles et des indicateurs de risque : probabilité
  de passer sous un seuil de capital, écart-type, capital minimal observé...).

## Architecture

Le projet est volontairement découpé en 5 modules à responsabilité unique, pour
pouvoir faire évoluer chaque brique indépendamment des autres :

| Fichier | Rôle | Ce qu'on peut modifier sans toucher au reste |
|---|---|---|
| `placement.py` | Représente **un** support d'investissement (capital, versement, taux, volatilité, loi de rendement...) | Ajouter un attribut (liquidité, durée de blocage...) sans toucher au moteur de calcul |
| `simulation.py` | Moteur de calcul pur : projection déterministe, projection Monte-Carlo, tirage de lois de probabilité (Normale, Student, Log-normale) | Ajouter une nouvelle loi de probabilité, ou un nouveau type de projection (bootstrap historique, scénarios corrélés...) |
| `portefeuille.py` | Regroupe plusieurs `Placement`, calcule les vues agrégées (capital total, répartition, statistiques de risque) | Ajouter une nouvelle statistique agrégée sans toucher aux placements individuels |
| `graphiques.py` | Toutes les visualisations (courbes, histogramme empilé, bandes d'incertitude) | Ajouter un nouveau type de graphique sans toucher aux calculs |
| `main.py` | Le seul fichier à éditer pour lancer une simulation : définit les placements réels, l'horizon, le nombre de scénarios, les seuils de risque | — |

**Principe directeur** : les classes (`Placement`, `Portefeuille`) ne contiennent que
des *données* et délèguent tout calcul au moteur (`simulation.py`). Ça permet de faire
évoluer la façon dont on simule (nouvelle loi, nouveau type de projection) sans jamais
modifier les classes, et inversement d'enrichir les classes (nouveaux attributs,
nouvelles méthodes) sans toucher au moteur de calcul.

### Points d'extension déjà prévus

Certains attributs et méthodes existent déjà en tant que points d'ancrage pour des
fonctionnalités futures, sans nécessiter de refonte :

- `Placement.duree_blocage`, `Placement.liquide` → préparent la prise en compte de la
  liquidité et des retraits partiels (`Placement.retrait_partiel()`, actuellement un
  stub qui lève `NotImplementedError`) ;
- `Placement.convertir_rente_viagere()` → stub pour une future conversion en rente ;
- `simulation.py` documente aussi deux pistes pour de nouveaux types de projection :
  bootstrap sur des séquences historiques réelles, et scénarios avec rendements
  corrélés entre placements.

## Installation

Nécessite Python 3, `numpy` et `matplotlib` :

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

- `ANNEES`, `N_SIMULATIONS` : horizon et nombre de scénarios Monte-Carlo ;
- `INFLATION_MOYENNE`, `INFLATION_VOLATILITE` : hypothèses d'inflation ;
- pour chaque `Placement` : `capital_initial`, `versement_mensuel`,
  `versement_incertitude`, `taux_moyen`, `volatilite`, `loi_rendement`, `frais`, `ps` ;
- `SEUILS_CAPITAL`, `SEUILS_GAIN` : les seuils de risque à tester (probabilité de
  passer en dessous).

## Sorties

- un tableau texte (déterministe + statistiques de risque Monte-Carlo) ;
- 5 graphiques : évolution du capital et du gain (déterministe), évolution avec bande
  d'incertitude (Monte-Carlo), histogramme du patrimoine final décomposé par placement.
