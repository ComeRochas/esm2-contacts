# Résultats de référence • 100 chaînes de test CATH 4.2

Exécution sur CPU avec les quatre checkpoints publics, la sélection incluse et 85 régressions logistiques L1. Toutes les valeurs rapportées ici proviennent des CSV de cette exécution. Le corpus, les chaînes et certaines durées de préentraînement peuvent différer de l’expérience de Lin et al.

## Taille du modèle

| ESM-2 | Toutes les couches, IC 95 % | Couche choisie en validation | Cette couche seule, IC 95 % | Gain de la combinaison |
|---|---:|---:|---:|---:|
| 8 M | 13,54 % [11,21 – 15,89] | 6 / 6 | 13,71 % [11,30 – 16,11] | −0,17 pt |
| 35 M | 22,14 % [19,25 – 24,97] | 12 / 12 | 20,87 % [18,17 – 23,48] | +1,27 pt |
| 150 M | 30,64 % [27,40 – 33,86] | 30 / 30 | 27,07 % [24,24 – 29,75] | +3,56 pts |
| 650 M | 38,50 % [34,98 – 42,22] | 33 / 33 | 33,47 % [30,67 – 36,30] | +5,03 pts |

La précision aléatoire attendue est de **1,87 %**. Les écarts sont calculés avant arrondi. En gardant 20 variables par sonde, la P@L augmente de **19,76 points** entre le 8 M et le 650 M. Avec toutes les têtes, elle augmente de **24,96 points**. Dans cette cohorte, le gain avec la taille persiste quand on fixe la dimension de la sonde.

![Précision en fonction de la taille du modèle](figure1_scaling.png)

[Télécharger la figure vectorielle](figure1_scaling.pdf) · [Données](scaling.csv) · [Différences appariées](paired_differences.csv)

## Profondeur

La validation choisit la dernière couche dans les quatre modèles. C’est le cas avec les six profondeurs comparables et avec toutes les couches candidates. La progression au sein d’un modèle est irrégulière. Par exemple, au 650 M la P@L passe de 24,43 % à la couche 27 à 18,68 % à la couche 29, puis atteint 33,47 % à la couche 33.

![Précision des régressions par profondeur relative](figure2_layers.png)

[Télécharger la figure vectorielle](figure2_layers.pdf) · [Profils des 81 couches](layers.csv)

## Interprétation et incertitude

- À 650 M, la sonde globale améliore la précision de 5,03 points sur le test. L’IC apparié à 95 % va de +3,95 à +6,08 points. Cela suggère que plusieurs cartes fournissent un signal complémentaire à celui de la dernière couche.
- Les chaînes ne se répartissent pas uniformément entre les topologies. Les groupes 3.40.30 et 3.10.450 comptent à eux deux 52 chaînes de test. Un second bootstrap rééchantillonne les 29 groupes définis par les liens de topologie. L’intervalle à 650 M s’élargit à [+1,72 – +7,39] points. À 35 M, cet intervalle inclut zéro. Tous les gains entre tailles adjacentes restent positifs aux bornes des IC pour les deux types de sonde.
- Le jeu de validation est différent du test. À 650 M, les scores de validation sont de 23,27 % pour toutes les couches et de 24,03 % pour la dernière seule. La supériorité de la combinaison varie donc selon l’échantillon. Les résultats décrivent les chaînes testées, avec les sondes ajustées sur les mêmes 20 chaînes d’entraînement.
- La mesure porte sur des coefficients appliqués à des cartes d’attention corrigées. Le modèle a appris sur des séquences. Seules les sondes reçoivent les étiquettes de contact. Ce protocole ne mesure ni la précision 3D d’ESMFold ni l’effet causal de la taille à budget d’apprentissage constant.

## Vérification sur 200 chaînes supplémentaires

Les 85 sondes ont été appliquées aux 200 chaînes suivantes du même tirage déterministe. Aucun coefficient ni choix de couche n’a changé. Ces chaînes supplémentaires sont distinctes des 100 premières et peuvent partager des topologies avec elles.

| Test | 150 M, couches 18 → 19 | 650 M, couches 27 → 29 | 650 M, toutes couches | 650 M, dernière couche |
|---|---:|---:|---:|---:|
| 100 initiales | 11,81 → 5,70 % | 24,43 → 18,68 % | 38,50 % | 33,47 % |
| 200 nouvelles | 11,98 → 5,69 % | 25,46 → 18,63 % | 38,16 % | 33,39 % |
| 300 réunies | 11,92 → 5,69 % | 25,12 → 18,65 % | 38,28 % | 33,41 % |

Le nombre de chaînes augmente et les creux persistent. Sur les 300 chaînes, le gain au 650 M atteint 4,86 points avant arrondi des deux précisions. L’intervalle à 95 % par chaîne va de +4,33 à +5,44 points. Par groupes de topologies, il va de +1,99 à +6,82 points. Les trois populations ont respectivement 29, 40 et 52 groupes.

[Profils par couche](extension/profiles.csv) · [Moyennes et écarts appariés](extension/summary.csv) · [Deux topologies les plus fréquentes](extension/groups.csv) · [Rapport](../rapport/esm2_report.pdf)

## Retrouver les données d’une figure

| Fichier | Contenu |
|---|---|
| [config.json](config.json) et [chains.csv](chains.csv) | Versions, graine, empreintes, seuils et chaînes par partition |
| [scaling.csv](scaling.csv) | P@L moyenne par taille et par sonde, validation et test. Les colonnes de scores vont de 0 à 1 |
| [layers.csv](layers.csv) | Profondeurs, scores, IC ponctuels et indicateurs de sélection |
| [paired_differences.csv](paired_differences.csv) | Chaque différence est calculée dans l’ordre indiqué. Multiplier les valeurs par 100 pour obtenir des points de pourcentage. Les colonnes `lo` et `hi` rééchantillonnent les chaînes. Les colonnes `topology_lo` et `topology_hi` rééchantillonnent les groupes |
| [timings.csv](timings.csv) | Temps par phase en secondes, pic du processus et erreur P0 |
| Sous-dossiers 8M, 35M, 150M, 650M | Précisions par chaîne dans `validation.csv` et `test.csv`, sélection parmi six profondeurs, diagnostics des sondes, poids `probes.npz` et vérification de fin de calcul |

Dans `scaling.csv`, `all` désigne la sonde globale, `selected` le choix parmi six profondeurs, `best_val` le choix parmi toutes les couches, `last` la dernière et `random` l’espérance sous classement aléatoire. La valeur de couche 0 désigne une ligne dont le score ne concerne pas une couche individuelle.

Pour le 650 M, le tableau des coefficients s’obtient ainsi depuis la racine du dépôt.

```python
import numpy as np

with np.load("reference/650M/probes.npz") as probes:
    weights = probes["all_w"].reshape(33, 20)
    last_layer_weights = probes["layer_33_w"]
    print(np.count_nonzero(weights), last_layer_weights.shape)
```

La commande `python run.py plot --out reference` recalcule les agrégats et les deux figures à partir des fichiers par chaîne.
