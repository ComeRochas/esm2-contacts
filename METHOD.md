# Comment les expériences mesurent l’information structurelle

## Question et périmètre

Les cartes d’attention d’un ESM-2 gelé permettent-elles de reconnaître les contacts entre des résidus éloignés dans la séquence ? Lorsque le modèle grandit, le gain reste-t-il visible si la sonde n’a accès qu’aux 20 têtes d’une seule couche ?

L’expérience 1 reprend le principe du décodage de contacts de la figure 1A–D de Lin et al. La répartition par profondeur et le contrôle de dimension sont nos analyses supplémentaires. Nous n’entraînons ni ESM-2 ni un module de repliement. Il s’agit d’une reproduction partielle sur CATH, avec des checkpoints publics. Les résultats ne reproduisent pas les nombres de trRosetta, la stratification par profondeur évolutive ou la qualité de reconstruction atomique de l’article.

## Données et vérité terrain

Le script [data/prepare.py](data/prepare.py) lit les partitions déjà définies de CATH 4.2. Pour l’échantillon fourni, il conserve des séquences complètes de 80 à 256 acides aminés canoniques avec au moins 90 % de Cα connus. Il ordonne les candidats par le SHA-256 de `graine/partition/identifiant`, avec la graine 42, puis élimine les doublons de séquence et d’entrée PDB. Le test et la validation ont priorité pour qu’une augmentation de la taille du train laisse l’évaluation inchangée. Les 140 chaînes ne partagent aucune topologie CATH annotée entre partitions. Cela ne garantit pas une exclusion des séquences du préentraînement d’ESM-2.

Pour une chaîne de longueur $L$, chaque paire $i<j$ dont les deux coordonnées sont connues reçoit l’étiquette

$$
y_{ij} = \mathbf{1}\big[\lVert r_i-r_j\rVert_2 < 8\,\mathrm{Å}\big].
$$

Ici $r_i$ est la coordonnée du carbone Cα. Cette convention suit le supplément de Lin et al. Le notebook de démonstration du dépôt ESM utilise des Cβ reconstruits. Les résidus aux coordonnées manquantes restent dans la séquence, afin de préserver les positions et les écarts. Le modèle reçoit uniquement la séquence.

## P0 • Extraction et contrôle

Le tokenizer ajoute CLS et EOS. Chaque chaîne est encodée seule, sans padding, en FP32, avec `eval()`, `inference_mode()` et les attentions explicites. L’implémentation retire les deux jetons spéciaux avant d’effectuer les opérations suivantes, tête par tête, sur toute la matrice des résidus.

$$
S=A+A^\top, \qquad X_{ij}=S_{ij}-\frac{S_{i\cdot}S_{\cdot j}}{S_{\cdot\cdot}} .
$$

Le point désigne une somme sur l’indice correspondant. La symétrisation reproduit la symétrie du contact. L’APC corrige la tendance marginale de certains résidus à concentrer l’attention. **On filtre les paires après l’APC** afin de conserver les bonnes sommes marginales.

Le test de référence compare la carte obtenue en appliquant les coefficients fournis par Hugging Face à nos variables et celle produite par `predict_contacts`. La comparaison porte sur toute la carte d’une chaîne d’entraînement, avec une tolérance absolue et relative de 0,00002. Elle valide entre autres l’ordre couche puis tête des colonnes. Les deux expériences apprennent ensuite toutes leurs sondes à partir de zéro.

## P1 • Une sonde globale par modèle

Pour chaque paire, on concatène les $20N$ nombres corrigés, où $N$ désigne le nombre de couches. Cela donne 120, 240, 600 et 660 variables. Les 20 chaînes d’entraînement fournissent 297 944 paires avec $j-i\geq6$, dont 5 661 contacts. Le choix de 20 reprend le faible niveau de supervision de l’article. Les paires d’une chaîne sont dépendantes. Lin et al. indiquent qu’augmenter le nombre de structures d’entraînement ne leur apportait pas d’amélioration significative. Ce résultat porte sur leur échantillon de trRosetta. Nous ne l’avons pas retesté sur CATH.

Le score est $z_{ij}=b+w^\top x_{ij}$ et la probabilité est $\sigma(z_{ij})$. La régression logistique apprend à associer les scores élevés aux contacts. La pénalité L1 peut annuler une partie des coefficients. Pour rendre l’implémentation explicite, voici l’objectif de `liblinear` avec son biais synthétique de valeur 1.

$$
\min_{w,b} \lVert w\rVert_1 + |b| +
 C\sum_{ij}\big[\log(1+e^{z_{ij}})-y_{ij}z_{ij}\big].
$$

La valeur **C = 0,15** est fixée avant toute évaluation, identique pour les 85 sondes. Cette décision réserve la validation au choix de la couche et évite un réglage différent par taille. Dans scikit-learn, $C$ est l’inverse de la force de régularisation. Le supplément mentionne un paramètre $\lambda=0,15$. La valeur numérique ne garantit pas l’équivalence d’objectifs normalisés différemment. Il n’y a ni standardisation des colonnes, ni rééquilibrage des classes, ni sous-échantillonnage des négatifs. Une non-convergence interrompt l’entraînement. Les coefficients sont sauvegardés en FP32. La validation de la sonde globale est descriptive.

## P2 et P3 • Une sonde par couche

Le même entraînement est répété avec les 20 colonnes d’une seule couche, pour 6 + 12 + 30 + 33 = 81 sondes. La figure 2 affiche chaque P@L moyenne en fonction de $\ell/N$, pour $\ell$ compris entre 1 et $N$. Les coefficients de la sonde globale ne sont pas réutilisés pour ces sondes.

Deux sélections utilisent uniquement la P@L moyenne de validation, en privilégiant la couche la moins profonde en cas d’égalité.

- `selected` sert à la comparaison principale. Chaque modèle a six candidates aux rangs les plus proches de $kN/6$, avec $k=1,\ldots,6$. Un demi-entier est arrondi vers le haut. Ce choix donne la même dimension de sonde et le même nombre de candidates à tous les modèles.
- `best_val` laisse concourir toutes les couches. Ce contrôle répond à la question de la meilleure couche disponible mais offre davantage de candidates aux grands modèles.

La P@L de test de la dernière couche est aussi fournie séparément. Choisir la couche à partir du maximum observé sur le test introduirait un biais de sélection.

## Évaluation

1. Sur chaque chaîne de validation ou de test, garder le triangle supérieur, les deux Cα connus et $j-i\geq24$. On exige au moins $L$ paires éligibles.
2. Classer les paires par logit, ce qui donne le même ordre que la sigmoïde sans risque de saturation. Retenir les $L$ premières. Pour une égalité au seuil, utiliser le nombre espéré de vrais contacts après départage uniforme.
3. Calculer la fraction de vrais contacts dans les $L$ paires retenues. Une chaîne de 150 résidus avec 45 contacts corrects parmi ses 150 meilleurs scores a une P@L de 30 %.
4. Faire la moyenne à poids égal entre chaînes. La référence aléatoire exacte est la moyenne des fractions de contacts parmi les paires éligibles de chaque chaîne.
5. Pour les IC à 95 %, rééchantillonner 2 000 fois les identifiants de test avec remise. Utiliser les mêmes tirages pour chaque modèle et chaque couche. Pour les contrastes, prendre les quantiles 2,5 % et 97,5 % de la différence moyenne appariée. Le bootstrap secondaire tire des groupes entiers de chaînes partageant une topologie CATH, liens transitifs compris.

Les intervalles sont conditionnels aux 20 chaînes d’apprentissage et aux choix de validation. Ils ne mesurent pas la variabilité liée au réentraînement des sondes sur un autre échantillon. Les bandes par couche sont ponctuelles. Une sonde mesure l’accessibilité linéaire de l’information après APC. Elle n’établit ni la nécessité causale d’une couche, ni que tout le signal des états cachés a été capturé.

## Sources

- Lin et al., *Evolutionary-scale prediction of atomic-level protein structure with a language model*, [Science, 2023](https://doi.org/10.1126/science.ade2574), figure 1. [Prépublication et supplément A.2.1](https://www.biorxiv.org/content/10.1101/2022.07.20.500902v3.full.pdf).
- Zeming Lin, [thèse, p. 145 du PDF](https://cs.nyu.edu/media/publications/ZemingLin-phd.pdf#page=145), protocole de régression et justification des 20 chaînes.
- Rao et al., *Transformer protein language models are unsupervised structure learners*, [ICLR, 2021](https://openreview.net/forum?id=fylclEqgvgd), annexe A.7.
- [Code ESM pour la projection de contacts](https://github.com/Biohub/esm-archive/blob/main/esm/modules.py) et [exemple de calcul des métriques](https://github.com/Biohub/esm-archive/blob/main/examples/contact_prediction.ipynb).
- [Données CATH 4.2](https://huggingface.co/datasets/graph-transformers/CATH4.2), partitions et annotations issues des structures de la Protein Data Bank. Les identifiants sont fournis dans [chains.csv](reference/chains.csv). Les poids et données sources gardent leurs conditions d’origine.
- [Transformers, ESM](https://huggingface.co/docs/transformers/en/model_doc/esm) et [LogisticRegression](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html). Versions, révisions et empreintes des fichiers dans [sources.json](data/sources.json) et [config.json](reference/config.json).
