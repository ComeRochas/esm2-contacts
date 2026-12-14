# ESM-2 • Taille du modèle, profondeur et prédiction de contacts

**Projet LLM, M2 IASD.** Deux expériences sur les cartes d’attention de quatre modèles ESM-2 gelés. L’expérience 1 reprend la méthode de lecture des contacts de Lin et al. L’expérience 2 mesure ce qu’une couche permet de prédire avec exactement 20 variables. Le dépôt inclut les 140 chaînes initiales, les régressions ajustées et les résultats sur les 100 chaînes de test puis sur 200 autres chaînes. Les poids ESM-2 sont téléchargés automatiquement au premier usage.

[Rapport PDF](rapport/esm2_report.pdf) · [LaTeX](rapport/esm2_report.tex) · [Slides](rapport/esm2_slides.pdf) · [Résultats et figures](reference/README.md) · [Méthode](METHOD.md) · [Notebook](notebooks/ESM2_colab.ipynb) · [Article](https://doi.org/10.1126/science.ade2574)

Sur le test initial, la précision à longue portée passe de **13,54 % à 38,50 %** entre 8 et 650 M de paramètres. À nombre de variables fixé, elle progresse de **13,71 % à 33,47 %**. Les profils irréguliers des couches se retrouvent sur les 200 chaînes supplémentaires.

## Lancement local

Cloner le dépôt et utiliser Python 3.10 à 3.12. Exemple vérifié avec Python 3.12 sous Linux pour une installation CPU dans un environnement virtuel.

```bash
git clone https://github.com/ComeRochas/esm2-contacts.git
cd esm2-contacts
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py check
python run.py run
```

Sous macOS, installer PyTorch avec `python -m pip install torch` à la place de la commande avec l’index CPU Linux. Sur un serveur CUDA, utiliser le PyTorch CUDA adapté au nœud, puis installer les dépendances. Pour retrouver les versions scientifiques de référence sur Linux avec Python 3.12, ajouter `-c constraints-cpu.txt` à l’installation de `requirements.txt`.

- `check` exécute P0 par défaut sur le 8 M. Le lancement complet répète le contrôle pour chaque taille.
- `run` exécute P0 à P3 avec les quatre modèles, un à la fois. Il choisit CUDA si disponible puis le CPU à défaut. Forcer le choix avec `--device cpu` ou `--device cuda`.
- Les résultats vont dans `runs/both/`. Relancer avec le même dossier reprend après le dernier modèle terminé. Les modèles déjà terminés dans ce dossier restent inclus dans les graphiques. Changer de dossier avec `--out runs/autre` pour repartir de zéro, changer les données ou le protocole.
- Les résultats fournis sont dans [reference/](reference/). Pour reconstruire leurs graphiques sans exécuter ESM-2, utiliser `python run.py plot --out reference`. Cette commande régénère les tables agrégées et les figures. Pour une consultation seule, ouvrir les PDF directement.
- Les quatre checkpoints occupent environ **3,37 Go** au total. Le cache est placé dans `.cache/esm2/` et peut être déplacé avec `--cache` ou `ESM2_CACHE`. Aucun compte Hugging Face ni jeton d’accès n’a été nécessaire pour ces quatre dépôts publics.

## Exécuter un sous-ensemble

| Objectif | Commande depuis la racine |
|---|---|
| P0, vérifier les quatre têtes livrées | `python run.py check --models 8M 35M 150M 650M` |
| P1, sondes globales uniquement | `python -m experiments.experiment_1.run` |
| P2, sondes par couche pour les deux plus grands | `python -m experiments.experiment_2.run --models 150M 650M` |
| P3, étendre les sondes par couche aux quatre tailles | `python -m experiments.experiment_2.run` |
| P0–P3 ensemble, comparaison globale et couche unique | `python run.py run` |
| Faire un essai complet et court | `python run.py run --models 8M --out runs/essai` |
| Refaire seulement les figures d’une exécution | `python run.py plot --out runs/both` |

Le lancement commun économise une passe sur les données. Les modes séparés écrivent dans `runs/global/` et `runs/layers/`. La figure comparant les sondes globales aux sondes locales est produite dans le mode commun. Les vérifications P0 entraînent deux passages supplémentaires sur une courte séquence par modèle.

## Choisir une machine

| Option | Ressources conseillées | Durée |
|---|---|---|
| CPU local ou serveur | 4 threads, 16 Go de RAM, environ 6 Go de disque libre en plus de l’environnement | 5 min 25 s mesurées pour les quatre tailles, hors téléchargement et tracé, sur AMD EPYC 9V74 |
| Colab | CPU ou une carte T4 de 16 Go si disponible. Viser au moins 12 Go de RAM hôte | Prévoir 10 à 20 min avec l’initialisation et les téléchargements. Estimation |
| Cluster | 1 GPU de 8 à 16 Go, 4 CPU, 16 Go de RAM hôte | Réservation prudente de 30 min. Aucun temps CUDA n’a été mesuré |

Le pic du processus CPU de référence était de **7,03 Gio**. Un deuxième lancement via les cellules du notebook sous IPython local a reproduit les 85 jeux de coefficients et les scores à l’identique en **5 min 50 s**, cache déjà rempli, contrôles et figures inclus. Les ajustements des sondes ont pris environ 78 s sur CPU. Un GPU accélère surtout l’extraction des cartes. Les mesures d’une nouvelle exécution sont écrites dans `timings.csv`. Le pic GPU y représente les allocations PyTorch, le pic RAM le maximum cumulé du processus. Les durées dépendent des longueurs, du matériel, des bibliothèques et du cache.

### Colab

Ouvrir [Google Colab](https://colab.research.google.com/), importer `notebooks/ESM2_colab.ipynb` et envoyer [l’archive du dépôt](https://github.com/ComeRochas/esm2-contacts/archive/refs/heads/main.zip) à la première cellule. Le notebook installe les dépendances, vérifie les poids, appelle les scripts, affiche les figures et propose un ZIP exportable. Régler `REFERENCE_ONLY = True` pour afficher les résultats du dépôt sans téléchargement de poids. Les cellules ont été testées sous IPython local. L’interface d’envoi et de téléchargement de fichiers propre à Colab reste à vérifier dans Colab.

### Cluster avec ou sans accès Internet

Depuis la racine du dépôt, dans l’environnement Python activé et sur une machine connectée, préparer le cache sur un volume accessible aux nœuds de calcul.

```bash
export ESM2_CACHE="$PWD/.cache/esm2"
python run.py prepare
python run.py check --offline --device cpu
```

Dans un terminal sur le nœud alloué, lancer `python run.py run --offline --device cuda`. Si le site utilise Slurm, le fichier [scripts/run.slurm](scripts/run.slurm) est un exemple générique. Renseigner le compte, la partition et la syntaxe GPU imposés par le site avant soumission depuis la racine avec `sbatch scripts/run.slurm`. Le script suppose que le Python de l’environnement activé reste accessible dans le job. Aucun identifiant de cluster n’est codé en dur.

## Données

Le dépôt contient [data/cath_140.json.gz](data/cath_140.json.gz), un extrait préparé de [CATH 4.2](https://huggingface.co/datasets/graph-transformers/CATH4.2/tree/main/cath42). Un lancement ordinaire ne télécharge pas le corpus. Le fichier contient les identifiants, les séquences, les topologies et les coordonnées Cα. Les partitions source ont été conservées.

Pour reproduire la sélection ou changer le nombre de chaînes, la première commande suivante télécharge les trois JSONL sources, environ 463 Mo. La seconde utilise le nouvel échantillon.

```bash
python -m data.prepare --train 20 --val 20 --test 100 --seed 42 --out runs/sample.json.gz
python run.py run --sample runs/sample.json.gz --out runs/rebuilt
```

Augmenter `--train` est possible. La sélection fixe d’abord le test et la validation. Le coût en RAM augmente avec le nombre de paires d’entraînement. Celles-ci sont toutes conservées pour les sondes du modèle en cours. Les protéines d’évaluation sont traitées successivement.

## Contrôle de la stabilité des profils

Après la première analyse, nous avons testé les 85 sondes déjà ajustées sur 200 nouvelles chaînes, sans changer l’entraînement ni la validation. Le [résumé](reference/extension/summary.csv) distingue le test initial de 100 chaînes, les 200 nouvelles chaînes et leur réunion. Le fichier [profiles.csv](reference/extension/profiles.csv) donne les résultats par couche. Multiplier les précisions par 100 pour lire des pourcentages et les écarts par 100 pour lire des points de pourcentage. Les [groupes](reference/extension/groups.csv) décrivent les deux topologies les plus fréquentes du test initial et les 48 autres chaînes.

Recalculer les tableaux avec les prédictions fournies ne demande aucun téléchargement.

```bash
python -m evaluation.robustness
```

Pour refaire les inférences des 200 chaînes supplémentaires, en réutilisant les poids des sondes de `reference/`, exécuter les commandes suivantes. La sélection vérifie que les 20 chaînes d’entraînement, les 20 chaînes de validation et les 100 premières chaînes de test restent identiques. Les 200 chaînes ajoutées peuvent partager des topologies avec les 100 premières.

```bash
python -m data.prepare --train 20 --val 20 --test 300 --seed 42 --out runs/extension.json.gz
python -m experiments.experiment_2.extend_test
python -m evaluation.robustness --extra runs/extension --out runs/recomputed
```

## Rapport

Le [rapport en anglais](rapport/esm2_report.pdf) fait six pages, couverture et références comprises. Le [fichier LaTeX autonome](rapport/esm2_report.tex) contient les données des deux figures vectorielles. Pour le compiler, utiliser pdfLaTeX avec une installation TeX Live comprenant TikZ, les polices Times (PSNFSS) et microtype. La seconde passe résout les renvois aux figures et aux tableaux.

```bash
cd rapport
pdflatex esm2_report.tex
pdflatex esm2_report.tex
```

La commande facultative `python rapport/actualiser.py`, lancée depuis la racine avec Python 3.10 ou plus récent, régénère les coordonnées des graphiques dans le source à partir des CSV de référence. Elle conserve le texte du rapport.

## Organisation

| Dossier | Responsabilité |
|---|---|
| [data](data/) | Sources et empreintes SHA-256, téléchargement, extraction CATH, masque des coordonnées, contacts |
| [models](models/) | Chargement local des poids HF, extraction des attentions, symétrisation, APC, ajustement L1 |
| [experiments/experiment_1](experiments/experiment_1/) | Sonde globale, scores et figure de scaling |
| [experiments/experiment_2](experiments/experiment_2/) | Sondes individuelles, sélection en validation et profils de profondeur |
| [experiments/pipeline.py](experiments/pipeline.py) | Exécution commune, phases d’entraînement, validation et test, sauvegarde des poids |
| [evaluation](evaluation/) | P@L, référence aléatoire, comparaisons appariées, intervalles et export |
| [reference](reference/) | Résultats réels fournis, coefficients, temps, figures et interprétation |
| [rapport](rapport/) | Rapport PDF, source LaTeX et génération des figures à partir des CSV |
| [tests](tests/) | Tests numériques et exécution des trois modes sur un petit ESM local |

## Tests

```bash
python -m pip install -r requirements-dev.txt
python run.py prepare --models 8M
python -m pytest -q
```

Les tests unitaires fonctionnent sans réseau. Le contrôle d’intégration sur le véritable 8 M est ignoré si le modèle n’est pas en cache. Les tests qui utilisent des poids aléatoires servent uniquement à valider le logiciel et ne contribuent à aucun résultat scientifique.

**Usage de l’IA.** Un assistant IA a aidé à concevoir le protocole, écrire, exécuter et tester le code, puis produire les figures et cette documentation. La section dédiée du rapport décrit ces contributions.
