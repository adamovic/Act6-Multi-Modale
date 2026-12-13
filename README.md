# Classification de tâches avec Qwen2.5 et LoRA

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-ee4c2c) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-ffcc4d) ![PEFT](https://img.shields.io/badge/PEFT-LoRA-7357bd)

Projet académique d'adaptation supervisée de **Qwen/Qwen2.5-1.5B-Instruct** pour classer des descriptions de tâches en français et produire un objet JSON structuré.

**EMSI Casablanca · Intelligence Artificielle & Data · 5ᵉ année**  
**Module :** Intelligence Artificielle générative multimodale  
**Étudiant :** Adam ELMERABET · **Année :** 2026–2027

> **État du projet.** Le dépôt conserve trois notebooks et leurs sorties historiques. L'audit des données a été exécuté localement ; l'entraînement, le rechargement et la fusion n'ont pas été réexécutés dans cet environnement CPU. Les fichiers de poids ne sont pas fournis. Les résultats du tableau proviennent des sorties enregistrées dans le notebook principal et ne constituent pas une nouvelle mesure.

## Sommaire

1. [Présentation et problématique](#présentation-et-problématique)
2. [Architecture et technologies](#architecture-et-technologies)
3. [Démonstration visuelle](#démonstration-visuelle)
4. [Données](#données)
5. [Baseline et fine-tuning](#baseline-et-fine-tuning)
6. [Résultats et limites](#résultats-et-limites)
7. [Fusion et démonstration](#fusion-et-démonstration)
8. [Installation et utilisation](#installation-et-utilisation)
9. [Difficultés et perspectives](#difficultés-et-perspectives)

## Présentation et problématique

L'objectif est de transformer une description libre en trois attributs utiles à la gestion de tâches : `categorie`, `priorite` et `bloquant`. Le nom `categorie` sans accent est celui des données ; les valeurs autorisées sont définies dans le message système de chaque exemple.

```json
{"categorie": "bug", "priorite": "haute", "bloquant": true}
```

Ce module traite du texte. Il s'inscrit dans un module multimodal mais ne traite ni images ni audio dans son état actuel.

## Architecture et technologies

```mermaid
flowchart LR
    A[train.jsonl] --> B[SFT Trainer + LoRA]
    C[val.jsonl] --> D[Évaluation]
    E[Qwen2.5 1.5B Instruct] --> D
    E --> B
    B --> F[Adaptateur LoRA]
    F --> D
    F --> G[Fusion merge_and_unload]
    G --> H[Modèle fusionné]
```

| Fichier | Rôle |
|---|---|
| [finetune_classification.ipynb](finetune_classification.ipynb) | Notebook principal : baseline, SFT, évaluation, fusion et test. |
| [fine_tune_test.ipynb](fine_tune_test.ipynb) | Exploration d'une prédiction de classification. |
| [fine_tuning_v1.ipynb](fine_tuning_v1.ipynb) | Première expérimentation, comprenant des exemples juridiques ; ne pas confondre avec la classification. |
| [train.jsonl](train.jsonl), [val.jsonl](val.jsonl) | Données d'entraînement et de validation. |
| [src/audit_data.py](src/audit_data.py) | Contrôle de structure, doublons, fuite exacte et distributions. |
| [results/data_audit.json](results/data_audit.json) | Résultat de l'audit local. |

PyTorch exécute le modèle, Transformers charge le modèle et son tokenizer, Datasets lit les exemples, TRL réalise le SFT et PEFT implémente LoRA. Matplotlib représente les distributions et la loss. Le chat template du tokenizer formate les conversations. LoRA apprend des matrices de faible rang en gardant la plupart des poids gelés ; QLoRA ajoute une quantification du modèle de base, mais n'est pas configuré dans ce notebook.

## Démonstration visuelle

> **Périmètre vérifié.** Le projet ne comporte actuellement ni application web de classification, ni formulaire de saisie, ni sélecteur de modèle, ni tableau de bord. Son interface existante est un notebook Jupyter. Les captures ci-dessous montrent ce notebook réellement ouvert dans JupyterLab ; elles ne montrent pas une nouvelle exécution de l’entraînement ou des modèles. La résolution est celle fournie par le navigateur disponible.

### Figure 1 - Présentation du notebook dans JupyterLab

<img src="docs/screenshots/01_notebook_presentation.jpg" alt="Notebook de classification ouvert dans JupyterLab" width="800">

**Interface et objectif.** Le notebook principal présente la classification de tâches et les étapes du fine-tuning. L’utilisateur navigue entre les cellules de texte et de code pour suivre l’expérience. L’illustration visible appartient au notebook fourni. **Action réalisée :** ouverture locale de `finetune_classification.ipynb` dans JupyterLab. Cette capture documente la navigation, pas une prédiction en cours.

### Figure 2 - Configuration LoRA

<img src="docs/screenshots/02_configuration_lora.jpg" alt="Tableau des paramètres LoRA dans JupyterLab" width="800">

**Interface et objectif.** La section « Configuration LoRA » explique le rang, le facteur alpha, le dropout et les couches ciblées. **Action réalisée :** navigation vers la section 7 du notebook. La configuration affichée est `r=16`, `lora_alpha=32`, `lora_dropout=0.05` et `target_modules=all-linear` ; elle décrit l’expérience, sans prouver qu’un entraînement a été exécuté lors de cette visite.

### Scénarios enregistrés dans le notebook

Les exemples suivants sont des **sorties historiques enregistrées** dans les cellules du notebook, et non des tests relancés pour ce rapport. Les valeurs sont celles affichées par le modèle LoRA lors de cette exécution antérieure ; la validité JSON ne démontre pas à elle seule la qualité de la classification.

| Description | Réponse historique LoRA | Lecture |
|---|---|---|
| Corriger le bug d’affichage du panier sur iPhone | `{"categorie": "bug", "priorite": "basse", "bloquant": false}` | La catégorie correspond au problème signalé ; la priorité dépend du contexte métier. |
| Préparer la présentation pour le comité de direction de mardi | `{"categorie": "redaction", "priorite": "moyenne", "bloquant": false}` | L’interprétation comme travail de rédaction est plausible, sans indication d’un blocage. |
| Mettre à jour le certificat SSL qui expire ce soir | `{"categorie": "administratif", "priorite": "basse", "bloquant": true}` | Le caractère bloquant peut se comprendre, mais la catégorie et la faible priorité méritent une vérification humaine. |
| Quel temps fera-t-il demain à Casablanca ? | `{"categorie": "autre", "priorite": "basse", "bloquant": false}` | La catégorie `autre` convient à une demande hors sujet ; cela ne teste pas le traitement d’une entrée vide. |

Les scénarios d’urgence bloquante, de maintenance, d’amélioration et d’entrée invalide ne peuvent pas être testés à nouveau ici : les poids du modèle de base, l’adaptateur et le modèle fusionné ne sont pas disponibles localement, et les dépendances d’entraînement ne sont pas toutes installées. Il n’existe pas d’interface graphique de saisie ou de gestion d’erreur à capturer. Les prédictions historiques ci-dessus restent accessibles dans le notebook et ne doivent pas être présentées comme des mesures nouvellement produites.

## Données

Chaque ligne JSONL contient les rôles `system`, `user`, `assistant`. La réponse de l'assistant est elle-même une chaîne JSON. L'audit exécuté vérifie le schéma, les valeurs, les doublons par description normalisée et les descriptions identiques entre jeux.

| Contrôle | Entraînement | Validation |
|---|---:|---:|
| Lignes valides | 24 | 7 |
| Erreurs de structure ou de valeurs | 0 | 0 |
| Doublons exacts de descriptions normalisées | 0 | 0 |
| Descriptions communes entre les deux jeux | 0 | 0 |

L'absence de fuite exacte ne garantit pas l'absence de paraphrases. Les huit catégories sont présentes dans l'entraînement ; `reunion` est absente de la validation. Le champ `bloquant` est déséquilibré : 4 vrais sur 24 en entraînement et 1 sur 7 en validation.

![Distribution des catégories dans les deux jeux](results/figures/distribution_categories.png)

**Figure 3 — Distribution des catégories.** Graphique généré à partir des données locales par `src/audit_data.py` ; la faible taille de l'échantillon limite les conclusions.

## Baseline et fine-tuning

Le notebook principal utilise le même prompt et `do_sample=False`, avec 64 tokens générés au maximum, avant et après adaptation. Il compare les trois champs uniquement après `json.loads` ; une réponse invalide compte comme incorrecte. Sa mesure « JSON valide » accepte tout objet JSON, même s'il contient des champs supplémentaires : elle ne vérifie pas complètement le schéma demandé.

```mermaid
flowchart LR
    A[Conversations train] --> B[Prompt + réponse attendue]
    B --> C[SFT sur les réponses]
    D[Qwen gelé] --> E[Modules LoRA]
    C --> E
    E --> F[Adaptateur sauvegardé]
    F --> G[Rechargement PEFT]
```

| Paramètre du notebook principal | Valeur |
|---|---|
| Rang `r`, alpha, dropout | 16, 32, 0,05 |
| Modules cibles | `all-linear` |
| Learning rate et ordonnanceur | 2e-4, cosine, warmup 0,1 |
| Époques | 5 |
| Batch par appareil / accumulation | 4 / 2 |
| Longueur maximale / seed | 512 / 42 |
| Paramètres entraînables, sortie historique | 18 464 768 sur 1 562 179 072 (1,182 %) |

Le rang et les modules cibles déterminent la capacité et le coût ; l'accumulation augmente le batch effectif sans stocker toutes les activations simultanément. Ces réglages constituent une configuration expérimentale, pas une garantie pour un GPU donné. La validation sert aussi à choisir le meilleur checkpoint selon `eval_loss` : elle n'est donc pas un test final indépendant.

## Résultats et limites

Les valeurs ci-dessous sont transcrites des **sorties sauvegardées** de [finetune_classification.ipynb](finetune_classification.ipynb), sur sept exemples de validation, et arrondies par le notebook. Aucun nouveau modèle n'a été exécuté ici. Le notebook n'enregistre pas suffisamment d'informations pour vérifier indépendamment l'environnement ou l'intégrité de cette exécution passée.

| Métrique | Base | LoRA | Évolution (points) |
|---|---:|---:|---:|
| Accuracy catégorie | 14 % | 86 % | +72 |
| Accuracy priorité | 29 % | 71 % | +42 |
| Accuracy bloquant | 14 % | 71 % | +57 |
| Correspondance des trois champs | 0 % | 57 % | +57 |
| JSON analysable comme objet | 29 % | 100 % | +71 |
| Precision, recall, F1 par champ | non mesurés | non mesurés | — |
| Temps moyen d'inférence | non mesuré | non mesuré | — |

Les pourcentages arrondis reposent sur seulement sept observations : une seule représente environ 14 points. Une partie de l'écart provient de sorties de base contenant des clôtures Markdown, rejetées par `json.loads`. Les chiffres ne prouvent pas une généralisation hors de l'échantillon. Les matrices de confusion et graphiques comparatifs n'ont pas été produits par l'audit local ; ils restent à calculer à partir de prédictions enregistrées.

La loss de validation historique baisse de 0,1373 à l'époque 1 à 0,0455 à l'époque 3, puis atteint 0,0499 à l'époque 5. Le notebook retient le meilleur checkpoint, mais cette sélection sur sept exemples est fragile.

## Fusion et démonstration

Le notebook enregistre l'adaptateur et le tokenizer, recharge le modèle de base avec `PeftModel.from_pretrained`, puis appelle `merge_and_unload()` et sauvegarde le modèle fusionné. Les sorties historiques indiquent les mêmes scores arrondis pour LoRA et le modèle fusionné ; elles ne démontrent pas une égalité numérique complète des logits. Aucun adaptateur ni modèle fusionné n'est présent dans ce dépôt.

La dernière démonstration enregistrée classe « Planifier la revue de code de vendredi avec l'équipe » en `bug`, `moyenne`, `false`. C'est une erreur plausible de catégorie, qui montre que le modèle nécessite une validation humaine.

## Installation et utilisation

Un environnement Python 3.11 et un GPU compatible CUDA sont recommandés. Les dépendances du notebook sont installées par sa première cellule ; leurs versions ne sont pas verrouillées et leur compatibilité exacte doit être vérifiée au moment de l'exécution. Le téléchargement du modèle nécessite un accès à Hugging Face et suffisamment d'espace disque. Un GPU modeste peut nécessiter de réduire le batch, voire une stratégie de quantification à implémenter.

```bash
python -m venv .venv
# Linux/macOS : source .venv/bin/activate
# Windows PowerShell : .\.venv\Scripts\Activate.ps1
python -m pip install torch transformers datasets peft trl accelerate matplotlib jupyter
python src/audit_data.py
jupyter notebook finetune_classification.ipynb
```

Sur Colab, activer un GPU, téléverser les deux JSONL à la racine de la session et exécuter les cellules dans l'ordre. L'entraînement peut prendre du temps et consommer beaucoup de mémoire. Le notebook produit localement `checkpoints/`, `adaptateur/` et `modele_fusionne/` ; ils sont exclus de Git. Les tests de nouvelles descriptions se trouvent dans ses dernières cellules.

## Difficultés et perspectives

- Le poste d'audit dispose de Python 3.14 et de PyTorch CPU, sans CUDA ; `datasets`, `peft` et `trl` y sont absents. L'exécution complète n'a pas été possible dans ces conditions.
- Les sorties du notebook sont historiques. Les deux captures réalisées dans JupyterLab montrent la navigation et la configuration, pas une nouvelle exécution de l'entraînement.
- Prévoir un jeu de test indépendant plus grand, plus équilibré et représentatif ; mesurer precision, recall, F1 et latence, sauvegarder les prédictions et tracer les matrices de confusion.
- Renforcer la validation JSON : clés exactes, types et valeurs autorisées ; fixer les versions et tester une configuration GPU reproductible.
- L'adaptateur et le modèle fusionné doivent être régénérés par l'entraînement avant utilisation ; ne pas publier leurs poids volumineux dans Git.

## Compte rendu PDF

Le [compte rendu académique au format PDF](output/pdf/Compte_rendu_Fine_tuning_LoRA.pdf) présente la méthodologie, l'audit des données et les résultats historiques, avec leurs limites.
