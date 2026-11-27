# JOURNAL IA — Future Minds

## 1. Identification

| Champ | Information |
|---|---|
| Établissement | IIT Sfax |
| Formation | L3 GLSI |
| Matière | Machine Learning |
| Année universitaire | 2026-2027 |
| Équipe | Future Minds |
| Groupe | GLSI 4 |
| Sujet | 19 — Maintenance prédictive d'une machine |
| Jalons | Jalon 1, Jalon 2 et Jalon 3 |
| Outil IA utilisé | ChatGPT |
| Notebook Colab | [Notebook](https://colab.research.google.com/drive/1UzTjgeokJ2YEmHMQ_2B_ob0dxcWDZQ_p?usp=sharing) |
| Application Streamlit | [Application](https://future-minds-maintenance.streamlit.app/) |
| Dépôt GitHub | [Dépôt](https://github.com/kamounemna55-creator/Future-Minds-Predictive-Maintenance) |

### Membres de l'équipe

- Aycha Dammak
- Mahdi Chtourou
- Emna Kammoun
- Nour Imen Gaamouri
- Edam Belakhal

## 2. Journal des utilisations de l'intelligence artificielle

Les prompts présentés dans les tableaux suivants sont
des reformulations synthétiques des échanges avec ChatGPT.

Les dates et les auteurs individuels non confirmés
doivent être vérifiés par les membres de l'équipe.

### Jalon 1 — Exploration et préparation des données

| N° | Date | Membre | Jalon | Outil | Prompt résumé | Ce qui a été gardé | Vérification | Erreur ou correction |
|---|---|---|---|---|---|---|---|---|
| 1 | À confirmer | À confirmer | J1 | ChatGPT | Comment charger le dataset AI4I 2020 ? | Chargement UCI et pandas | 10 000 observations et 12 colonnes | Adaptation aux colonnes disponibles |
| 2 | À confirmer | À confirmer | J1 | ChatGPT | Comment analyser la variable cible ? | Effectifs, pourcentages et graphique | 339 pannes, soit 3,39 % | Aucune identifiée |
| 3 | À confirmer | À confirmer | J1 | ChatGPT | Quelles variables faut-il exclure ? | Exclusion des indicateurs de panne | Vérification des variables explicatives | Identifiants absents des données chargées |
| 4 | À confirmer | À confirmer | J1 | ChatGPT | Comment construire les variables physiques ? | Puissance et écart thermique | Vérification des formules | Ordre des opérations adapté |
| 5 | À confirmer | À confirmer | J1 | ChatGPT | Comment séparer Train et Test ? | Séparation stratifiée 80/20 | 8 000 observations Train et 2 000 Test | Aucun indice commun |
| 6 | À confirmer | À confirmer | J1 | ChatGPT | Comment préparer les données sans fuite ? | ColumnTransformer et Pipeline | Ajustement sur Train uniquement | Aucune identifiée |
| 7 | À confirmer | À confirmer | J1 | ChatGPT | Comment interpréter les graphiques ? | Interprétations des distributions et corrélations | Comparaison aux résultats Colab | Arrondis des taux de panne corrigés |
| 8 | À confirmer | À confirmer | J1 | ChatGPT | Comment rédiger la documentation du J1 ? | README et JOURNAL_IA | Comparaison avec les consignes | Documentation enrichie progressivement |

### Jalon 2 — Modélisation et optimisation

| N° | Date | Membre | Jalon | Outil | Prompt résumé | Ce qui a été gardé | Vérification | Erreur ou correction |
|---|---|---|---|---|---|---|---|---|
| 9 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment construire une référence naïve ? | DummyClassifier | Accuracy 96,60 %, Recall 0 % | Aucune identifiée |
| 10 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment construire les pipelines de classification ? | Régression logistique et arbre de décision | Entraînement sur Train | Aucune identifiée |
| 11 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment comparer les modèles ? | Fonction d'évaluation et tableau comparatif | Même Test et mêmes métriques | Référence naïve replacée en première ligne |
| 12 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment comparer les pannes détectées ? | Tableaux et graphiques des erreurs | 59 et 47 pannes détectées avant optimisation | Analyse recentrée sur le Recall |
| 13 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment effectuer une validation croisée ? | StratifiedKFold à cinq plis | Calcul des moyennes et écarts-types | Validation limitée à Train |
| 14 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment optimiser les modèles ? | GridSearchCV | Recall CV de l'arbre : 91,89 % | Limite du biais de sélection explicitée |
| 15 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment comparer les modèles optimisés ? | Tableau avant/après optimisation | 61 pannes détectées sur 68 | Compromis Recall/Precision explicité |
| 16 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Quelles variables influencent les prédictions ? | feature_importances_ | Tableau et graphique des importances | Distinction entre importance et causalité |
| 17 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment interpréter les règles de l'arbre ? | plot_tree et conversion des seuils | Vérification des unités physiques | Seuils standardisés convertis |
| 18 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment vérifier le surapprentissage et compléter la CV ? | Comparaison Train/Test et écarts-types | Écart de Recall réduit à 7,34 points | Ordre des cellules corrigé |
| 19 | 27/11/2026 | Emna, à confirmer | J2 | ChatGPT | Comment vérifier la conformité du Jalon 2 ? | Organisation et documentation | Comparaison avec les consignes | Répartition des responsabilités proposée |

### Jalon 3 — Évaluation et application

| N° | Date | Membre | Jalon | Outil | Prompt résumé | Ce qui a été gardé | Vérification | Erreur ou correction |
|---|---|---|---|---|---|---|---|---|
| 20 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment réaliser l'évaluation finale ? | Métriques et matrice de confusion | Recall 89,71 % et F1-score 52,14 % | Aucune identifiée |
| 21 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment comparer les résultats avec les modèles précédents ? | Tableau et graphique comparatifs | Résultats identiques au J2 | Aucun nouvel ajustement sur Test |
| 22 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment identifier les erreurs du modèle ? | Extraction des faux négatifs et faux positifs | 7 faux négatifs et 105 faux positifs | Aucune identifiée |
| 23 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment expliquer les erreurs à partir des variables physiques ? | Tableau des moyennes et boxplots | Comparaison des résultats Colab | Hypothèses distinguées des causes démontrées |
| 24 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment analyser les catégories peu représentées ? | Analyse des performances par type | Type H : cinq pannes réelles dans Test | Prudence liée au faible effectif |
| 25 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment sauvegarder le pipeline final ? | joblib.dump et joblib.load | Prédictions identiques après rechargement | Sauvegarde du pipeline complet |
| 26 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment préparer les dépendances de Streamlit ? | requirements.txt | Scikit-learn 1.6.1 | Versions des bibliothèques fixées |
| 27 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment développer une application de maintenance prédictive ? | Interface Streamlit et chargement du pipeline | Création de app.py | Score non calibré présenté avec précaution |
| 28 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment tester automatiquement l'application ? | Streamlit AppTest | Chargement et prédiction testés | FileNotFoundError corrigée, voir E4 |
| 29 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment supprimer l'avertissement Streamlit ? | Remplacement par width="stretch" | Nouvelle exécution du test réussie | Paramètre obsolète corrigé, voir E5 |
| 30 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment préparer les fichiers pour le déploiement ? | Archive ZIP et dépendances | Présence des trois fichiers vérifiée | Version de Streamlit fixée |
| 31 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment vérifier et nettoyer le notebook final ? | Comparaison avec les 15 étapes du professeur | Relecture des cellules et des résultats | Suppression des doublons et textes provisoires |
| 32 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment finaliser README et JOURNAL_IA ? | Documentation des trois jalons | Vérification de la structure demandée | Liens et contributions restant à confirmer |

### Finalisation et déploiement

| N° | Date | Membre | Jalon | Outil | Prompt résumé | Ce qui a été gardé | Vérification | Erreur ou correction |
|---|---|---|---|---|---|---|---|---|
| 33 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment choisir et analyser un notebook Kaggle populaire ? | Analyse comparative des méthodologies | Auteur, lien et 128 votes relevés lors de la consultation | Limites méthodologiques distinguées des résultats expérimentaux |
| 34 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment publier les fichiers du projet sur GitHub ? | Organisation du dépôt | Dépôt créé et fichiers publiés | Vérification de la structure |
| 35 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment déployer notre application Streamlit ? | Configuration du dépôt et du fichier app.py | Application accessible en ligne | Python 3.13 recommandé pour correspondre à Colab |
| 36 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment vérifier la prédiction en ligne ? | Scénario numérique de démonstration | Classe 0 et score estimé de 2,66 % affichés | Distinction entre score estimé et probabilité calibrée |
| 37 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment préparer les six diapositives selon le modèle du professeur ? | Structure, graphiques, résultats et notes orales | Présentation exportée en PDF | Version de six pages conservée pour le dépôt officiel |
| 38 | 27/11/2026 | Emna, à confirmer | J3 | ChatGPT | Comment finaliser le README et le JOURNAL_IA après le déploiement ? | Actualisation des liens et des checklists | Vérification automatique des fichiers générés | Éléments non confirmés maintenus en attente de validation |

## 3. Erreurs, limites et corrections des propositions de l'IA

### E1 — Ordre de préparation des données

Jalon : J1.

La création des caractéristiques physiques a été
réorganisée afin de respecter la consigne du professeur :
séparer les données avant leur préparation.

La création de variables déterministes avant le découpage
ne constitue pas automatiquement une fuite de données.

La correction concerne principalement l'ordre des
opérations demandé dans le projet.

Après correction :

- 8 000 observations d'entraînement.
- 2 000 observations de test.
- Huit variables explicatives après construction
  des caractéristiques physiques.

### E2 — Organisation du tableau comparatif

Jalon : J2.

Proposition initiale :

    resultats_modeles.set_index("Modèle").T

Le tableau transposé présentait les modèles en colonnes.

Or, le professeur exige que la référence naïve
apparaisse en première ligne du tableau.

Correction :

    display(resultats_modeles.set_index("Modèle"))

Résultat :

La référence naïve apparaît en première ligne,
sans modification des scores.

### E3 — Ordre d'exécution des cellules

Jalon : J2.

Une cellule calculant les écarts-types des modèles
optimisés était placée avant GridSearchCV.

Elle utilisait les variables grid_logistique et
grid_arbre avant leur définition.

Cet ordre pouvait provoquer une erreur NameError
dans une nouvelle session.

Correction :

- Exécuter GridSearchCV.
- Calculer les écarts-types.
- Interpréter les résultats.
- Afficher le graphique comparatif.

L'ordre des cellules a été corrigé.

Cet incident relève de l'intégration du code et
ne peut pas être attribué exclusivement à l'IA.

### E4 — Erreur réelle du test Streamlit

Jalon : J3.

Ligne du journal : 28.

#### Prompt initial

Comment tester automatiquement l'application Streamlit
dans Google Colab avant son déploiement ?

#### Proposition initiale de l'IA

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py")
    at.run(timeout=60)

#### Problème observé

L'exécution du code a produit une erreur :

    FileNotFoundError

Streamlit recherchait app.py à partir d'un emplacement
temporaire du noyau Python au lieu du chemin attendu.

La proposition initiale n'était donc pas adaptée
au comportement observé dans notre environnement Colab.

#### Détection

L'erreur a été détectée lors de l'exécution du test.

Une capture du message d'erreur a été conservée
dans les échanges avec ChatGPT.

#### Correction

    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    chemin_app = Path("app.py").resolve()

    assert chemin_app.is_file()

    at = AppTest.from_file(str(chemin_app))
    at.run(timeout=60)

Le chemin relatif a été remplacé par un chemin absolu.

Des vérifications supplémentaires ont été ajoutées
pour détecter les erreurs de chargement et de prédiction.

#### Résultats après correction

| Vérification | Avant correction | Après correction |
|---|---|---|
| Chargement de app.py | Échec | Réussi |
| Chargement du pipeline | Non vérifié | Réussi |
| Disponibilité du formulaire | Non vérifiée | Réussie |
| Exécution de la prédiction | Non exécutée | Réussie |
| Test fonctionnel | FileNotFoundError | Réussi |

Les résultats confirment l'efficacité de la correction
pour l'environnement et les paramètres testés.

Aucune modification du modèle entraîné n'a été nécessaire.

#### Preuves

- Capture du message FileNotFoundError.
- Code initial utilisant un chemin relatif.
- Code corrigé utilisant Path.resolve().
- Sortie du test fonctionnel réussi.

Les captures avant/après sont référencées dans la section « Preuves expérimentales et traçabilité ». Leur affichage sur GitHub reste à vérifier.

#### Leçon retenue

Un code proposé par l'intelligence artificielle
doit être testé dans son environnement réel.

Une réponse techniquement plausible peut nécessiter
une adaptation aux particularités de Google Colab.

### E5 — Paramètre Streamlit obsolète

Jalon : J3.

Ligne du journal : 29.

Proposition initiale :

    use_container_width=True

Le test fonctionnait, mais Streamlit affichait
un avertissement de dépréciation.

Correction :

    width="stretch"

Cette correction a été appliquée au bouton du
formulaire et à l'affichage du DataFrame.

Après modification, le test de l'application
a de nouveau réussi.

L'avertissement relatif à ce paramètre a disparu.

Cette correction améliore la compatibilité du code
avec la version de Streamlit utilisée.

### E6 — Correction des arrondis numériques

Lors de la relecture du Jalon 1, les taux de panne
par type de produit ont été recalculés directement
à partir du DataFrame.

Résultats vérifiés :

| Type | Taux arrondi correct |
|---|---:|
| L | 3,92 % |
| M | 2,77 % |
| H | 2,09 % |

L'interprétation a été actualisée pour correspondre
aux résultats numériques.

Cette correction ne modifie pas les données
ni les performances du modèle.

## 4. Sources externes et références

| N° | Source | Utilisation |
|---|---|---|
| S1 | https://archive.ics.uci.edu/dataset/601 | Dataset officiel AI4I 2020 |
| S2 | https://chatgpt.com/ | Assistance au code, aux interprétations et à la documentation |
| S3 | Consignes et supports du professeur | Organisation des trois jalons et des livrables |
| S4 | https://www.kaggle.com/code/zakikurdya/predictive-maintenance | Analyse critique d'un notebook public utilisant AI4I 2020 |

### Documentation technique de référence

- Scikit-learn : https://scikit-learn.org/stable/
- Streamlit : https://docs.streamlit.io/
- Joblib : https://joblib.readthedocs.io/

Ces liens constituent des références techniques
à consulter pour vérifier les fonctionnalités utilisées.

### Critique d'un notebook public

#### 1. Identification du notebook

| Information | Valeur |
|---|---|
| Titre | Predictive Maintenance |
| Auteur | Zaki Kurdya |
| Plateforme | Kaggle |
| Dataset | AI4I 2020 Predictive Maintenance |
| Nombre de votes | 128 |
| Nombre de consultations | 13 294 |
| Version | 2 sur 2 |
| Date de consultation | 27/11/2026 |

Lien du notebook :
https://www.kaggle.com/code/zakikurdya/predictive-maintenance

Preuve de popularité :
[Capture du notebook Kaggle](preuve_notebook_kaggle.png)

Les 128 votes sont visibles sur la capture jointe. Le nombre de consultations et la version ont été relevés lors de la consultation, mais ne sont pas visibles sur cette capture.

#### 2. Justification du choix

Ce notebook utilise le même dataset que notre projet
Future Minds : AI4I 2020 Predictive Maintenance.

Il propose une démarche comprenant l'exploration,
la préparation des données, la classification,
le clustering et une interface de prédiction.

Sa popularité et la diversité des traitements
proposés en font une référence pertinente
pour une analyse critique.

#### 3. Points forts

- Exploration approfondie des données.
- Visualisation des distributions et des corrélations.
- Suppression des identifiants UDI et Product ID.
- Construction d'une caractéristique liée à la puissance.
- Utilisation de plusieurs modèles de classification.
- Séparation stratifiée des données.
- Traitement du déséquilibre des classes avec SVMSMOTE.
- Comparaison des performances des modèles.
- Création d'une interface interactive avec Gradio.

#### 4. Analyse critique et limites méthodologiques

##### Limite 1 — Normalisation avant la séparation Train/Test

La démarche étudiée applique une normalisation
de type zscore avant la séparation Train/Test.

Lorsque les statistiques de normalisation sont
calculées sur l'ensemble du dataset, elles
intègrent des informations provenant des futures
observations de test.

Cette pratique constitue un risque de fuite
d'information et peut affecter la fiabilité
de l'évaluation.

Dans notre projet, la séparation Train/Test
est effectuée avant le prétraitement.

StandardScaler est intégré dans un pipeline
ajusté uniquement sur les données d'entraînement.

##### Limite 2 — Suppression des valeurs extrêmes

Le notebook utilise les méthodes IQR et
LocalOutlierFactor pour identifier et supprimer
des observations atypiques.

Dans un contexte de maintenance prédictive,
certaines valeurs extrêmes peuvent correspondre
à des situations de panne pertinentes.

Leur suppression peut donc modifier la distribution
des données et réduire la représentation de
certains profils de panne.

L'utilisation de la variable cible lors de
la détection des observations atypiques constitue
également un risque de biais de sélection.

Dans notre projet, les valeurs extrêmes sont
conservées en l'absence de preuve d'erreur
de mesure.

##### Limite 3 — Utilisation du rappel pondéré

Le notebook utilise notamment une mesure
du rappel pondérée par les effectifs des classes,
avec le paramètre average='weighted'.

Dans un problème de classification fortement
déséquilibré, cette mesure peut masquer
les difficultés de détection des pannes.

En classification binaire à étiquette unique,
le rappel pondéré est égal à l'accuracy.

Dans notre projet, le rappel de la classe 1,
correspondant aux pannes, constitue la
métrique principale.

Notre référence naïve démontre qu'une accuracy
de 96,60 % peut coexister avec un rappel
de la classe panne égal à 0 %.

##### Limite 4 — Reconstruction de la variable cible

La reconstruction de la variable Machine failure
à partir des indicateurs TWF, HDF, PWF, OSF et RNF
peut modifier certaines étiquettes originales.

Cette transformation doit être justifiée et
ses conséquences sur les observations doivent
être examinées.

Dans notre projet, la variable cible originale
Machine failure est conservée.

Les cinq indicateurs de panne sont exclus
des variables explicatives afin de prévenir
les fuites de données.

#### 5. Comparaison avec notre projet

| Critère | Notebook Kaggle | Future Minds |
|---|---|---|
| Dataset | AI4I 2020 | AI4I 2020 |
| Identifiants | Exclus | Non utilisés |
| Variable cible | Reconstruction | Variable originale conservée |
| Normalisation | Avant séparation | Après séparation |
| Valeurs extrêmes | Suppression | Conservation justifiée |
| Déséquilibre | SVMSMOTE | class_weight="balanced" |
| Métrique de rappel | Rappel pondéré | Rappel de la classe panne |
| Prétraitement | Transformations séparées | Pipeline scikit-learn |
| Application | Gradio | Streamlit |

Les deux projets adoptent des stratégies différentes
pour traiter le déséquilibre des classes.

Cette différence ne permet pas d'affirmer
automatiquement la supériorité d'une méthode
sur l'autre.

#### 6. Enseignements retenus

Cette analyse critique met en évidence
plusieurs bonnes pratiques :

- Séparer les données avant le prétraitement.
- Ajuster les transformations uniquement sur Train.
- Prévenir les fuites de données.
- Justifier la suppression des observations atypiques.
- Choisir une métrique adaptée à la classe minoritaire.
- Préserver la définition de la variable cible.
- Sauvegarder un pipeline reproductible.

Ces principes sont appliqués dans notre projet
Future Minds.

#### 7. Conclusion de la critique

Le notebook Predictive Maintenance de Zaki Kurdya
constitue une référence intéressante pour découvrir
plusieurs méthodes de Machine Learning appliquées
à la maintenance prédictive.

Cependant, sa popularité ne garantit pas
l'absence de limites méthodologiques.

Notre projet privilégie un prétraitement appris
uniquement sur les données d'entraînement,
une évaluation centrée sur la détection des pannes
et la sauvegarde d'un pipeline reproductible.

Les performances numériques des deux projets
ne peuvent pas être comparées directement,
car leurs jeux de test et leurs méthodes
de préparation sont différents.

Cette critique est méthodologique et ne prétend
pas démontrer expérimentalement la supériorité
de notre modèle.

Le notebook public n'a pas été réexécuté
intégralement.

#### 8. Vérification à partir du notebook original

L'analyse suivante repose sur l'inspection du fichier
predictive-maintenance (1).ipynb téléchargé depuis Kaggle.

Les numéros indiquent la position des cellules dans
le fichier, en comptant les cellules Markdown et
les cellules de code à partir de 1.

| Limite | Cellules | Élément vérifié |
|---|---|---|
| Reconstruction de la cible | 24 | Réinitialisation de Machine failure puis reconstruction à partir des cinq indicateurs |
| Suppression des valeurs extrêmes | 36 | Calcul des quartiles et suppression des observations atypiques |
| Détection des anomalies | 38 | LocalOutlierFactor appliqué au DataFrame complet |
| Normalisation | 42 | Normalisation zscore avant le découpage |
| Rappel pondéré | 82 | Utilisation du paramètre average='weighted' |
| Séparation Train/Test | 86 | Découpage réalisé après les transformations |
| Rééquilibrage | 88 | SVMSMOTE appliqué uniquement à Train |

##### Preuve A — Normalisation avant le découpage

La cellule 42 utilise la fonction zscore sur les
colonnes numériques du DataFrame complet.

La séparation Train/Test intervient seulement
à la cellule 86.

Les statistiques de normalisation peuvent donc
intégrer des informations du futur jeu de test.

Future Minds évite ce risque grâce à StandardScaler
intégré dans un pipeline ajusté uniquement sur Train.

##### Preuve B — Suppression des valeurs atypiques

Les cellules 36 et 38 utilisent respectivement
les méthodes IQR et LocalOutlierFactor.

La cellule 38 applique fit_predict au DataFrame
complet, qui contient encore Machine failure.

Cette démarche présente un risque de biais
de sélection et de fuite d'information.

Future Minds conserve les observations atypiques
en l'absence de preuve d'erreur de mesure.

##### Preuve C — Métrique principale

La cellule 82 utilise le rappel pondéré
avec average='weighted'.

Dans cette classification à étiquette unique,
le rappel pondéré est égal à l'accuracy.

Il peut donc masquer une mauvaise détection
de la classe minoritaire.

Future Minds utilise le rappel de la classe panne.

##### Preuve D — Reconstruction de la cible

La cellule 24 réinitialise Machine failure
et reconstruit cette variable à partir des
indicateurs TWF, HDF, PWF, OSF et RNF.

Cette opération peut modifier les étiquettes
originales et nécessite une justification.

Future Minds conserve la cible originale
et exclut les cinq indicateurs des entrées.

##### Bonne pratique identifiée

La cellule 88 applique SVMSMOTE uniquement
aux données d'entraînement, après le découpage.

Cette démarche respecte la séparation entre
les données d'entraînement et de test.

##### Conclusion de la vérification

Les références aux cellules ont été vérifiées
par inspection du notebook original.

Le notebook Kaggle n'a pas été réexécuté
intégralement et aucun nouveau score comparatif
n'est revendiqué.

Cette analyse confirme les limites méthodologiques
identifiées sans prétendre démontrer une
supériorité expérimentale de Future Minds.

## 5. Répartition du travail et usage responsable de l'IA

### Rotation des rôles

| Membre | Jalon 1 | Jalon 2 | Jalon 3 |
|---|---|---|---|
| Aycha Dammak | Analyste de données | Évaluatrice | Documentaliste |
| Mahdi Chtourou | Présentateur | Analyste de données | Modélisateur |
| Emna Kammoun | Modélisatrice | Présentatrice | Évaluatrice |
| Nour Imen Gaamouri | Documentaliste | Modélisatrice | Analyste de données |
| Edam Belakhal | Évaluateur | Documentaliste | Présentateur |

### Responsabilités attribuées au Jalon 2

| Membre | Responsabilité |
|---|---|
| Aycha Dammak | Référence naïve |
| Mahdi Chtourou | Pipelines et variables physiques |
| Nour Imen Gaamouri | Entraînement et optimisation |
| Emna Kammoun | Évaluation des modèles |
| Edam Belakhal | Comparaison et documentation |

### Responsabilités attribuées au Jalon 3

| Membre | Responsabilité |
|---|---|
| Emna Kammoun | Évaluation finale et matrice de confusion |
| Edam Belakhal | Comparaison finale des modèles |
| Nour Imen Gaamouri | Analyse approfondie des erreurs |
| Mahdi Chtourou | Sauvegarde et vérification du pipeline |
| Aycha Dammak | Application Streamlit |

Cette répartition correspond aux tâches attribuées
et ne constitue pas une preuve de leur réalisation
individuelle.

Chaque membre doit confirmer sa contribution réelle
au code et documenter ses propres usages de l'IA.

### Principes d'utilisation responsable

L'intelligence artificielle est utilisée comme
outil d'assistance et non comme substitut
à la compréhension du projet.

Les réponses sont vérifiées à partir :

- Des consignes du professeur.
- Des résultats obtenus dans Google Colab.
- Des tableaux et graphiques calculés.
- Des tests de fonctionnement.
- Des corrections réalisées après détection d'erreurs.

Les performances des modèles ne sont pas inventées.

Les importances des variables ne sont pas interprétées
comme des relations de causalité.

Les seuils appris par l'arbre ne sont pas considérés
comme des normes de sécurité industrielle.

Le jeu de test ne doit pas servir à sélectionner
de nouveaux hyperparamètres.

Le dataset technique ne contient pas de données
personnelles concernant des personnes.

## 6. Bilan de l'utilisation de l'IA

L'intelligence artificielle a facilité la compréhension des concepts de Machine Learning et la construction progressive du projet.
Elle a contribué à la préparation des données, à la modélisation, à l'évaluation et au développement de l'application Streamlit.
Les propositions ont été contrôlées en comparant les résultats obtenus avec les consignes et les sorties de Google Colab.
L'erreur FileNotFoundError rencontrée lors du test Streamlit a montré la nécessité de vérifier et de corriger les réponses générées.
L'utilisation de l'IA doit rester transparente, critique et accompagnée d'une participation réelle de chaque membre.

### Fichiers de preuve référencés

| Preuve | Nom du fichier |
|---|---|
| Popularité du notebook Kaggle | preuve_notebook_kaggle.png |
| Erreur Streamlit avant correction | preuve_erreur_streamlit.png |
| Test Streamlit après correction | preuve_correction_streamlit.png |
| Prédiction sur l'application déployée | preuve_prediction_streamlit.png |

Les fichiers doivent correspondre aux captures réelles
obtenues pendant le projet.

Leur présence et leur contenu doivent être vérifiés
avant le dépôt final.

### Preuves expérimentales et traçabilité

#### Preuve 1 — Popularité du notebook Kaggle

![Notebook Kaggle](preuve_notebook_kaggle.png)

La capture confirme les 128 votes du notebook
Predictive Maintenance.

#### Preuve 2 — Erreur avant correction

![Erreur Streamlit](preuve_erreur_streamlit.png)

Le test initial avec AppTest.from_file("app.py")
a produit une erreur FileNotFoundError.

#### Preuve 3 — Résultat après correction

![Correction Streamlit](preuve_correction_streamlit.png)

L'utilisation du chemin absolu avec Path.resolve()
a permis de charger l'application et son pipeline,
puis d'exécuter une prédiction avec succès.

Un avertissement non bloquant concernant
use_container_width restait visible à cette étape.

#### Preuve 4 — Validation du déploiement en ligne

![Prédiction Streamlit](preuve_prediction_streamlit.png)

L'application déployée affiche une absence de
panne prédite et un score estimé de 2,66 %.

Ce score n'est pas une probabilité calibrée.

## 7. Vérification avant le rendu

- [x] Usages de l'IA au Jalon 1 documentés.
- [x] Usages de l'IA au Jalon 2 documentés.
- [x] Usages de l'IA au Jalon 3 documentés.
- [x] Erreur concrète de l'IA identifiée.
- [x] Proposition initiale et correction présentées.
- [x] Résultats avant/après décrits.
- [x] Références principales indiquées.
- [x] Bilan synthétique rédigé.
- [x] Captures avant/après référencées dans le journal.
- [x] Analyse critique du notebook public rédigée.
- [x] Capture de popularité Kaggle référencée.
- [x] Cellules Kaggle critiquées identifiées et vérifiées.
- [ ] Dates et auteurs individuels confirmés.
- [ ] Au moins un usage réel de l'IA documenté par chaque membre.
- [ ] Contributions au code confirmées.
- [ ] Journal validé par l'équipe.
- [x] Liens Colab, Streamlit et GitHub renseignés.
- [ ] Accessibilité des liens et des captures vérifiée.


### Validation des deux scénarios Streamlit

Les deux scénarios ont été testés sur
l'application déployée le 27/11/2026.

| Paramètre | Scénario 1 | Scénario 2 |
|---|---|---|
| Type | L | L |
| Température de l'air | 300 K | 300 K |
| Température du processus | 310 K | 310 K |
| Vitesse de rotation | 1500 tr/min | 1350 tr/min |
| Couple mécanique | 40 Nm | 60 Nm |
| Usure de l'outil | 100 min | 230 min |
| Écart thermique | 10 K | 10 K |
| Puissance mécanique | 6283,19 W | 8482,30 W |
| Classe prédite | 0 | 1 |
| Score estimé | 2,66 % | 85,72 % |

Les deux classes de prédiction sont fonctionnelles.

Ces tests valident le fonctionnement du prototype,
mais ne constituent pas une validation industrielle.

Les scores affichés ne sont pas des probabilités
industrielles calibrées.
