# Future Minds — Sujet 19 : Maintenance prédictive d'une machine

**Machine Learning — L3 GLSI**  
**IIT Sfax — Année universitaire 2026-2027**

## 0. Identification et liens

- Équipe : Future Minds
- Sujet 19 : Maintenance prédictive d'une machine
- Groupe : GLSI 4
- Notebook Colab : [Accéder au notebook](https://colab.research.google.com/drive/1UzTjgeokJ2YEmHMQ_2B_ob0dxcWDZQ_p?usp=sharing)
- Application Streamlit : [Accéder à l'application](https://future-minds-maintenance.streamlit.app/)
- Dépôt GitHub : [Accéder au dépôt](https://github.com/kamounemna55-creator/Future-Minds-Predictive-Maintenance)
- Journal IA : [JOURNAL_IA.md](JOURNAL_IA.md)
- Présentation finale : [Consulter le PDF](https://github.com/kamounemna55-creator/Future-Minds-Predictive-Maintenance/blob/main/Future_Minds_Soutenance_Complete_Finale.pdf)

### Membres de l'équipe

- Aycha Dammak
- Mahdi Chtourou
- Emna Kammoun
- Nour Imen Gaamouri
- Edam Belakhal

## 1. Problème et cadrage

### Problématique

Les pannes imprévues des machines industrielles peuvent
entraîner des interruptions de production, des coûts
de maintenance et une diminution de la productivité.

Notre projet consiste à développer un modèle de Machine
Learning capable d'identifier les situations associées
à une panne à partir des caractéristiques physiques
et des conditions de fonctionnement d'une machine.

### Utilisateur cible

Responsable de maintenance industrielle.

### Décision à faciliter

Identifier les situations présentant un risque de panne
afin de prioriser les vérifications et les interventions
de maintenance.

### Type de tâche

Classification binaire supervisée.

### Variable cible

Machine failure :

- 0 : absence de panne.
- 1 : présence de panne.

### Variables exclues

Les variables TWF, HDF, PWF, OSF et RNF sont exclues
afin d'éviter la fuite de données, car elles renseignent
directement sur les types de panne.

Les identifiants UDI et Product ID ne sont pas utilisés.
Ils sont absents des données chargées depuis l'API UCI.

### Métrique principale

Le Recall de la classe 1 est retenu comme métrique
principale, car une panne non détectée peut entraîner
un arrêt imprévu de la production.

Les métriques complémentaires sont :

- Accuracy.
- Precision.
- F1-score.
- ROC-AUC.

### Référence naïve

La référence naïve prédit systématiquement
la classe majoritaire : absence de panne.

Elle obtient une accuracy de 96,60 %, mais un rappel nul.

### Risques identifiés

- Déséquilibre des classes.
- Fuite de données.
- Pannes non détectées.
- Fausses alertes.
- Surapprentissage.
- Généralisation limitée aux machines réelles.

## 2. Données — Jalon 1

### Source du dataset

AI4I 2020 Predictive Maintenance Dataset.

Source officielle :
https://archive.ics.uci.edu/dataset/601

Licence : Creative Commons Attribution 4.0 (CC BY 4.0).

Le dataset représente des conditions synthétiques
de fonctionnement de machines industrielles.

### Taille et composition

| Élément | Valeur |
|---|---:|
| Nombre d'observations | 10 000 |
| Nombre de colonnes chargées | 12 |
| Situations normales | 9 661 |
| Pannes | 339 |
| Taux de panne | 3,39 % |
| Valeurs manquantes | 0 |
| Doublons exacts | 0 |

La variable cible présente un déséquilibre important :
96,61 % de situations normales contre 3,39 % de pannes.

### Analyse exploratoire

L'exploration des données comprend :

- Les statistiques descriptives.
- La répartition de la variable cible.
- Les boxplots des caractéristiques physiques.
- La matrice de corrélation.
- L'analyse des taux de panne selon le type de produit.

Les graphiques sont accompagnés d'interprétations.

### Taux de panne selon le type de produit

| Type | Taux de panne |
|---|---:|
| L | 3,92 % |
| M | 2,77 % |
| H | 2,09 % |

Les fréquences de panne diffèrent selon le type de produit.
Cette observation justifie l'étude de la variable Type,
sans établir de relation de causalité.

### Préparation des données

| Colonnes | Traitement | Justification |
|---|---|---|
| Air temperature | Imputation médiane et standardisation | Préparation numérique |
| Process temperature | Imputation médiane et standardisation | Préparation numérique |
| Rotational speed | Imputation médiane et standardisation | Préparation numérique |
| Torque | Imputation médiane et standardisation | Préparation numérique |
| Tool wear | Imputation médiane et standardisation | Préparation numérique |
| Temperature difference | Imputation médiane et standardisation | Caractéristique thermique |
| Power | Imputation médiane et standardisation | Caractéristique mécanique |
| Type | Imputation par mode et OneHotEncoder | Encodage des catégories |
| TWF, HDF, PWF, OSF, RNF | Exclusion | Prévention des fuites de données |
| UDI, Product ID | Non utilisés | Identifiants |
| Machine failure | Séparation dans y | Variable cible |

Les valeurs extrêmes sont conservées en l'absence
de preuve d'erreur de mesure, car elles peuvent
contenir des informations pertinentes sur les pannes.

### Séparation Train/Test

La séparation est effectuée avant le prétraitement.

| Jeu | Observations | Pannes |
|---|---:|---:|
| Entraînement | 8 000 | 271 |
| Test | 2 000 | 68 |

Paramètres utilisés :

- test_size = 0.20.
- random_state = 42.
- Stratification selon la variable cible.

Aucun indice n'est commun aux deux jeux.

### Construction de caractéristiques physiques

Deux variables supplémentaires sont calculées :

Temperature difference (K) :

    Process temperature - Air temperature

Power (W) :

    Torque * Rotational speed * 2 * pi / 60

Ces variables enrichissent la représentation des
conditions thermiques et mécaniques de la machine.

### Pipeline de préparation

Le prétraitement repose sur :

- SimpleImputer.
- StandardScaler.
- OneHotEncoder.
- ColumnTransformer.

Le prétraitement est ajusté uniquement sur les
données d'entraînement.

Après construction des caractéristiques, huit variables
explicatives sont disponibles.

Après encodage et préparation, dix colonnes sont obtenues.

## 3. Résultats — Jalons 2 et 3

### Modèles étudiés

- DummyClassifier : référence naïve.
- Régression logistique.
- Arbre de décision.
- Régression logistique optimisée.
- Arbre de décision optimisé.

Le paramètre class_weight="balanced" est utilisé
pour la régression logistique et l'arbre de décision
afin de prendre en compte le déséquilibre des classes.

Les modèles sont intégrés dans des pipelines
comprenant le prétraitement et le classificateur.

### Validation croisée

Une validation croisée stratifiée à cinq plis
est réalisée uniquement sur les données d'entraînement.

Le Recall constitue le critère d'évaluation principal.

### Optimisation des hyperparamètres

GridSearchCV est utilisé pour sélectionner les
hyperparamètres maximisant le rappel moyen
en validation croisée.

### Tableau comparatif final

Tous les modèles sont évalués sur le même jeu de test.

| Modèle | Recall CV moyen ± écart-type | Accuracy Test | Precision Test | Recall Test | F1-score Test | ROC-AUC Test |
|---|---|---|---|---|---|---|
| Référence naïve | 0,00 % ± 0,00 pt | 96,60 % | 0,00 % | 0,00 % | 0,00 % | 50,00 % |
| Régression logistique | 82,31 % ± 4,80 pts | 85,85 % | 17,72 % | 86,76 % | 29,43 % | 93,40 % |
| Arbre de décision | 70,86 % ± 5,98 pts | 98,30 % | 78,33 % | 69,12 % | 73,44 % | 84,22 % |
| Régression logistique optimisée | 83,04 % ± 4,98 pts | 85,20 % | 17,05 % | 86,76 % | 28,50 % | 92,87 % |
| Arbre de décision optimisé | 91,89 % ± 2,47 pts | 94,40 % | 36,75 % | 89,71 % | 52,14 % | 92,93 % |

Les résultats de validation croisée après optimisation
proviennent de GridSearchCV. Ils peuvent être optimistes
en raison de la sélection des hyperparamètres.

### Modèle final retenu

Arbre de décision optimisé.

| Hyperparamètre | Valeur |
|---|---|
| max_depth | 5 |
| min_samples_leaf | 5 |
| min_samples_split | 2 |
| class_weight | balanced |
| random_state | 42 |

### Justification du choix

L'arbre de décision optimisé est retenu pour :

- Son rappel moyen de 91,89 % en validation croisée.
- Son écart-type de 2,47 points.
- Son rappel de 89,71 % sur le jeu de test.
- Sa capacité à détecter 61 pannes sur 68.
- Son interprétabilité.
- La réduction de l'écart de rappel entre Train et Test.

L'arbre initial présente une meilleure précision
et un meilleur F1-score.

Cependant, l'arbre optimisé répond davantage à notre
objectif prioritaire de détection des pannes.

La sélection des hyperparamètres repose sur la validation croisée de Train.

Ce choix implique un nombre plus important de fausses
alertes, ce qui constitue une limite opérationnelle.

### Importance des variables physiques

| Variable | Importance |
|---|---:|
| Vitesse de rotation | 34,17 % |
| Usure de l'outil | 26,45 % |
| Puissance mécanique | 24,64 % |
| Couple mécanique | 10,94 % |
| Écart de température | 3,52 % |

La vitesse de rotation, l'usure de l'outil et la
puissance mécanique représentent ensemble 85,26 %
de l'importance des variables.

Ces importances décrivent les décisions du modèle
et ne démontrent pas une relation de causalité.

### Règles apprises par l'arbre

Les premiers seuils physiques identifiés sont :

- Vitesse de rotation : 1 386,50 tr/min.
- Écart de température : 8,65 K.
- Usure de l'outil : 204,50 minutes.

Ces seuils sont appris à partir des données.
Ils ne constituent pas des normes de sécurité industrielle.

### Analyse du surapprentissage

| Modèle | Recall Train | Recall Test | Écart |
|---|---|---|---|
| Arbre initial | 100 % | 69,12 % | 30,88 points |
| Arbre optimisé | 97,05 % | 89,71 % | 7,34 points |

L'optimisation réduit l'écart de rappel entre
l'entraînement et le test.

Cette amélioration doit être considérée conjointement
avec la diminution de la précision et du F1-score.

### Évaluation finale — Jalon 3

#### Matrice de confusion

| Classe réelle / Classe prédite | Sans panne | Avec panne |
|---|---:|---:|
| Sans panne | 1 827 | 105 |
| Avec panne | 7 | 61 |

Sur les 2 000 observations du jeu de test :

- 1 827 vrais négatifs.
- 105 faux positifs.
- 7 faux négatifs.
- 61 vrais positifs.

Le modèle détecte 89,71 % des pannes réelles.

Sa précision de 36,75 % montre cependant qu'une
proportion importante des alertes est incorrecte.

### Effet de l'optimisation

| Résultat | Arbre initial | Arbre optimisé |
|---|---:|---:|
| Pannes détectées | 47 | 61 |
| Pannes non détectées | 21 | 7 |
| Fausses alertes | 13 | 105 |
| Situations normales bien classées | 1 919 | 1 827 |

L'optimisation permet de détecter 14 pannes
supplémentaires, au prix de 92 fausses alertes
supplémentaires.

### Sauvegarde du modèle

Le pipeline final est sauvegardé dans :

    model.joblib

Il contient le prétraitement et l'arbre de décision
entraîné.

Le rechargement du pipeline a été testé avec succès.

Les prédictions sont identiques et les scores estimés
sont conservés à la tolérance numérique près.

### Application Streamlit

L'application propose :

- La saisie des six caractéristiques initiales.
- Le calcul automatique de la puissance mécanique.
- Le calcul automatique de l'écart de température.
- Le chargement du pipeline sauvegardé.
- La prédiction de la classe.
- L'affichage du score estimé de panne.
- La présentation des performances et des limites.

Un test automatisé avec Streamlit AppTest a confirmé
le chargement du pipeline et l'exécution d'une
prédiction avec les paramètres testés.

La version de scikit-learn utilisée est 1.6.1.

Les dépendances sont enregistrées dans requirements.txt.

L'application a été déployée avec succès
sur Streamlit Community Cloud.

Lien public : https://future-minds-maintenance.streamlit.app/

Le fonctionnement de l'application déployée a été
vérifié avec un scénario de prédiction en ligne.

| Paramètre | Valeur testée |
|---|---:|
| Type de produit | L |
| Température de l'air | 300 K |
| Température du processus | 310 K |
| Vitesse de rotation | 1 500 tr/min |
| Couple mécanique | 40 Nm |
| Usure de l'outil | 100 min |
| Écart de température calculé | 10 K |
| Puissance mécanique calculée | 6 283,19 W |
| Classe prédite | 0 — Absence de panne |
| Score estimé de panne | 2,66 % |

Ce test confirme le chargement du pipeline,
le calcul des caractéristiques physiques
et l'exécution d'une prédiction en ligne.

Le score estimé n'est pas une probabilité
industrielle calibrée et ne garantit pas
l'absence de défaillance réelle.

Les deux scénarios de prédiction ont été testés en ligne.

### Structure du dépôt

    Future-Minds/
        app.py
        model.joblib
        requirements.txt
        README.md
        JOURNAL_IA.md
        Future_Minds.ipynb
        preuve_notebook_kaggle.png
        preuve_erreur_streamlit.png
        preuve_correction_streamlit.png
        preuve_prediction_streamlit.png

## 4. Limites et analyse des erreurs — Jalon 3

### Où le modèle se trompe-t-il ?

Le modèle produit 112 erreurs de classification :

- 105 faux positifs.
- 7 faux négatifs.

Dans le jeu de test, les pannes non détectées présentent en moyenne
une usure plus élevée, une puissance mécanique
plus faible et un couple plus faible que les
pannes correctement détectées.

### Comparaison des profils physiques

| Variable | Faux négatifs | Vrais positifs |
|---|---:|---:|
| Vitesse de rotation moyenne (tr/min) | 1 592,29 | 1 466,64 |
| Usure moyenne (min) | 207,57 | 147,10 |
| Puissance moyenne (W) | 5 659,55 | 7 434,87 |
| Couple moyen (Nm) | 35,47 | 51,84 |

Les distributions physiques se chevauchent entre
les différentes catégories de classification.

Les faux positifs présentent également une usure
moyenne supérieure à celle des situations normales
correctement classées.

### Performances selon le type de produit

| Type | Observations Test | Pannes réelles | Pannes détectées | Pannes non détectées | Recall |
|---|---:|---:|---:|---:|---:|
| L | 1 170 | 38 | 36 | 2 | 94,74 % |
| M | 616 | 25 | 21 | 4 | 84,00 % |
| H | 214 | 5 | 4 | 1 | 80,00 % |

Le type H constitue la catégorie la moins représentée,
avec seulement cinq pannes dans le jeu de test.

Une seule panne non détectée représente 20 % des
pannes de cette catégorie.

Les résultats de cette catégorie doivent donc
être interprétés avec prudence.

### Pourquoi le modèle peut-il se tromper ?

Plusieurs facteurs peuvent contribuer aux erreurs :

- Le déséquilibre important des classes.
- Le chevauchement des caractéristiques physiques.
- La profondeur limitée de l'arbre.
- La faible représentation de certains types de produits.
- Le compromis entre rappel et précision.

Ces facteurs constituent des hypothèses explicatives
et non des causes démontrées expérimentalement.

### Limites scientifiques

- Le dataset contient des données synthétiques.
- Les pannes représentent seulement 3,39 % des données.
- Sept pannes restent non détectées.
- Le modèle génère 105 fausses alertes.
- Les résultats du type H reposent sur un faible effectif.
- Le modèle n'a pas été validé sur des machines réelles.
- Les probabilités produites ne sont pas calibrées.
- Le modèle ne prédit pas la date exacte d'une panne.
- Le jeu de test a été consulté lors des comparaisons
  successives et ne doit pas servir à de nouveaux réglages.

### Usages à éviter

L'application constitue un prototype académique
d'aide à la décision.

Elle ne doit pas :

- Remplacer l'expertise d'un responsable de maintenance.
- Déclencher automatiquement un arrêt de production.
- Garantir l'absence de panne réelle.
- Être utilisée comme système de sécurité industrielle.
- Être généralisée à d'autres machines sans validation.

### Données personnelles

Le dataset technique ne contient pas de données
personnelles ni de variables sensibles concernant
des personnes.

### Perspectives d'amélioration

- Collecter davantage d'observations de panne.
- Renforcer les catégories peu représentées.
- Valider le modèle sur des données industrielles réelles.
- Étudier la calibration des probabilités.
- Réduire les fausses alertes sur un jeu indépendant.
- Intégrer les coûts associés aux différentes erreurs.

## 5. Organisation de l'équipe

Équipe : Future Minds.

### Rotation des rôles

| Membre | Jalon 1 | Jalon 2 | Jalon 3 |
|---|---|---|---|
| Aycha Dammak | Analyste de données | Évaluatrice | Documentaliste |
| Mahdi Chtourou | Présentateur | Analyste de données | Modélisateur |
| Emna Kammoun | Modélisatrice | Présentatrice | Évaluatrice |
| Nour Imen Gaamouri | Documentaliste | Modélisatrice | Analyste de données |
| Edam Belakhal | Évaluateur | Documentaliste | Présentateur |

Cette rotation correspond à l'organisation proposée
pour les trois jalons et doit être validée par l'équipe.

### Contributions déclarées du Jalon 1

| Membre | Contribution |
|---|---|
| Aycha Dammak | Exploration et préparation des données |
| Mahdi Chtourou | Analyse de la température du processus |
| Emna Kammoun | Matrice de corrélation |
| Nour Imen Gaamouri | Analyse des taux de panne par type |
| Edam Belakhal | Vérification de la séparation Train/Test |

### Répartition technique du Jalon 2

| Membre | Travail attribué |
|---|---|
| Aycha Dammak | Étape 6 : référence naïve et interprétation |
| Mahdi Chtourou | Étape 7 : pipelines et analyse des variables physiques |
| Nour Imen Gaamouri | Étape 8 : entraînement et optimisation |
| Emna Kammoun | Étape 9 : évaluation des modèles |
| Edam Belakhal | Étape 10 : comparaison, validation croisée et documentation |

### Répartition technique du Jalon 3

| Membre | Travail attribué |
|---|---|
| Emna Kammoun | Étape 11 : évaluation finale et matrice de confusion |
| Edam Belakhal | Étape 12 : comparaison finale des modèles |
| Nour Imen Gaamouri | Étape 13 : analyse physique des erreurs et des catégories |
| Mahdi Chtourou | Étape 14 : sauvegarde et vérification du pipeline |
| Aycha Dammak | Étape 15 : application Streamlit et documentation |

Les répartitions des Jalons 2 et 3 correspondent
aux responsabilités attribuées.

Chaque membre doit réellement participer au code,
exécuter sa partie, vérifier les résultats et
être capable d'expliquer sa contribution.

Les contributions effectives doivent être confirmées
par les cinq membres avant le rendu final.

## 6. Vérifications avant le rendu

### Contenu technique

- [x] Jalon 1 : les cinq étapes relatives aux données.
- [x] Jalon 2 : les cinq étapes de modélisation.
- [x] Jalon 3 : les cinq étapes d'évaluation et d'application.
- [x] Référence naïve en première ligne du tableau.
- [x] Validation croisée et optimisation.
- [x] Graphiques et interprétations.
- [x] Analyse approfondie des erreurs.
- [x] Sauvegarde du pipeline model.joblib.
- [x] Vérification après rechargement.
- [x] Test fonctionnel de l'application Streamlit.

### Livrables et contrôle final

- [ ] Contributions individuelles confirmées.
- [ ] JOURNAL_IA finalisé et validé.
- [x] Critique du notebook public documentée.
- [ ] Notebook intégral à réexécuter après redémarrage, depuis les dernières modifications documentaires.
- [ ] Dépôt GitHub finalisé.
- [x] Application Streamlit déployée et testée en ligne.
- [x] Fonctionnement des dépendances confirmé en ligne.
- [x] Présentation finale de six diapositives exportée en PDF.
- [ ] Présentation publiée et lien ajouté.
- [ ] Tous les liens vérifiés en navigation privée.
- [ ] Tous les champs provisoires remplacés.
- [ ] Absence de données confidentielles dans le dépôt.

## Conclusion générale

Le projet Future Minds met en œuvre une démarche
complète de Machine Learning, depuis l'exploration
des données jusqu'à l'intégration du modèle dans
une application interactive.

L'arbre de décision optimisé atteint un rappel
de 89,71 % sur le jeu de test et détecte 61 pannes
sur les 68 présentes.

L'analyse des erreurs met en évidence les limites
du modèle, notamment les fausses alertes et les
performances des catégories peu représentées.

L'application Streamlit permet de valoriser les
résultats sous la forme d'un prototype académique
interactif d'aide à la maintenance industrielle.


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
