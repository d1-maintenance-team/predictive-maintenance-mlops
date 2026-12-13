# FD001 — Feuille de route LSTM pour Sol ou Terra

**Décision à prendre.** Le LSTM mérite de remplacer XGBoost si sa version réellement servie réduit à la fois le score NASA et la RMSE sur les mêmes moteurs. Le levier prioritaire est le choix du checkpoint. Aujourd’hui, il récompense une bonne prédiction sur toutes les fenêtres complètes et des cibles plafonnées. La tâche finale juge une seule observation par moteur, qui peut arriver tôt, avec une vérité non plafonnée.

Cette feuille de route complète [le plan D1](ROADMAP_D1_SOL_TERRA.md). Les étapes sont ordonnées pour pouvoir s’arrêter avec une conclusion exploitable, même si XGBoost conserve l’avantage.

## 1. Mesurer l’écart réel

| Résultat enregistré sur FD001 | RMSE en cycles | Score NASA total |
|---|---:|---:|
| LSTM, artifacts/lstm/metrics.json | 14,3234 | 305,49 |
| XGBoost, sortie bornée à 130 | 10,7856 | 168,82 |
| XGBoost, borne inférieure zéro seule | 10,7704 | 168,55 |

Face à la version XGBoost bornée, il faut gagner environ **3,54 cycles de RMSE et 136,67 points NASA**, soit environ 25 % et 45 % par rapport au LSTM enregistré. Les deux lignes XGBoost proviennent du même ensemble. Figer la politique du champion et son empreinte avant le premier essai. Les chiffres ci-dessus sont des résultats archivés, à reproduire. Le test officiel est déjà connu du projet.

Le témoin LSTM à reconstruire est décrit dans artifacts/lstm/config.json : 14 capteurs, trois moyennes exponentielles de périodes 3, 10 et 25, 42 entrées, 40 cycles, convolution 1D, BiLSTM à une couche de 64 unités, attention, plafond de 125, cinq plis. Garder ce bundle intact. Chaque essai écrit dans un répertoire distinct identifié par le run MLflow.

## 2. Corriger la mesure avant de chercher une architecture

| Fichier | Constat dans le dépôt | Travail à réaliser et preuve attendue |
|---|---|---|
| ml/common/labels.py | Le chargeur ouvre train, test et vérité officielle ensemble. Il plafonne la RUL des trajectoires d’apprentissage. | Créer un chemin recherche qui ouvre uniquement train_FD001.txt. Garder deux colonnes, RUL réelle pour évaluer et cible éventuellement plafonnée pour apprendre. Tester la séparation avec un répertoire contenant uniquement le train. |
| ml/lstm/train.py | Chaque pli prédit sur le test officiel. Le checkpoint minimise la RMSE sur toutes les fenêtres complètes du pli. | Séparer entraînement, choix de checkpoint et évaluation officielle. Enregistrer les prédictions de validation avec engine_id et cycle. Conserver la RMSE historique comme diagnostic pour expliquer les écarts. |
| ml/common/windowing.py | Le train utilise les fenêtres complètes. Le test et le service complètent les fenêtres courtes en répétant la première observation. | Construire à toute coupure admissible la séquence qui aurait existé en ligne. Vérifier les cycles 1, 10, 39, 40 et 41. Mesurer séparément fenêtres complètes et courtes. |
| ml/lstm/train.py et ml/lstm/predict.py | Le premier borne chaque membre avant la moyenne. Le second borne la moyenne des sorties brutes. Ces calculs peuvent diverger près de 0 et du plafond. | Faire passer évaluation et service par une même fonction d’agrégation, versionnée avec le modèle. Test minimal : membres 110 et 150, plafond 125. Les deux conventions donnent 117,5 et 125. Reproduire d’abord la convention historique, puis figer celle livrée. |
| ml/lstm/predict.py | Chaque membre possède son normaliseur. Le chemin tableau accepte un seul tenseur déjà normalisé pour tous. | Pour évaluer l’ensemble, partir des données brutes et transformer séparément avec chaque normaliseur. Vérifier que le bundle rechargé reproduit les prédictions exportées moteur par moteur. |
| evaluation/compare_models.py | L’évaluateur officiel existe déjà. | Conserver cette entrée pour le bilan final. Réutiliser son calcul de métriques après vérification de la convention. Exporter ID, cycle, vérité, sorties brutes, sorties servies et contribution NASA pour chaque moteur. |

**Fin de l’étape.** Obtenir une reproduction documentée des deux bundles, ou chiffrer précisément les écarts de post-traitement. Un test modifiant les cycles postérieurs à t doit laisser identique la prédiction au cycle t. Aucun run de recherche ne lit le CSV des erreurs officielles.

## 3. Organiser un duel équitable par moteur

1. Reprendre les cinq plis externes par moteur et les coupures déterministes de ml/xgboost/study.py. Écrire un manifeste commun avec les identifiants et cycles exacts. Dans un pli externe, tous les modèles et tous les normaliseurs sont ajustés exclusivement sur les autres moteurs. Refaire les prédictions XGBoost avec sa recette figée dans chaque pli. Le bundle final préentraîné a déjà vu des moteurs de ces plis.
2. Dans chaque ensemble d’apprentissage externe, réserver des plis internes pour les essais. Utiliser les mêmes coupures internes pour tous les candidats. Sélectionner les checkpoints sur les coupures internes avec vérité non plafonnée. Proposition : garder les checkpoints dont la RMSE reste à 1 % du meilleur checkpoint interne du run, puis choisir celui de coût NASA moyen minimal dans cette bande. Fixer ce seuil avant les essais. Pour le réentraînement, reprendre la médiane des nombres d’époques retenus en interne.
3. Pour une erreur e = prédiction − vérité, la pénalité vaut expm1(e/10) si e ≥ 0 et expm1(−e/13) sinon. En validation multi-coupures, moyenner les pénalités par moteur, puis entre moteurs. Pour le test officiel, sommer les 100 pénalités, une par moteur. Garder des rapports séparés pour la coupure unique sur toute la trajectoire, les dix coupures en phase active et le démarrage. Le score historique de validation 44 948,125 agrège les fenêtres et n’est pas une cible comparable à 168,82.
4. Pour chaque modèle, publier RMSE, MAE, biais et score NASA. Ventiler les erreurs par RUL réelle (0–30, 31–90, plus de 90) et par longueur de préfixe. Sur validation interne, examiner les cinq moteurs contribuant le plus à la pénalité. Une courbe qui reste optimiste juste avant panne suggère d’étudier le retard introduit par le lissage ; une erreur concentrée au démarrage oriente vers le remplissage ou la cible.
5. Avant de dévoiler les plis externes, figer les expériences, le budget et la règle de sélection. Regrouper ensuite les prédictions externes et calculer, par bootstrap apparié de moteurs entiers, les intervalles des différences LSTM moins XGBoost. Conserver toutes les coupures d’un moteur ensemble. Si l’incertitude inclut zéro, qualifier le gain d’incertain.

## 4. Expériences à exécuter dans cet ordre

Chaque étape conserve le meilleur témoin interne et change une famille de paramètres. Les valeurs proposées sont un budget expérimental initial. Consigner pour chaque run les moteurs, coupures, graine, paramètres, temps CPU, mémoire maximale, prédictions et métriques. Utiliser le même budget de mises à jour lors des comparaisons de stratégies d’échantillonnage.

| Essai | Modification isolée | Question à résoudre |
|---|---|---|
| E0 — témoin | Entraîner la configuration archivée avec le protocole corrigé. Évaluer aussi un prédicteur simple basé sur l’âge, ajusté sur les moteurs d’apprentissage. | Quelle part de l’écart persiste avec le même horizon et le même post-traitement ? |
| E1 — capteurs | Comparer EMA 3/10/25, signaux bruts standardisés, puis signaux bruts + écart EMA courte moins EMA longue. Ajuster le scaler uniquement sur le train du pli, un régime nominal pour FD001. | Le triple lissage masque-t-il le début de dégradation ? Examiner le biais à moins de 30 cycles. |
| E2 — âge et niveau initial | Ajouter le cycle courant comme entrée scalaire de la tête de régression. Séparément, tester un écart au niveau initial calculé uniquement sur les premiers cycles déjà observés. | Le réseau gagne-t-il de l’information au-delà de l’âge ? Refaire l’ablation sans âge et contrôler les moteurs à vie courte et longue. |
| E3 — fenêtres | Comparer W=20 et W=40. Inclure au train des préfixes courts construits comme en production. Fournir longueur valide ou masque. Tester W=60 uniquement si le consommateur peut fournir ce contexte et si le gain interne justifie ce changement. | Quel contexte améliore le diagnostic tardif sans pénaliser le démarrage ? |
| E4 — capacité | À entrées identiques, comparer LSTM unidirectionnel 32 unités, même LSTM 64 unités, puis ajout de convolution et ensuite de bidirectionnalité. Tester l’attention contre un résumé par état final sur le meilleur couple. | Quel composant apporte un gain reproductible pour son coût CPU ? |
| E5 — échantillonnage | Comparer les fenêtres uniformes au tirage d’un moteur uniforme puis d’une coupure uniforme. Suivre le nombre de moteurs distincts vus par époque. | Les longues trajectoires dominent-elles actuellement l’apprentissage ? |
| E6 — cible et perte | À architecture fixée, comparer plafond 125, 130, puis cible réelle. Sur la meilleure variante, comparer MSE et MSE asymétrique avec poids de surestimation 1,25 (valeur actuelle) ou 1,5. | Quelle recette réduit les fortes surestimations tout en gardant une bonne RMSE ? Examiner aussi les sous-estimations en début de vie. |
| E7 — régularisation | Sur les deux meilleurs candidats internes, tester dropout 0,1 ou 0,3 et taux AdamW 0,0003 ou 0,0007 avec weight decay initial 0,0005. Garder le clipping de gradient à 1 et tracer les courbes par époque. | Le gain vient-il d’une optimisation plus stable ou d’un seul checkpoint chanceux ? |
| E8 — stabilité | Rejouer le finaliste avec trois graines prédéclarées. Comparer modèle unique et moyenne uniforme de trois membres entraînés sans le pli évalué. Tester une seule correction additive globale apprise sur prédictions internes hors pli, zéro inclus. | Les erreurs se compensent-elles assez pour justifier trois inférences et une calibration ? |

**Détails importants pour ml/lstm/model.py.** Dans le BiLSTM actuel, out[:, -1, :] contient l’état avant au dernier pas et la sortie arrière à ce même pas. Pour évaluer un résumé bidirectionnel de l’historique complet, concaténer les états terminaux avant et arrière de la dernière couche via h_n. Conserver l’attention seule comme témoin. La bidirectionnalité sur un préfixe déjà observé reste possible en ligne pour une prédiction à sa fin. Pour des séquences de longueurs variables, appliquer le masque avant le softmax et empêcher le remplissage de contaminer les états récurrents ; vérifier sur deux représentations du même préfixe. Avec une seule couche LSTM, le dropout interne de PyTorch est désactivé dans ce code. Les essais de dropout modifient surtout la tête et la convolution.

**Budget pour la machine TDIA2.** Chronométrer E0 sur un pli avant de s’engager. Sur 8 Go, exécuter un entraînement à la fois et réserver les répétitions aux finalistes. SequenceRULDataset copie actuellement les fenêtres dans un tenseur ; si la RAM limite les essais, conserver les trajectoires par moteur et générer les fenêtres à la demande à partir d’indices de fin. Vérifier les mêmes entrées et cibles sur dix fenêtres avant de chronométrer à nouveau. En cas de budget court, exécuter E0, E1, E3 et E4 sur les plis internes puis évaluer la procédure figée sur les cinq plis externes. Consigner les essais différés.

## 5. Prouver que le gain arrive jusqu’à Grafana

- **Parité des entrées.** Le train calcule les EMA sur les trajectoires avant découpage. Le bundle recalcule les EMA sur le DataFrame reçu, qui peut être limité aux 40 dernières lignes. Comparer préfixe batch et véritable requête FastAPI à 39, 40, 41 et 100 cycles, puis sur deux moteurs intercalés. Localiser le premier écart par capteur, membre et cycle. Choisir soit un état EMA causal par moteur avec reprise après incident, soit un prétraitement borné identique au train et au service.
- **Parité du modèle.** Rejouer les préfixes via le bundle local, le modèle MLflow exact et le backend LSTM de FastAPI. Vérifier version et empreinte effectivement chargées, y compris en cas de repli local. Définir une tolérance avant le test, par exemple 0,001 cycle en CPU. Contrôler aussi un doublon, un événement tardif et un redémarrage selon la politique du consommateur.
- **Coût.** Mesurer latences p50/p95 sur CPU après échauffement, RAM, temps de chargement et retard Kafka à la cadence de démonstration. Comparer au XGBoost sur la même machine. Un modèle intéressant scientifiquement peut rester candidat si sa latence empêche le flux de suivre.
- **Dérive.** Enregistrer un candidat MLflow lors du scénario Evidently prévu dans le plan D1. Garder ensemble toutes les copies simulées d’un moteur d’origine lors du découpage. Évaluer sur moteurs propres et décalés dont la vérité est devenue disponible. Le mode de staging de train.py réutilise le même lot held_out pour plusieurs membres ; produire une moyenne par moteur avant d’évaluer cet ensemble.
- **Promotion.** Déployer uniquement la version évaluée, avec tous les checkpoints et leurs normaliseurs. Associer explicitement la version MLflow au run qui vient de finir. Dans le code actuel, choisir la version maximale du registre peut sélectionner un autre run concurrent. Conserver l’identifiant du champion précédent et vérifier le retour arrière.

## 6. Livrables et décision finale

1. Un manifeste de plis, coupures, données et dépendances, et un test de recherche train-only.
2. Un tableau d’ablations comprenant le LSTM archivé, le LSTM corrigé et XGBoost. Pour chaque ligne, préciser entrées, fenêtre, paramètres, coût NASA par moteur, RMSE et durée. Identifier les résultats internes et externes.
3. Un fichier de prédictions appariées par moteur et coupure, les intervalles d’incertitude et trois graphiques : contribution NASA par moteur, erreur signée par phase de vie, trajectoires représentatives choisies sur validation.
4. Une configuration finale figée avec empreinte, puis une seule évaluation officielle de cette nouvelle version. Joindre une ligne par moteur, calculer les deux métriques sur les vérités réelles, annoncer les valeurs observées même si elles se dégradent. Toute reprise de recherche après lecture du test doit être déclarée.
5. Une fiche de décision : **LSTM supérieur sur les deux métriques**, **compromis entre métriques** ou **XGBoost conserve l’avantage**. Distinguer la conclusion sur FD001, sa stabilité par moteur et la décision opérationnelle fondée sur la parité, la latence et le scénario de dérive.

