# Feuille de route D1 — Maintenance prédictive sur NASA FD001

**Mandat pour Sol ou Terra.** Livrer une estimation de durée de vie restante (RUL, en cycles) reproductible hors ligne et en flux, comparer XGBoost au LSTM et démontrer le réentraînement après dérive. L’objectif de recherche est de minimiser le score NASA sous contrainte de RMSE. Chaque étape ci-dessous finit par une preuve vérifiable. Les budgets et seuils proposés sont des choix de projet à fixer avant les essais.

## 1. Figer le point de départ

Travailler depuis predictive-maintenance-mlops/. Photographier le commit, les versions Python et conteneurs, les empreintes des trois fichiers FD001, le manifeste et les cinq modèles dans models/xgboost/final_ensemble/. Sauvegarder les résultats existants en lecture seule. Les nombres suivants proviennent des fichiers locaux, sans réentraînement indépendant.

| Résultat enregistré sur le test officiel | RMSE | MAE | NASA, somme |
|---|---:|---:|---:|
| XGBoost, prédiction bornée entre 0 et 130 | 10,786 | 8,204 | 168,821 |
| Même ensemble, borne inférieure 0 seule | 10,770 | 8,190 | 168,555 |
| LSTM, artifacts/lstm/metrics.json | 14,323 | 10,836 | 305,490 |

Utiliser la politique déclarée dans le manifeste du modèle servi. La petite différence entre les deux premières lignes justifie d’enregistrer explicitement le post-traitement. Recalculer les métriques à partir du CSV archivé, contrôler les identifiants 1 à 100 et le dernier cycle observé de chaque moteur. Garder cette reproduction séparée de toute sélection future. Le test officiel a déjà été consulté dans ce projet.

Pour la comparaison demandée, Li et al. rapportent RMSE 12,61 et score 273,7. Citer leur tableau 3, préciser si chaque chiffre est une moyenne de répétitions, la convention de plafonnement du papier et celle du dépôt. Autre repère publié, un modèle génératif rapporte 174 sur FD001. Le projet a déjà un résultat numérique compétitif. Un record mondial demanderait une revue systématique à protocole identique et une vérification indépendante. [Li et al., tableau 3](https://escholarship.org/content/qt5ns8r3fs/qt5ns8r3fs_noSplash_7d463f0d432194b63917f89e056f2644.pdf) · [Comparaison FD001, tableau 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC7416243/)

**Preuve** — tableau reproductible, empreintes, versions et commande de scoring documentés. Conserver le champion actuel comme point de retour.

## 2. Construire une évaluation résistante au surapprentissage

1. Réutiliser les séparations par moteur de ml/common/splitting.py et les coupures synthétiques de ml/xgboost/study.py. Figer dans un manifeste les moteurs, cycles de coupure et graines. Un moteur et toutes ses fenêtres appartiennent au même pli. Interdire l’accès aux trois fichiers de résultats ou entrées du test officiel dans le processus de recherche.
2. Utiliser cinq plis externes sur les moteurs d’entraînement. Dans chaque pli externe, sélectionner paramètres, nombre d’arbres, normalisation et correction des prédictions exclusivement sur trois plis internes. Les données du pli externe servent uniquement à prédire avec la procédure choisie. Figer la liste des expériences avant de voir leurs résultats externes. Toute exploration ultérieure doit être signalée.
3. Pour une erreur e = prédiction − vérité, calculer expm1(e/10) si e ≥ 0, expm1(−e/13) sinon. Vérifier avec trois cas simples, e = 0, +10 et −13, donnant 0, 1,71828 et 1,71828. Calculer en float64. La vérité reste la RUL réelle même lorsque la cible d’apprentissage est plafonnée.
4. Retenir comme critère principal interne la pénalité moyenne des dix coupures actives par moteur, puis la moyenne entre moteurs. Afficher aussi 100 fois cette moyenne comme équivalent normalisé à 100 moteurs. Le score officiel est la somme sur une seule prédiction pour chacun des 100 moteurs test. Publier séparément la coupure unique sur toute la trajectoire, le début de vie et les cas à moins de 30 cycles de la panne. Le générateur actuel exclut les coupures avant le cycle 31, donc prévoir aussi une épreuve de démarrage en flux.
5. Pour les deux modèles, publier RMSE, MAE, biais signé, fréquence des surestimations et contribution des cinq moteurs les plus pénalisants. Comparer les différences champion–candidat par bootstrap apparié de moteurs entiers. Les dix coupures d’un même moteur restent ensemble. Pour promouvoir après dérive, exiger une RMSE strictement meilleure conformément au TP, et un score NASA plus bas selon le critère du projet. En cas de forte incertitude ou de dégradation près de la panne, conserver le champion et documenter le résultat.

**Preuve** — un évaluateur commun pour les deux familles, un test d’absence de chevauchement, un test d’ordre des identifiants et un tableau des résultats externes. Le chiffre de validation NASA du LSTM agrège un autre nombre de prédictions et doit être recalculé sur les coupures communes.

## 3. Améliorer XGBoost dans un ordre mesurable

Point de départ dans ml/xgboost/final_train.py, study.py, stage2_optimize.py et features.py. Le modèle a déjà cinq membres, une cible plafonnée à 130 et des indicateurs multi-échelles avec moyennes exponentielles. Chaque ligne est une expérience distincte. Consigner la configuration témoin, le changement, le coût et le résultat dans MLflow.

| Ordre | Travail demandé | Décision |
|---|---|---|
| A. Reproduction | Entraîner la recette actuelle sur les plis internes et tracer l’erreur entraînement/validation selon le nombre d’arbres. Enregistrer coût par moteur et erreur par phase de vie. | Garder ces prédictions pour toutes les comparaisons appariées. |
| B. Âge et signaux | Retirer successivement âge, réglages, tendances longues et indicateurs de dégradation. Tester ensuite une pente causale courte, puis un écart au niveau initial de chaque moteur pour les capteurs informatifs. Pour les premiers cycles, établir la référence avec les observations déjà disponibles et indiquer sa maturité. | Garder les familles qui améliorent la validation et se reconstruisent en flux. Une importance élevée seule ne justifie aucune suppression. |
| C. Régime | FD001 comporte un seul régime nominal. Comparer variables brutes au prétraitement existant ajusté sur les moteurs d’apprentissage du pli. Vérifier stabilité des signaux résiduels et effet sur les erreurs tardives. | Documenter expérimentalement la normalisation par régime demandée en D1. Sauvegarder les transformations retenues avec chaque membre. |
| D. Régularisation | Autoriser environ 24 configurations tirées avec graine fixe. Explorer profondeur 2–5, min_child_weight 3–30, learning_rate 0,02–0,08, subsample et colsample_bytree 0,65–1, lambda 1–30 et alpha 0–3. Inclure la configuration actuelle. Fixer un plafond d’arbres et arrêter sur un pli interne avec patience proposée de 50 tours. | Choisir la recette la plus simple parmi les performances indiscernables. Sur 8 Go, exécuter un seul entraînement à la fois. |
| E. Cible et poids | Pour la meilleure recette interne, comparer cibles plafonnées à 120, 130 et non plafonnées. Comparer ensuite pondération uniforme des lignes et poids donnant à chaque moteur la même masse totale. | Évaluer toujours sur vérité non plafonnée. Examiner les moteurs jeunes, sensibles au plafond. |
| F. Asymétrie | Commencer par une correction additive unique choisie sur prédictions internes hors pli, grille proposée de −5 à +3 cycles incluant zéro. La figer avant prédiction externe. Comparer ensuite, si nécessaire, une perte quadratique asymétrique modérée pénalisant davantage les surestimations. | Retenir la correction seulement si le coût NASA et la RMSE satisfont la règle fixée. Inspecter les sous-estimations extrêmes autant que les surestimations. |
| G. Ensemble | Comparer modèle unique et moyenne des membres avec exactement les mêmes moteurs externes. Entraîner tous les membres sans aucun moteur du pli externe. Mesurer gain, taille et latence. | Éviter d’ajuster cinq poids libres sur un petit échantillon. Adopter la moyenne seulement si son gain justifie son coût. |

Ajouter un test de causalité qui modifie tous les cycles futurs et vérifie que la prédiction au cycle t reste identique. Exclure des entrées l’identifiant moteur, la longueur finale de trajectoire, la vraie RUL et les statistiques utilisant la trajectoire complète. Après verrouillage, réentraîner et produire une seule évaluation officielle de la nouvelle version. Publier le résultat même si le score monte.

## 4. Faire correspondre le modèle servi au modèle évalué

Le consommateur streaming/consumer.py utilise par défaut une fenêtre de 40 cycles. Le contrôle dans final_train.py utilise l’historique d’un moteur. Construire un test passant réellement par le payload du consommateur et api/main.py. Rejouer plusieurs moteurs à historique court, puis long, vérifier chaque cycle contre la prédiction batch sur le même préfixe. Enregistrer l’écart maximum et la tolérance numérique avant optimisation.

Si une EMA longue ou une référence initiale diverge après éviction d’anciens cycles, maintenir son état causal par moteur, ou réentraîner la recette entière sur le contexte fini effectivement servi. Documenter la résolution. Le contrat publié doit préciser ordre des colonnes, unités, version, contexte minimum, remplissage initial, normaliseur, post-traitement et état « données insuffisantes ». Réutiliser le même code de transformation en entraînement et en inférence.

**Preuve** — tests sur deux moteurs intercalés, premier cycle, limite de fenêtre, historique long, redémarrage et événements répétés. Version du modèle visible dans la réponse et dans InfluxDB.

## 5. Démontrer toute la chaîne imposée

Conserver le socle local gratuit du PDF dans docker-compose.yml. Simuler les capteurs avec simulator/replay_mqtt.py. Faire suivre un événement identifiable de Mosquitto à Node-RED, Kafka en KRaft, consommateur, FastAPI, InfluxDB et Grafana. Utiliser engine_id comme clé Kafka. Vérifier que Node-RED transmet cette clé jusqu’au producteur Kafka. Journaliser cycle physique, heure d’émission et heure de réception séparément. Tester sur 8 Go, relever RAM et latences p50/p95 pendant un replay, limiter le parallélisme et lancer l’entraînement lourd séparément. Versionner le code sur GitHub ou GitLab.

Injecter explicitement la séquence 38, 40, 39, 40 sur un moteur pendant qu’un autre avance. Définir dans streaming/windowing.py la tolérance de retard et le moment où une prédiction devient définitive. Vérifier tri, déduplication, traitement des événements hors délai, compteurs et absence d’écrasement silencieux dans InfluxDB. Rejouer le même lot après redémarrage et vérifier l’idempotence. Étendre tests/test_mqtt_replay.py et tests/test_e2e_kafka_influx.py pour les cas manquants.

Versionner XGBoost et LSTM dans MLflow avec signature, manifeste, code, empreintes, splits, métriques et transformations. Régler evaluation/compare_models.py pour comparer les mêmes moteurs/coupures et les mêmes conventions de score. Charger le champion via FastAPI, contrôler la version après redémarrage et tester le retour à la version précédente.

## 6. Faire de la dérive une démonstration complète

Dans monitoring/drift_detection.py, établir une référence sur les moteurs d’apprentissage et mesurer la fréquence de fausses alertes sur un replay propre. Injecter ensuite une dérive déterministe sur les capteurs retenus, avec graine, amplitude et cycle d’apparition enregistrés. Afficher premier signal, délai, variables touchées et rapport Evidently. Dédupliquer les déclenchements pour une même période.

Dans monitoring/retrain_pipeline.py, lancer un candidat MLflow après détection. Une vraie RUL devient disponible à la panne du moteur. Pour la démonstration, utiliser des trajectoires d’apprentissage réservées et terminées, dont les labels sont révélés après leur fin. Préserver des moteurs distincts pour évaluer le candidat sur données propres et dégradées. Exclure la vérité du test officiel. Montrer les deux issues prévues par la règle de promotion, la version servie et la trace de décision. Une dérive détectée reste une réussite de démonstration même lorsque le candidat est rejeté.

## 7. Frontend — du turboréacteur au compresseur haute pression

**Direction visuelle.** Construire une page d’entrée locale avec un moteur en coupe de profil sur fond blanc cassé #F5F5F2. Métal gris clair, texte anthracite #202120, traits #C7C8C5. Une typographie sobre, comme Barlow, servie localement. Le moteur occupe l’essentiel de la page. Afficher le moteur sélectionné, le libellé de la pièce et l’action disponible. Éviter dégradés décoratifs, halos, cartes promotionnelles et chiffres de télémétrie inventés.

1. **Asset.** Préparer une coupe technique sous licence compatible, stocker l’attribution et vérifier l’emplacement du compresseur haute pression dans le cœur, en amont de la chambre de combustion. Préférer un rendu orthographique haute résolution avec ancre HPC définie dans les coordonnées de l’image. Cette solution réalise le zoom sur 8 Go. Un GLB local est une extension si une vraie géométrie interne est disponible.
2. **Mouvement.** Vue initiale de tout le moteur. Sur la zone dédiée, les deltas du pavé tactile ou de la molette pilotent une progression continue bornée de 0 à 1. Interpoler échelle et translation vers l’ancre HPC avec requestAnimationFrame. En reculant, retrouver exactement la vue générale. Préserver le zoom navigateur et le défilement hors de la zone. Éviter la rotation automatique.
3. **Arrivée.** À proximité du HPC, afficher un trait repère fin, « Compresseur haute pression » et un bouton « Ouvrir le tableau de bord Grafana ». Le choix du moteur se conserve dans le lien. Offrir dès l’entrée un accès direct au dashboard, commandes clavier +/−, réinitialisation et alternative statique pour mouvement réduit ou écran tactile.
4. **Intégration.** Servir la page depuis FastAPI ou un service statique local du Compose. Construire le lien avec l’URL Grafana accessible au navigateur, le véritable UID d1-fd001-overview et le nom exact de la variable moteur définie dans le JSON provisionné. Vérifier que le filtre est appliqué après navigation et que l’utilisateur peut revenir à la coupe.
5. **Recette.** Tester pavé tactile à haute fréquence, molette à crans, clavier seul, fenêtre étroite et accès hors ligne. Critère visuel simple : au zoom maximal, l’ancre reste sur les étages du compresseur et le bouton reste lisible sans couvrir la pièce.

## 8. Grafana — concevoir pour la soutenance et l’exploitation

Modifier infrastructure/grafana/provisioning/dashboards/fd001-overview.json en conservant son UID et ses requêtes fonctionnelles. Le dashboard contient déjà sept panneaux, dont RUL, latence, retard, télémétrie et fenêtres remplies artificiellement. Repartir de ces mesures.

| Zone | Question de l’utilisateur | Affichage et vérification |
|---|---|---|
| En-tête moteur | Quel moteur, quelle fraîcheur, quel modèle ? | Filtre moteur partagé, dernier cycle, dernière réception, version servie. Afficher « aucune donnée » si le flux cesse et distinguer explicitement un flux ancien. |
| Vue principale | Combien de cycles reste-t-il et comment évoluent-ils ? | Grande valeur en cycles et trajectoire RUL du moteur. Seuil de maintenance en pointillé et libellé texte. Pour un replay étiqueté, vérité rétrospective clairement identifiée et séparée de la prédiction en direct. |
| Parc | Quel moteur examiner ensuite ? | Table triée par dernière RUL valide avec cycle, fraîcheur et état écrit. Cliquer une ligne filtre le moteur. Calculer les effectifs de santé sur le dernier état de chaque moteur. |
| Diagnostic | La baisse vient-elle du signal, du transport ou du modèle ? | Capteurs sélectionnés avec unités vérifiées ou valeur normalisée explicitement indiquée, latence API p95, retard événementiel, doublons et événements rejetés. Ajouter l’instrumentation InfluxDB avant tout panneau qui en dépend. |
| Dérive et déploiement | Quand la distribution ou le modèle a-t-il changé ? | Annotations horodatées pour injection, détection, entraînement et promotion/rejet, reliées au run MLflow et au rapport Evidently. Tester l’alerte RUL critique déjà provisionnée sur un replay déterministe. |

Thème clair, fond blanc, lignes gris graphite. Distinguer les courbes par épaisseur et pointillés, les alertes par symbole et texte. Régler la plage temporelle selon les horodatages réellement écrits pendant le replay pour éviter un écran vide en démonstration. Vérifier qu’un changement de moteur met à jour tous les panneaux ciblés et laisse le tableau de parc lisible.

## 9. Nettoyer le dossier sans perdre le modèle

Chemins relatifs à predictive-maintenance-mlops/ sauf indication contraire. Procéder sur une branche, inventorier fichiers suivis, ignorés et non suivis, puis chercher chaque référence avec rg, y compris Compose, tests, scripts MLflow et chemins utilisés au chargement. Faire une simulation de la liste de suppression et vérifier la restauration du champion depuis une copie indépendante avant toute purge d’artefact.

| Chemin constaté ou motif | Action précise |
|---|---|
| .pytest_cache/ ; répertoires __pycache__/ et fichiers *.pyc présents | Supprimer les caches régénérables après les essais. Vérifier les règles Git et Docker pour les prochains runs. |
| docs/architecture.png | Fichier observé à zéro octet. Remplacer par un schéma réel du trajet des événements et du réentraînement. Supprimer le fichier vide si le schéma est intégré directement au README et actualiser les liens. |
| documentation/PROJECT_AUDIT.md | Audit historique qui présente encore l’API, Compose et Grafana comme absents. Conserver comme archive datée si utile à la soutenance, sinon retirer après transfert des constats encore ouverts. |
| documentation/IMPLEMENTATION_ROADMAP.md | Comparer ligne par ligne avec cette feuille de route, transférer tâches actives, auteurs et références, puis retirer la version devenue redondante. |
| models/xgboost/final_ensemble/ | Conserver le bundle complet, manifeste, métadonnées, cinq modèles et normaliseurs. Des noms de plis similaires représentent des membres distincts. Vérifier chargement et prédiction après toute migration vers MLflow. |
| models/xgboost/final_metrics.json, final_test_predictions.csv, feature_importance.*, plots/ | Garder les métriques et prédictions comme preuves. Archiver graphiques et importances avec le run correspondant. Retirer une exportation redondante seulement après vérification des lecteurs et de sa régénération. |
| artifacts/lstm/fold_*_lstm.pt, fold_*_normalizer.joblib, best_lstm.pt, normalizer.joblib, config.json, metrics.json | Vérifier dans le prédicteur et le registre la liste réellement chargée pour le LSTM. Garder les couples checkpoint/normaliseur ensemble. Archiver les plis de recherche uniquement après reproduction du score du modèle servi. |
| .venv/ | Exclure de Git et du contexte Docker. Retirer localement seulement après création et test d’un environnement remplaçant à partir des dépendances documentées. |
| data/*.txt, data/splits/fd001_seed42.json, data/README.md | Conserver données sources, provenance, empreintes et découpage. Séparer les sorties temporaires de replay, dont data/live_window.csv si généré. Archiver le replay utilisé par la démonstration avant rotation. |
| notebooks/data_exploration.ipynb, tests/, infrastructure/, .env.example, LICENSE | Garder. Nettoyer les sorties volumineuses du notebook si elles sont reproductibles. Les tests et fichiers de provisioning font partie de la preuve de fonctionnement. |
| Dossier parent : deux PDF, capture D1, Explanation.txt | Conserver les pièces du sujet. Lire Explanation.txt avant décision. Les déplacer éventuellement dans un dossier de consignes local après vérification des références. |

**Recette de nettoyage** — depuis un checkout propre, restaurer données et modèles par la procédure documentée, lancer les tests, démarrer Compose, ouvrir Grafana puis rejouer un moteur. Un dossier plus petit qui perd sa démonstration ne remplit pas l’objectif.

## 10. Ordre de livraison et soutenance

1. **Lot 1 : preuve de départ.** Métriques recalculées, contrats et splits figés, comparaison bibliographique et parité flux/batch mesurée.
2. **Lot 2 : recherche.** Ablations et budget verrouillés, résultats par moteur dans MLflow, décision XGBoost/LSTM, configuration finale signée. Le meilleur candidat peut rester le champion actuel.
3. **Lot 3 : intégration.** Replay normal et perturbé, preuve de gestion des retards, drift détecté, réentraînement et décision reproductible. Relever mémoire et latence sur la machine cible.
4. **Lot 4 : expérience utilisateur.** Coupe du moteur, zoom HPC et dashboard filtré, provisionné depuis un volume Grafana vierge. Tester à froid sur la machine de présentation.
5. **Lot 5 : remise.** Nettoyage vérifié, dépôt Git, README avec commandes exactes, schéma, tableau des résultats, limites et licences. Pour la soutenance : ouvrir le moteur, zoomer sur le HPC, suivre un moteur en direct, injecter la dérive, montrer la décision MLflow, terminer sur les résultats et la comparaison publiée.

