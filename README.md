# Football Match Outcome Predictor
Prédiction du résultat de matchs de Premier League (victoire domicile / nul / victoire extérieur) 
à partir de données historiques (2000-2025), avec comparaison de plusieurs modèles de classification.

## Données
- Source : football-data.co.uk (via Kaggle)
- 9380 matchs de Premier League, 2000-2025
- Features construites : forme récente (points, buts marqués/encaissés sur les 5 derniers matchs), 
  calculée sans fuite de données temporelles (rolling window décalé)

## Méthodologie
- Split train/test chronologique (75/25), sans mélange aléatoire, pour éviter toute fuite de données temporelles
- Features construites à partir de la forme récente des équipes : points, buts marqués et encaissés sur les 5 derniers matchs
- Modèles comparés : Régression Logistique, Régression Logistique avec pondération, Gradient Boosting, Random Forest

## Résultats

| Modèle | Accuracy | Recall (nuls) |
|---|---|---|
| Régression Logistique | 50.3% | 0.00 |
| Régression Logistique (balanced) | 46.6% | 0.16 |
| Gradient Boosting | 48.9% | 0.02 |
| Random Forest | 43.1% | 0.14 |

Baseline naïve (toujours prédire victoire domicile) : ~43.6%

## Observations
- Tous les modèles battent la baseline naïve, mais la marge reste modeste — cohérent avec 
  la difficulté connue de prédire des résultats sportifs
- La régression logistique simple surperforme les modèles à base d'arbres, probablement 
  car les features actuelles sont peu nombreuses et corrélées entre elles
- Les matchs nuls restent difficiles à prédire pour tous les modèles ( classes déséquilibrées )

## Prochaines étapes
- Ajouter des features supplémentaires (classement, historique face-à-face, repos entre matchs, ...)
- Étendre à la prédiction de statistiques de match (tirs, corners, ...) 
- Améliorer la prédiction des matchs nuls avec des techniques de rééquilibrage de classes

## Stack
Python, pandas, scikit-learn, XGBoost