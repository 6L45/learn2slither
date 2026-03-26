# Learn2Slither — Reinforcement Learning Snake

Un serpent qui apprend à se comporter dans un environnement par essai-erreur,
grâce au **Q-learning** (apprentissage par renforcement).

---

## Prérequis

- Python 3.10+
- Environnement conda `r33f` (ou tout venv Python)

### Activation de l'environnement

```bash
source ~/.venv/miniconda/bin/activate
conda activate r33f
```

### Installation des dépendances

```bash
pip install pygame flake8
```

---

## Structure du projet

```
learn2Slither/
├── snake.py        # Point d'entrée principal (CLI + boucle de jeu)
├── board.py        # Environnement / plateau de jeu
├── agent.py        # Agent Q-learning (apprentissage + décisions)
├── display.py      # Affichage graphique (Pygame)
├── models/         # Modèles pré-entraînés
│   ├── 1sess.txt       # 1 session d'entraînement
│   ├── 10sess.txt      # 10 sessions
│   ├── 100sess.txt     # 100 sessions
│   ├── 1000sess.txt    # 1 000 sessions
│   └── 10000sess.txt   # 10 000 sessions
└── README.md
```

---

## Utilisation

### Syntaxe générale

```bash
python snake.py [options]
```

### Options disponibles

| Option              | Description                                          | Défaut |
|---------------------|------------------------------------------------------|--------|
| `-sessions N`       | Nombre de sessions d'entraînement                    | `1`    |
| `-save PATH`        | Sauvegarder le modèle entraîné dans PATH             | —      |
| `-load PATH`        | Charger un modèle pré-entraîné depuis PATH           | —      |
| `-visual on\|off`   | Activer/désactiver l'interface graphique              | `on`   |
| `-dontlearn`        | Mode exploitation uniquement (pas d'apprentissage)   | —      |
| `-step-by-step`     | Mode pas-à-pas (touche/clic pour avancer)            | —      |
| `-speed slow\|fast` | Vitesse d'affichage                                  | `slow` |
| `-board-size N`     | Taille du plateau N×N (bonus)                        | `10`   |

### Exemples concrets

#### 1. Entraîner un nouveau modèle (100 sessions, sans affichage)

```bash
python snake.py -sessions 100 -save models/100sess.txt -visual off
```

#### 2. Charger un modèle et observer le snake (sans apprentissage)

```bash
python snake.py -visual on -load models/10000sess.txt -sessions 5 -dontlearn
```

#### 3. Mode pas-à-pas (pour étudier les décisions de l'agent)

```bash
python snake.py -visual on -load models/1000sess.txt -dontlearn -step-by-step
```

#### 4. Continuer l'entraînement à partir d'un modèle existant

```bash
python snake.py -load models/1000sess.txt -sessions 5000 -save models/6000sess.txt -visual off
```

#### 5. Entraînement rapide avec affichage

```bash
python snake.py -sessions 50 -visual on -speed fast
```

> **Attention :** les modèles pré-entraînés sont liés au format d'état courant (45 valeurs).
> Un modèle entraîné avec un format d'état différent doit être réentraîné depuis zéro.

---

## Vérification de la norme (flake8)

```bash
pip install flake8
flake8 --max-line-length=79 board.py agent.py display.py snake.py
```

---

## Architecture des modules

```
┌──────────────┐     état (vision)     ┌──────────────┐
│              │ ────────────────────▶ │              │
│    Board     │                       │    Agent     │
│ (board.py)   │ ◀──────────────────── │  (agent.py)  │
│              │     action choisie    │              │
└──────┬───────┘                       └──────┬───────┘
       │                                      │
       │  récompense                          │  Q-table
       │  + game_over                         │  (JSON)
       │                                      │
┌──────▼───────┐                       ┌──────▼───────┐
│   Display    │                       │    Models    │
│ (display.py) │                       │  (fichiers)  │
└──────────────┘                       └──────────────┘
```

### board.py — Environnement / Plateau

- Grille 10×10 (configurable avec `-board-size`)
- Place le serpent (longueur initiale 3), 2 pommes vertes, 1 pomme rouge
- Gère les collisions (mur, queue), l'alimentation et les récompenses
- Fournit la **vision du serpent** : rayons dans les 4 directions absolues
- Construit l'**état** fourni à l'agent (45 valeurs, voir ci-dessous)

### agent.py — Agent Q-learning

- **Q-table** : dictionnaire `{ état → { action → q_value } }`
- **Politique epsilon-greedy** : exploration (aléatoire) vs exploitation (meilleure action)
- **Formule de mise à jour** : `Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]`
- **Export/Import** : sauvegarde en JSON (Q-table + hyperparamètres)

### display.py — Affichage graphique (Pygame)

- Fenêtre avec le plateau (couleurs : bleu=serpent, vert=pomme verte, rouge=pomme rouge)
- Panneau latéral avec les statistiques en temps réel et graphique d'historique
- Mode pas-à-pas (touche/clic pour avancer d'un pas)
- Touches 1/2/3 pour changer la vitesse en cours de jeu

### snake.py — Point d'entrée

- Parse les arguments CLI
- Orchestre les sessions : Board ↔ Agent ↔ Display
- Affiche les stats dans le terminal

---

## Fonctionnement du Q-learning

1. Le serpent observe son **état** (vision dans 3 directions relatives)
2. L'agent **choisit une action** (`STRAIGHT`, `LEFT`, `RIGHT`) via epsilon-greedy
3. Le plateau **applique l'action** et retourne une **récompense**
4. L'agent **met à jour sa Q-table** avec la formule Q-learning
5. On répète jusqu'au game over
6. Après chaque session, **epsilon décroît** (moins d'exploration, plus d'exploitation)

### Récompenses

| Événement                | Récompense |
|--------------------------|------------|
| Manger une pomme verte   | +50        |
| Manger une pomme rouge   | -20        |
| Ne rien manger (1 pas)   | -1         |
| Game over (mur/queue/0)  | -100       |

Le reward shaping ajoute des signaux intermédiaires : approche/éloignement des pommes,
proximité des murs, détection de couloir, encerclement par le corps, inactivité.

### Représentation de l'état (15 bits)

L'état est **invariant par rotation** : il est exprimé en directions relatives
(`AHEAD`, `LEFT`, `RIGHT`) par rapport à la direction courante du serpent.
Un même danger est toujours encodé de la même façon quelle que soit l'orientation absolue.

Pour chaque direction relative, **5 bits binaires** :

| Index | Nom         | Description                                      |
|-------|-------------|--------------------------------------------------|
| 0     | `danger`    | Mur ou corps à distance 1 (menace immédiate)     |
| 1     | `green`     | Pomme verte visible dans ce rayon (toute dist.)  |
| 2     | `red`       | Pomme rouge visible dans ce rayon (toute dist.)  |
| 3     | `wall_near` | Mur à exactement 1 case (anticipation coin)      |
| 4     | `body_near` | Corps à distance 2 (anticipation collision)      |

**Total : 5 × 3 = 15 bits → 2^15 = 32 768 états théoriques**

En pratique la Q-table contient ~2 400 états après 15 000 sessions.
L'espace compact permet une convergence rapide : best_len=54 à 15k sessions.

---

## Modèles pré-entraînés

Chaque modèle est entraîné depuis zéro (epsilon décroît de 1.0 → 0.01 sur ~3000 sessions).

| Modèle            | Sessions | Longueur max | Durée max | Q-table | Epsilon final |
|-------------------|----------|--------------|-----------|---------|---------------|
| `1sess.txt`       | 1        | 3            | 48        | 2       | 0.9980        |
| `10sess.txt`      | 10       | 4            | 26        | 12      | 0.9802        |
| `100sess.txt`     | 100      | 4            | 80        | 72      | 0.8186        |
| `1000sess.txt`    | 1 000    | 17           | 234       | 428     | 0.1351        |
| `10000sess.txt`   | 10 000   | 54           | 637       | 2 321   | 0.0100        |
| `15000sess.txt`   | 15 000   | 54           | 558       | 2 388   | 0.0100        |

La progression est nette : à partir de ~3 000 sessions epsilon atteint son plancher (1%)
et l'agent exploite quasi-exclusivement sa Q-table. La longueur 54 sur un plateau 10×10
représente un serpent qui occupe plus de la moitié du plateau.
