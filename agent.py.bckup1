"""
agent.py — Module Agent (Q-learning tabulaire)
===============================================
Implémente l'agent qui apprend à jouer au snake via Q-learning.

Qu'est-ce que le Q-learning ?
  C'est un algorithme d'apprentissage par renforcement (Reinforcement Learning).
  L'agent ne connaît pas les règles du jeu : il apprend par essai-erreur.
  À chaque step, il choisit une action, reçoit une récompense, et met à jour
  sa "Q-table" pour mémoriser quelle action était bonne ou mauvaise dans cet état.

La Q-table :
  Dictionnaire { "état_en_string" : { "action" : q_value } }
  q_value = estimation de la récompense future cumulée si on prend
             cette action dans cet état puis on joue de façon optimale.

Politique epsilon-greedy :
  - Avec probabilité epsilon → action ALÉATOIRE (exploration)
  - Sinon → action avec la MEILLEURE Q-value (exploitation)
  epsilon commence à 1.0 (100% aléatoire) et décroît à chaque session
  jusqu'à epsilon_min (1% aléatoire). Au début on explore beaucoup,
  puis on exploite de plus en plus ce qu'on a appris.
"""

import json
import random
import os

# ──────────────────────────────────────────────────────────
#  Actions possibles
#  Relatives à la direction courante du serpent (défini dans board.py).
#  Pas de direction absolue ici : l'agent ne sait pas vers où va le serpent.
# ──────────────────────────────────────────────────────────
ACTIONS = ['STRAIGHT', 'LEFT', 'RIGHT']

# ──────────────────────────────────────────────────────────
#  Hyperparamètres par défaut du Q-learning
#  Ces valeurs contrôlent la vitesse et la qualité de l'apprentissage.
# ──────────────────────────────────────────────────────────

# alpha (taux d'apprentissage) : à quelle vitesse la Q-table est mise à jour.
#   - alpha=0 → l'agent n'apprend jamais (ignore les nouvelles expériences)
#   - alpha=1 → l'agent remplace complètement l'ancienne valeur (oublie)
#   - alpha=0.2 → mise à jour progressive (20% de la correction par step)
DEFAULT_ALPHA = 0.2

# gamma (facteur de réduction / discount) : importance des récompenses futures.
#   - gamma=0 → l'agent ne voit que la récompense immédiate
#   - gamma=1 → l'agent voit très loin dans le futur (mais peut diverger)
#   - gamma=0.95 → les récompenses futures valent 95% de moins à chaque step
#     (une récompense dans 10 steps vaut 0.95^10 ≈ 60% d'une récompense immédiate)
DEFAULT_GAMMA = 0.95

# epsilon (probabilité d'exploration initiale) : 1.0 = 100% aléatoire au début
DEFAULT_EPSILON = 1.0

# epsilon_min : epsilon ne descendra jamais en dessous de 1% d'exploration
# (pour garder une légère capacité d'exploration même après beaucoup d'entraînement)
DEFAULT_EPSILON_MIN = 0.01

# epsilon_decay : facteur multiplicatif appliqué à epsilon après chaque session.
#   epsilon × 0.998 → après 1000 sessions : epsilon ≈ 1.0 × 0.998^1000 ≈ 0.135
#   après 3000 sessions : ≈ 0.002 → plafonné à epsilon_min = 0.01
DEFAULT_EPSILON_DECAY = 0.998


class Agent:
    """
    Agent Q-learning pour le snake.

    La Q-table est un dictionnaire Python ordinaire :
      clé   → état encodé en string (ex. "0,1,0,0,0,1,0,0,0,1,0,0,1,0,0")
      valeur → dict {"STRAIGHT": q1, "LEFT": q2, "RIGHT": q3}

    Un état non encore rencontré est initialisé avec q=0.0 pour toutes les actions
    (l'agent est "neutre" devant une situation inconnue).
    """

    def __init__(self, alpha=DEFAULT_ALPHA, gamma=DEFAULT_GAMMA,
                 epsilon=DEFAULT_EPSILON, epsilon_min=DEFAULT_EPSILON_MIN,
                 epsilon_decay=DEFAULT_EPSILON_DECAY):
        """
        Initialise l'agent avec ses hyperparamètres.

        Paramètres :
            alpha        : taux d'apprentissage (0 < α ≤ 1)
            gamma        : facteur de réduction des récompenses futures (0 ≤ γ < 1)
            epsilon      : probabilité initiale de prendre une action aléatoire
            epsilon_min  : plancher pour epsilon (exploration minimale)
            epsilon_decay: multiplicateur d'epsilon à chaque fin de session
        """
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table : { "état_en_string" : { "action" : q_value } }
        # Vide au départ, se remplit au fur et à mesure des sessions.
        self.q_table = {}

    # ==============================================================
    #  Accès à la Q-table
    # ==============================================================

    def _state_key(self, state):
        """
        Convertit un état (tuple d'entiers) en clé string pour la Q-table.

        Exemple :
          state = (0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0)
          → clé = "0,1,0,0,0,1,0,0,0,0,0,1,0,0,0"

        Pourquoi une string ? Les tuples Python sont hashables et pourraient
        servir de clés directement. On choisit la string pour la compatibilité
        avec JSON (save/load), où les clés de dictionnaire doivent être des strings.
        """
        return ','.join(str(s) for s in state)

    def _get_q_values(self, state):
        """
        Retourne le dictionnaire {action: q_value} pour un état donné.

        Si l'état n'a jamais été rencontré, on l'initialise à 0.0 pour
        chaque action (hypothèse neutre : on ne sait pas encore).

        Cela permet de ne stocker que les états réellement rencontrés,
        contrairement à une matrice qui devrait allouer 2^15 = 32768 entrées
        dès le départ. La Q-table grandit "à la demande" (lazy initialization).
        """
        key = self._state_key(state)
        if key not in self.q_table:
            # Initialisation paresseuse : premier passage → toutes les Q-values à 0
            self.q_table[key] = {a: 0.0 for a in ACTIONS}
        return self.q_table[key]

    # ==============================================================
    #  Choix d'action (politique epsilon-greedy)
    # ==============================================================

    def choose_action(self, state, learn=True):
        """
        Choisit une action relative selon la politique epsilon-greedy.

        Si learn=True (mode entraînement) :
          - Avec probabilité epsilon → action ALÉATOIRE parmi ACTIONS
            (exploration : l'agent découvre de nouvelles situations)
          - Sinon → action avec la meilleure Q-value
            (exploitation : l'agent utilise ce qu'il a appris)

        Si learn=False (mode exploitation pure, -dontlearn) :
          - Toujours la meilleure action selon la Q-table (pas d'aléatoire).

        En cas d'ex-æquo sur la Q-value maximale :
          → choix aléatoire parmi les meilleures actions (tie-breaking)
          Cela évite de toujours préférer la même action quand plusieurs
          sont équivalentes au début de l'entraînement (toutes à 0.0).
        """
        # ── Exploration aléatoire ──
        # random.random() tire un float uniforme dans [0, 1)
        if learn and random.random() < self.epsilon:
            return random.choice(ACTIONS)

        # ── Exploitation : meilleure Q-value ──
        q_values = self._get_q_values(state)
        max_q = max(q_values.values())

        # Toutes les actions qui atteignent la Q-value maximale
        best_actions = [a for a, q in q_values.items() if q == max_q]

        # Tie-breaking : si plusieurs actions ont la même Q-value, on en choisit
        # une au hasard (évite un biais systématique vers STRAIGHT par exemple)
        return random.choice(best_actions)

    # ==============================================================
    #  Mise à jour de la Q-table (apprentissage)
    # ==============================================================

    def learn(self, state, action, reward, next_state, done):
        """
        Met à jour la Q-value pour (state, action) selon la formule de Bellman.

        Formule du Q-learning :
            Q(s, a) ← Q(s, a) + α × [cible - Q(s, a)]

        Où la cible est :
            cible = r                       si done (état terminal)
            cible = r + γ × max_a' Q(s', a')  sinon

        Développée :
            Q(s, a) ← (1 - α) × Q(s, a) + α × cible

        Interprétation :
          - old_q : notre estimation actuelle de "combien vaut (s,a)"
          - target : ce qu'on observe réellement (récompense + valeur future estimée)
          - La mise à jour "corrige" old_q vers target par un pas de taille alpha.
          - Plus alpha est grand, plus on met à jour vite (mais instabilité possible).

        Paramètres :
            state      : état AVANT l'action (tuple d'entiers)
            action     : action effectuée ('STRAIGHT', 'LEFT' ou 'RIGHT')
            reward     : récompense reçue après l'action
            next_state : état APRÈS l'action (ignoré si done=True)
            done       : True si la partie est terminée (pas d'état futur)
        """
        # Récupère (ou initialise) les Q-values pour l'état actuel
        q_values = self._get_q_values(state)
        old_q = q_values[action]

        if done:
            # Pas d'état futur → la cible est simplement la récompense immédiate
            # (le futur vaut 0 quand la partie est terminée)
            target = reward
        else:
            # On estime la valeur future avec le max des Q-values de l'état suivant
            # C'est l'hypothèse "greedy" du Q-learning : on suppose qu'on jouera
            # de façon optimale à partir de s'.
            next_q_values = self._get_q_values(next_state)
            target = reward + self.gamma * max(next_q_values.values())

        # Mise à jour incrémentale de la Q-value (règle de Bellman)
        # Si target > old_q → on augmente Q(s,a) (l'action était meilleure que prévu)
        # Si target < old_q → on diminue Q(s,a) (elle était moins bonne que prévu)
        q_values[action] = old_q + self.alpha * (target - old_q)

    # ==============================================================
    #  Décroissance d'epsilon (fin de session)
    # ==============================================================

    def decay_epsilon(self):
        """
        Réduit epsilon après chaque session d'entraînement complète.

        Formule : epsilon ← max(epsilon_min, epsilon × epsilon_decay)

        Progression typique (decay=0.998, min=0.01) :
          - Session 1    : epsilon = 1.000 (100% aléatoire)
          - Session 500  : epsilon ≈ 0.368 (37% aléatoire)
          - Session 1000 : epsilon ≈ 0.135 (13% aléatoire)
          - Session 3000 : epsilon ≈ 0.010 (1% aléatoire, plafonné)

        Pourquoi en fin de session et pas en fin de step ?
        → Chaque session est un épisode complet (naissance → mort).
          Diminuer epsilon par épisode donne à l'agent le temps d'explorer
          suffisamment dans chaque épisode avant de devenir plus gourmand.
        """
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # ==============================================================
    #  Export / Import du modèle
    # ==============================================================

    def save(self, filepath):
        """
        Sauvegarde la Q-table et les hyperparamètres dans un fichier JSON.

        Le fichier contient :
          - Les hyperparamètres (alpha, gamma, epsilon, ...) pour reprendre
            l'entraînement là où on l'a laissé avec le bon epsilon.
          - La Q-table complète : toutes les paires (état, actions) apprises.

        Format JSON : lisible par humain, facile à inspecter.
        Un modèle entraîné sur 10000 sessions a ~2200 états dans la Q-table.
        """
        # Créer le dossier parent s'il n'existe pas (ex. models/)
        dirpath = os.path.dirname(filepath)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)

        data = {
            'alpha': self.alpha,
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'epsilon_min': self.epsilon_min,
            'epsilon_decay': self.epsilon_decay,
            'q_table': self.q_table,   # Dict { "0,1,0,...": {"STRAIGHT": 1.2, ...} }
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, filepath):
        """
        Charge la Q-table et les hyperparamètres depuis un fichier JSON.

        Restaure l'état d'apprentissage complet de l'agent.
        Utilise .get() avec des valeurs par défaut pour la rétrocompatibilité
        (si un ancien fichier ne contient pas un champ, on utilise le défaut).

        ATTENTION : si le format de l'état a changé (ex. ajout d'un bit),
        les clés de l'ancienne Q-table ne correspondent plus aux nouveaux états.
        Dans ce cas, l'agent doit être réentraîné from scratch.
        """
        with open(filepath, 'r') as f:
            data = json.load(f)

        self.alpha = data.get('alpha', DEFAULT_ALPHA)
        self.gamma = data.get('gamma', DEFAULT_GAMMA)
        self.epsilon = data.get('epsilon', DEFAULT_EPSILON)
        self.epsilon_min = data.get('epsilon_min', DEFAULT_EPSILON_MIN)
        self.epsilon_decay = data.get('epsilon_decay', DEFAULT_EPSILON_DECAY)
        self.q_table = data.get('q_table', {})

    # ==============================================================
    #  Informations de debug
    # ==============================================================

    def info(self):
        """
        Retourne un résumé de l'état de l'agent pour la sidebar d'affichage.
        Affiché dans display.py section AGENT.
        """
        return (
            f"Agent Q-learning | "
            f"alpha={self.alpha} gamma={self.gamma} "
            f"epsilon={self.epsilon:.4f} | "
            f"Q-table size={len(self.q_table)}"
        )
