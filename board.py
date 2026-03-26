"""
board.py — Module Environnement / Plateau de jeu
=================================================
Gère le plateau NxN, le placement aléatoire du serpent et des pommes,
la détection des collisions, et la logique de jeu (manger, grandir, mourir).

Actions : relatives à la direction courante du serpent.
  'STRAIGHT' — continuer tout droit
  'LEFT'     — tourner à gauche
  'RIGHT'    — tourner à droite

  Pourquoi des actions RELATIVES plutôt qu'absolues (UP/DOWN/LEFT/RIGHT) ?
  → Avec des actions absolues, l'agent peut choisir de "faire demi-tour"
    (UP alors qu'il va DOWN), ce qui le fait foncer dans son propre corps.
    Avec STRAIGHT/LEFT/RIGHT, le demi-tour est structurellement impossible :
    si le serpent va vers le bas, "STRAIGHT" = bas, "LEFT" = droite,
    "RIGHT" = gauche. Aucune de ces trois options ne le ramène vers le haut.

État : vision relative (AHEAD / LEFT / RIGHT), invariant par rotation.
  Pourquoi invariant par rotation ?
  → Si l'état encodait les directions absolues (UP/DOWN/LEFT/RIGHT), le même
    "danger devant" serait représenté par 4 états différents (un par orientation).
    L'agent devrait apprendre 4 fois la même règle "danger devant → tourner".
    Avec AHEAD/LEFT/RIGHT, un seul état suffit quelle que soit l'orientation.
    Cela divise l'espace d'états par ~4 et accélère l'apprentissage.
"""

import random

# ──────────────────────────────────────────────────────────
#  Constantes du plateau
# ──────────────────────────────────────────────────────────
BOARD_SIZE = 10   # Taille par défaut (10×10 = 100 cases)

# Symboles de la grille (utilisés dans vision et rendu terminal)
EMPTY = '0'        # Case vide
WALL = 'W'         # Bord du plateau (hors grille dans la vision)
HEAD = 'H'         # Tête du serpent (rendu terminal uniquement)
BODY = 'S'         # Corps du serpent
GREEN_APPLE = 'G'  # Pomme verte : +longueur, grosse récompense
RED_APPLE = 'R'    # Pomme rouge : -longueur, malus, peut tuer

# ──────────────────────────────────────────────────────────
#  Récompenses de base
# ──────────────────────────────────────────────────────────
# Ces valeurs définissent l'objectif principal de l'agent.
# Elles sont volontairement asymétriques : manger une pomme verte (+50)
# vaut beaucoup plus que le malus de mort (-100) ramené sur la durée.

REWARD_GREEN_APPLE = 50.0    # Manger une pomme verte → grossir d'un segment
REWARD_RED_APPLE = -20.0     # Manger une pomme rouge → rétrécir de 2 segments
REWARD_NOTHING = -1.0        # Ne rien manger : pénalité de temps pour forcer
                             # l'agent à ne pas rester immobile ou boucler
REWARD_GAME_OVER = -100.0    # Mourir (mur ou collision corps)

# ──────────────────────────────────────────────────────────
#  Reward shaping (guidage incrémental)
# ──────────────────────────────────────────────────────────
# Le Q-learning pur ne reçoit une récompense significative que quand
# le serpent mange une pomme ou meurt. Entre les deux, il ne sait pas
# s'il "va dans la bonne direction". Le reward shaping ajoute de petits
# signaux intermédiaires pour guider l'exploration sans biaiser la politique.
#
# Principe anti-exploitation : les bonus d'approche (+0.5) et malus
# d'éloignement (-0.5) sont symétriques → osciller entre deux cases
# autour d'une pomme donne 0 net. L'agent ne peut pas "tricher" en
# oscillant indéfiniment pour accumuler des points.

# Approche d'une pomme verte — bonus/malus selon la distance de Manhattan
REWARD_APPROACH_GREEN = 0.5   # On se rapproche de la pomme verte
REWARD_LEAVE_GREEN = -0.5     # On s'en éloigne (symétrique → pas d'exploitation)

# Approche d'une pomme rouge — seulement un malus (pas de bonus d'éloignement)
# Pour décourager le serpent de s'en approcher sans lui donner raison d'en fuir
REWARD_APPROACH_RED = -0.5

# Proximité d'un mur (bord du plateau) — malus pour éviter les couloirs
# La distance est calculée comme min(r, size-1-r, c, size-1-c)
# (distance au bord le plus proche en coordonnées de case)
REWARD_WALL_DIST1 = -0.3   # Tête à 1 case du bord (danger imminent)
REWARD_WALL_DIST2 = -0.1   # Tête à 2 cases du bord (attention)

# ── Détection de couloir / piège ──
# Condition (en vision relative) :
#   - gauche  immédiatement bloquée (mur ou corps à distance 1)
#   - droite  immédiatement bloquée (mur ou corps à distance 1)
#   - devant  un obstacle dans les TRAPPED_AHEAD_DIST prochaines cases
# → Le serpent est dans un couloir court : il doit faire demi-tour
#   bientôt ou mourir. Le malus est proportionnel à la durée dans
#   cet état (trapped_steps) pour inciter à sortir vite.
REWARD_TRAPPED = -0.2         # Malus de base (× trapped_steps → croissance linéaire)
REWARD_TRAPPED_CAP = -2.0     # Plafond du malus par step (évite les Q-values extrêmes)
TRAPPED_AHEAD_DIST = 5        # Seuil : "coincé" si obstacle à ≤ 5 cases devant

# ── Corps visible dans les 3 directions ──
# Si le corps est visible dans AHEAD, LEFT ET RIGHT simultanément,
# le serpent s'encercle lui-même → risque de se couper. Gros malus progressif.
REWARD_BODY_SURROUND = -0.5        # Malus de base (× surrounded_steps)
REWARD_BODY_SURROUND_CAP = -4.0    # Plafond par step

# ── Inactivité (looping sans progrès) ──
# idle_steps compte les steps depuis le dernier "bonus" (pomme verte mangée).
# Le malus démarre après IDLE_THRESHOLD steps et grossit à chaque step
# supplémentaire, pour décourager les boucles improductives.
IDLE_THRESHOLD = 30           # Steps sans pomme verte avant activation du malus
REWARD_IDLE = -0.1            # Malus par step au-delà du seuil
REWARD_IDLE_CAP = -2.0        # Plafond du malus d'inactivité

# Quand idle_steps atteint ce seuil, le runner (snake.py) force un mouvement
# aléatoire sûr pour briser la boucle. C'est un mécanisme externe, pas
# géré dans board.py — il est importé dans snake.py.
IDLE_RANDOM_THRESHOLD = 50

# ──────────────────────────────────────────────────────────
#  Directions absolues
#  Vecteur de déplacement (delta_row, delta_col) pour chaque direction.
#  La grille est indexée (row, col) depuis le coin haut-gauche :
#    UP    → row diminue  (-1, 0)
#    DOWN  → row augmente (+1, 0)
#    LEFT  → col diminue  (0, -1)
#    RIGHT → col augmente (0, +1)
# ──────────────────────────────────────────────────────────
DIRECTIONS = {
    'UP': (-1, 0),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
    'RIGHT': (0, 1),
}

# Direction opposée — utilisée pour initialiser current_direction après
# _place_snake() (le corps s'étend en dir_name, la tête va en sens inverse)
OPPOSITE = {
    'UP': 'DOWN', 'DOWN': 'UP',
    'LEFT': 'RIGHT', 'RIGHT': 'LEFT',
}

# ──────────────────────────────────────────────────────────
#  Table de conversion : action relative → direction absolue
#
#  Lecture : RELATIVE_TO_ABS[direction_courante][action_relative]
#            donne la direction absolue à suivre.
#
#  Exemple : serpent va vers le haut (UP), action 'LEFT'
#            → RELATIVE_TO_ABS['UP']['LEFT'] = 'LEFT' (absolu)
#
#  Construction logique :
#    Si tu vas UP et tu tournes LEFT, tu te retrouves à aller LEFT.
#    Si tu vas RIGHT et tu tournes LEFT, tu te retrouves à aller UP.
#    (imaginer un agent face au nord qui tourne à sa gauche = face à l'ouest)
# ──────────────────────────────────────────────────────────
RELATIVE_TO_ABS = {
    'UP':    {'STRAIGHT': 'UP',    'LEFT': 'LEFT',  'RIGHT': 'RIGHT'},
    'RIGHT': {'STRAIGHT': 'RIGHT', 'LEFT': 'UP',    'RIGHT': 'DOWN'},
    'DOWN':  {'STRAIGHT': 'DOWN',  'LEFT': 'RIGHT', 'RIGHT': 'LEFT'},
    'LEFT':  {'STRAIGHT': 'LEFT',  'LEFT': 'DOWN',  'RIGHT': 'UP'},
}

# ──────────────────────────────────────────────────────────
#  Table de vision relative : quelle direction absolue correspond
#  à AHEAD / LEFT / RIGHT selon la direction courante ?
#
#  Identique à RELATIVE_TO_ABS mais avec des clés différentes
#  (AHEAD au lieu de STRAIGHT) pour rendre le code plus lisible
#  quand on parle de "voir" plutôt que de "se déplacer".
# ──────────────────────────────────────────────────────────
VISION_REL = {
    'UP':    {'AHEAD': 'UP',    'LEFT': 'LEFT',  'RIGHT': 'RIGHT'},
    'RIGHT': {'AHEAD': 'RIGHT', 'LEFT': 'UP',    'RIGHT': 'DOWN'},
    'DOWN':  {'AHEAD': 'DOWN',  'LEFT': 'RIGHT', 'RIGHT': 'LEFT'},
    'LEFT':  {'AHEAD': 'LEFT',  'LEFT': 'DOWN',  'RIGHT': 'UP'},
}


class Board:
    """
    Représente le plateau de jeu.
    - Grille de size × size cases.
    - 2 pommes vertes, 1 pomme rouge, serpent de longueur initiale 3.
    - Fournit la vision relative (get_state) et applique les actions relatives (step).
    - Calcule les récompenses de base et le reward shaping à chaque step.
    """

    def __init__(self, board_size=BOARD_SIZE):
        # Taille du plateau (configurable via -board-size en ligne de commande)
        self.size = board_size

        # Corps du serpent : liste de tuples (row, col), tête en premier.
        # Ex : [(3,5), (3,4), (3,3)] = tête en (3,5), corps dans les 2 suivants.
        self.snake = []

        # Liste des positions des pommes vertes (généralement 2 en permanence)
        self.green_apples = []

        # Position de la pomme rouge (None si pas encore placée)
        self.red_apple = None

        # Drapeau fin de partie (collision mur ou corps)
        self.game_over = False

        # Compteur total de steps joués dans cette session
        self.steps = 0

        # Longueur maximale atteinte (= score de la session)
        self.max_length = 0

        # Direction absolue courante de la tête (UP/DOWN/LEFT/RIGHT)
        # Initialisée dans _place_snake(), nécessaire pour RELATIVE_TO_ABS
        self.current_direction = 'RIGHT'

        # ── Compteurs pour le reward shaping ──
        # Ces compteurs s'incrémentent quand la condition est vraie,
        # et se remettent à 0 dès qu'elle devient fausse.
        # Cela crée un malus "progressif" : plus on reste dans la situation,
        # plus le malus augmente (jusqu'au plafond CAP).

        self.trapped_steps = 0     # Steps consécutifs en situation de piège/couloir
        self.surrounded_steps = 0  # Steps consécutifs entouré de corps (3 directions)
        self.idle_steps = 0        # Steps consécutifs sans pomme verte (anti-looping)

        # Lance le reset initial pour placer le serpent et les pommes
        self._reset()

    # ==============================================================
    #  Initialisation / Reset
    #  Appelé entre chaque session d'entraînement (pas chaque step).
    # ==============================================================

    def _reset(self):
        """Remet le plateau à zéro pour une nouvelle partie."""
        self.game_over = False
        self.steps = 0

        # Remet à zéro les compteurs de reward shaping
        # (important : les situations de la partie précédente ne doivent
        # pas contaminer la nouvelle)
        self.trapped_steps = 0
        self.surrounded_steps = 0
        self.idle_steps = 0

        # Placement du serpent en position aléatoire
        self._place_snake()

        # Réinitialisation des pommes
        self.green_apples = []
        self.red_apple = None
        self._spawn_green_apple()   # 1ère pomme verte
        self._spawn_green_apple()   # 2ème pomme verte (toujours 2 en jeu)
        self._spawn_red_apple()

        # max_length démarre à la longueur initiale (3)
        self.max_length = len(self.snake)

    def reset(self):
        """Interface publique — appelée par snake.py entre les sessions."""
        self._reset()

    # ==============================================================
    #  Placement des éléments sur le plateau
    # ==============================================================

    def _free_cells(self):
        """
        Retourne la liste de toutes les cases libres (non occupées).
        Utilisée pour placer les pommes aléatoirement sans chevauchement.
        """
        # On crée un set des positions occupées pour la recherche O(1)
        occupied = set(self.snake)
        occupied.update(self.green_apples)
        if self.red_apple is not None:
            occupied.add(self.red_apple)
        return [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) not in occupied
        ]

    def _place_snake(self):
        """
        Place le serpent de longueur 3 à une position et orientation aléatoires.

        Logique : on tire une direction au hasard (ex. RIGHT = (0,+1)).
        La tête est placée aléatoirement. Les 2 segments de corps
        s'étendent dans cette direction (head + 1×dir, head + 2×dir).
        On vérifie que tout reste dans les limites du plateau.

        current_direction est l'opposé de dir_name :
          - Si le corps s'étend vers RIGHT, le serpent "regarde" vers LEFT.
            Non. Reconsidérons : si (dr,dc) est la direction d'extension
            du corps derrière la tête, la tête va dans la direction OPPOSÉE.
          - Ex : corps en (3,5),(3,6),(3,7) → extension vers RIGHT (+col)
                 → tête se déplace vers LEFT → current_direction = LEFT.
            Attendu ? Non, en réalité le serpent glisse vers RIGHT
            (la tête est en (3,5) et les cases suivantes sont à droite).
            Donc la tête va vers la direction OPPOSÉE à l'extension.
        """
        while True:
            # Tirage d'une direction pour l'extension du corps
            dir_name, (dr, dc) = random.choice(list(DIRECTIONS.items()))

            # Position aléatoire de la tête
            head_r = random.randint(0, self.size - 1)
            head_c = random.randint(0, self.size - 1)

            body = [(head_r, head_c)]
            valid = True

            # On construit 2 segments de corps derrière la tête
            for i in range(1, 3):
                nr = head_r + dr * i
                nc = head_c + dc * i
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    body.append((nr, nc))
                else:
                    valid = False   # Corps hors plateau → on recommence
                    break

            if valid and len(set(body)) == 3:  # Pas de doublon
                self.snake = body
                # La tête se déplace dans la direction opposée à l'extension
                self.current_direction = OPPOSITE[dir_name]
                return

    def _spawn_green_apple(self):
        """Place une pomme verte sur une case libre au hasard."""
        free = self._free_cells()
        if free:
            self.green_apples.append(random.choice(free))

    def _spawn_red_apple(self):
        """Place la pomme rouge sur une case libre au hasard."""
        free = self._free_cells()
        if free:
            self.red_apple = random.choice(free)

    # ==============================================================
    #  Vision du serpent
    # ==============================================================

    def get_vision(self):
        """
        Calcule la vision dans les 4 directions absolues depuis la tête.
        Retourne { 'UP': [...], 'DOWN': [...], 'LEFT': [...], 'RIGHT': [...] }

        Chaque liste (= "rayon") contient les symboles vus depuis la tête
        jusqu'au mur inclus, du plus proche au plus loin :
          ex. ['G', '0', '0', 'W'] = pomme verte à 1 case, 2 cases vides, puis mur.

        Symboles possibles dans un rayon :
          - BODY ('S') : segment du corps (la queue ne compte pas)
          - GREEN_APPLE ('G')
          - RED_APPLE ('R')
          - EMPTY ('0')
          - WALL ('W') : toujours le dernier élément

        Guard contre snake vide : si le serpent n'existe plus (mort après
        pommes rouges), on retourne {direction: [WALL]} pour éviter une
        IndexError dans get_state() ou les helpers shaping.
        """
        # Guard : snake vide après mort par pommes rouges
        if not self.snake:
            return {d: [WALL] for d in DIRECTIONS}

        head_r, head_c = self.snake[0]

        # Set des positions du corps (sans la tête) pour la recherche O(1)
        body_set = set(self.snake[1:])

        vision = {}
        for direction, (dr, dc) in DIRECTIONS.items():
            ray = []
            r, c = head_r + dr, head_c + dc   # 1ère case dans cette direction

            # Parcourir les cases jusqu'au bord du plateau
            while 0 <= r < self.size and 0 <= c < self.size:
                if (r, c) in body_set:
                    ray.append(BODY)
                elif (r, c) in self.green_apples:
                    ray.append(GREEN_APPLE)
                elif (r, c) == self.red_apple:
                    ray.append(RED_APPLE)
                else:
                    ray.append(EMPTY)
                r += dr
                c += dc

            # Le mur est toujours le dernier élément du rayon
            ray.append(WALL)
            vision[direction] = ray

        return vision

    def get_state(self):
        """
        Construit l'état (= observation) fourni à l'agent.

        Format : tuple de 15 entiers binaires (0 ou 1).
        Structure : 5 bits × 3 directions relatives (AHEAD, LEFT, RIGHT).

        Par direction relative, 5 bits :
          Index 0 — danger    : mur ou corps immédiatement à distance 1
                                (ray[0] est WALL ou BODY)
          Index 1 — green     : pomme verte visible dans ce rayon
                                (peu importe la distance)
          Index 2 — red       : pomme rouge visible dans ce rayon
          Index 3 — wall_near : mur à distance exactement 1
                                (len(ray)-1 == 1, car WALL est en dernière position,
                                 donc si le mur est à 1 case, ray = [WALL], longueur 1)
          Index 4 — body_near : corps à distance 2
                                (ray[1] == BODY, la 2e case dans ce rayon est du corps)

        Pourquoi wall_near = (len(ray) - 1) == 1 ?
          len(ray) = distance au mur + 1 (le mur lui-même est inclus).
          Si ray = ['W'], len=1 → mur à distance 0... mais ce cas est
          capturé par danger=1 (ray[0]==WALL).
          Si ray = ['0','W'], len=2 → mur à distance 1 → wall_near=1.
          (len-1 == 1 est équivalent à "distance au mur == 1")

        Total : 5×3 = 15 bits → 2^15 = 32 768 états théoriques maximum.
        En pratique, beaucoup sont impossibles, la Q-table est donc petite.

        Invariant par rotation : AHEAD/LEFT/RIGHT sont définis par rapport
        à la direction courante via VISION_REL. Un "danger devant" est
        toujours encoded de la même façon quelle que soit l'orientation absolue.
        """
        vision = self.get_vision()
        state_parts = []

        # Récupère la table de mapping pour la direction courante
        # Ex : si current_direction = 'RIGHT', rel_map = {'AHEAD':'RIGHT','LEFT':'UP','RIGHT':'DOWN'}
        rel_map = VISION_REL[self.current_direction]

        for rel_dir in ['AHEAD', 'LEFT', 'RIGHT']:
            # Récupère le rayon absolu correspondant à cette direction relative
            ray = vision[rel_map[rel_dir]]

            # Bit 0 — Danger immédiat (mur ou corps à distance 1)
            danger = 1 if ray[0] in (WALL, BODY) else 0

            # Bit 1 — Pomme verte visible dans ce rayon (quelle distance)
            green = 1 if GREEN_APPLE in ray else 0

            # Bit 2 — Pomme rouge visible dans ce rayon
            red = 1 if RED_APPLE in ray else 0

            # Bit 3 — Mur à exactement 1 case (lookahead, anticiper les coins)
            # len(ray) - 1 = nombre de cases avant le mur
            wall_near = 1 if (len(ray) - 1) == 1 else 0

            # Bit 4 — Corps à distance 2 (lookahead, éviter de se coincer)
            # ray[1] est la 2ème case du rayon (si elle existe)
            body_near = 1 if (len(ray) >= 2 and ray[1] == BODY) else 0

            state_parts.extend([danger, green, red, wall_near, body_near])

        # Retourne un tuple (immuable, hashable → peut servir de clé de dictionnaire)
        return tuple(state_parts)

    # ==============================================================
    #  Application d'une action relative
    # ==============================================================

    def step(self, relative_action):
        """
        Applique une action relative ('STRAIGHT', 'LEFT', 'RIGHT').
        Met à jour le plateau et retourne (reward, done).

        Étapes :
          1. Convertir l'action relative en direction absolue
          2. Calculer la nouvelle position de la tête
          3. Détecter les collisions (mur, corps)
          4. Mettre à jour le serpent (insert tête, pop queue)
          5. Gérer les pommes (manger → grossir/rétrécir)
          6. Calculer la récompense = base + shaping
        """
        # Si la partie est déjà terminée, ne rien faire
        if self.game_over:
            return 0.0, True

        # ── Étape 1 : Résolution relative → absolue ──
        # Ex : direction='RIGHT', action='LEFT' → abs='UP'
        abs_action = RELATIVE_TO_ABS[self.current_direction][relative_action]

        self.steps += 1
        head_r, head_c = self.snake[0]
        dr, dc = DIRECTIONS[abs_action]
        new_head = (head_r + dr, head_c + dc)

        # ── Étape 2 : Distances avant déplacement (pour shaping) ──
        # On mesure les distances AVANT de bouger, pour comparer après
        # et savoir si on s'est rapproché ou éloigné des pommes.
        old_dist_green = self._min_dist_green((head_r, head_c))
        old_dist_red = self._dist_red((head_r, head_c))

        # ── Étape 3a : Collision avec le mur ──
        nr, nc = new_head
        if nr < 0 or nr >= self.size or nc < 0 or nc >= self.size:
            self.game_over = True
            self.current_direction = abs_action  # Mise à jour pour cohérence
            return REWARD_GAME_OVER, True

        # ── Étape 3b : Collision avec le corps ──
        # Note : le demi-tour est structurellement impossible avec des actions
        # relatives (STRAIGHT/LEFT/RIGHT), donc new_head ne peut pas être
        # la 2ème case du corps (celle juste derrière la tête).
        if new_head in self.snake:
            self.game_over = True
            self.current_direction = abs_action
            return REWARD_GAME_OVER, True

        # ── Étape 4 : Mise à jour de la direction et déplacement ──
        self.current_direction = abs_action

        # Insérer la nouvelle tête en premier (le corps "suit")
        self.snake.insert(0, new_head)

        # ── Étape 5a : Manger une pomme verte ──
        if new_head in self.green_apples:
            self.green_apples.remove(new_head)
            self._spawn_green_apple()   # Respawn immédiat d'une pomme verte
            self.max_length = max(self.max_length, len(self.snake))

            # Reset inactivité : on vient de marquer un "progrès"
            self.idle_steps = 0

            # On NE pop pas la queue → le serpent grandit d'un segment
            # La récompense pure, sans shaping (pomme = événement majeur)
            return REWARD_GREEN_APPLE, False

        # ── Étape 5b : Manger une pomme rouge ──
        if new_head == self.red_apple:
            self.red_apple = None
            self._spawn_red_apple()

            # On pop d'abord la queue (déplacement normal)
            self.snake.pop()

            # Puis on pop un segment supplémentaire → le serpent perd 2 de longueur
            if len(self.snake) > 0:
                self.snake.pop()

            # Si le serpent est réduit à 0 → mort
            if len(self.snake) == 0:
                self.game_over = True
                return REWARD_GAME_OVER, True

            return REWARD_RED_APPLE, False

        # ── Étape 5c : Mouvement normal (pas de pomme) ──
        # On retire la queue pour simuler le déplacement (longueur constante)
        self.snake.pop()

        # Récompense de base : pénalité de temps (force l'agent à aller chercher des pommes)
        reward = REWARD_NOTHING

        # ── Étape 6 : Reward shaping ──
        # Chaque helper retourne un float (0.0 si non applicable)
        reward += self._shaping_green(new_head, old_dist_green)   # Approche pomme verte
        reward += self._shaping_red(new_head, old_dist_red)       # Approche pomme rouge
        reward += self._shaping_wall(new_head)                    # Proximité bord
        reward += self._shaping_body_surround()                   # Encerclement par corps
        reward += self._shaping_trapped()                         # Couloir/piège

        # Incrémenter idle_steps avant de calculer le malus d'inactivité
        # (idle est reset uniquement quand on mange une pomme verte)
        self.idle_steps += 1
        reward += self._shaping_idle()

        return reward, False

    # ==============================================================
    #  Helpers reward shaping
    #  Chaque méthode est responsable d'UNE composante du shaping.
    # ==============================================================

    @staticmethod
    def _manhattan(a, b):
        """Distance de Manhattan entre deux cases (row,col)."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _min_dist_green(self, pos):
        """
        Distance de Manhattan au plus proche pomme verte depuis pos.
        Retourne -1 si aucune pomme verte n'existe (cas rare en théorie).
        """
        if not self.green_apples:
            return -1
        return min(self._manhattan(pos, g) for g in self.green_apples)

    def _dist_red(self, pos):
        """
        Distance de Manhattan à la pomme rouge depuis pos.
        Retourne -1 si pas de pomme rouge (n'arrive pas normalement).
        """
        if self.red_apple is None:
            return -1
        return self._manhattan(pos, self.red_apple)

    def _shaping_green(self, new_head, old_dist):
        """
        Bonus si la nouvelle tête est plus proche d'une pomme verte,
        malus si elle s'en éloigne.

        Symétrie intentionnelle (+0.5 / -0.5) :
          → osciller entre deux cases = 0 net → pas d'exploitation possible.
          → aller tout droit vers une pomme = +0.5 par step.
        """
        new_dist = self._min_dist_green(new_head)

        # Si aucune pomme verte n'existe (before ou after), pas de shaping
        if old_dist < 0 or new_dist < 0:
            return 0.0

        if new_dist < old_dist:    # On se rapproche
            return REWARD_APPROACH_GREEN
        if new_dist > old_dist:    # On s'éloigne
            return REWARD_LEAVE_GREEN
        return 0.0                 # Même distance (déplacement latéral)

    def _shaping_red(self, new_head, old_dist):
        """
        Malus si on s'approche de la pomme rouge.
        Pas de bonus si on s'en éloigne (asymétrique intentionnel).
        """
        new_dist = self._dist_red(new_head)
        if old_dist < 0 or new_dist < 0:
            return 0.0
        if new_dist < old_dist:    # On se rapproche de la pomme rouge
            return REWARD_APPROACH_RED
        return 0.0

    def _shaping_wall(self, head):
        """
        Malus incrémental selon la proximité au bord du plateau.
        wall_dist = distance minimale au bord le plus proche
          = min(row, size-1-row, col, size-1-col)
        Encourage le serpent à rester au centre, loin des murs.
        """
        r, c = head
        wall_dist = min(r, self.size - 1 - r, c, self.size - 1 - c)
        if wall_dist <= 1:
            return REWARD_WALL_DIST1   # -0.3 : danger imminent
        if wall_dist == 2:
            return REWARD_WALL_DIST2   # -0.1 : vigilance
        return 0.0                     # Centre du plateau : pas de malus

    def _is_trapped(self):
        """
        Détecte si le serpent est dans un couloir / cul-de-sac.

        Condition (vision relative) :
          - gauche  à distance 1 : mur ou corps (= bloquée)
          - droite  à distance 1 : mur ou corps (= bloquée)
          - devant  : un obstacle (mur ou corps) dans les prochaines
                      TRAPPED_AHEAD_DIST cases

        Interprétation : le serpent ne peut pas sortir latéralement,
        et l'espace devant lui est limité → risque de cul-de-sac.
        """
        vision = self.get_vision()
        rel_map = VISION_REL[self.current_direction]

        ray_left = vision[rel_map['LEFT']]
        ray_right = vision[rel_map['RIGHT']]
        ray_ahead = vision[rel_map['AHEAD']]

        # La case immédiate à gauche doit être bloquée
        if ray_left[0] not in (WALL, BODY):
            return False

        # La case immédiate à droite doit être bloquée
        if ray_right[0] not in (WALL, BODY):
            return False

        # Il faut un obstacle (mur ou corps) dans les N prochaines cases devant
        # next() retourne l'index + 1 du premier obstacle, ou inf si aucun
        ahead_dist = next(
            (i + 1 for i, s in enumerate(ray_ahead) if s in (WALL, BODY)),
            float('inf')
        )
        return ahead_dist <= TRAPPED_AHEAD_DIST

    def _shaping_idle(self):
        """
        Malus incrémental après IDLE_THRESHOLD steps sans pomme verte.

        Formule : max(REWARD_IDLE × (idle_steps - IDLE_THRESHOLD), REWARD_IDLE_CAP)
          → 0.0 tant qu'on reste sous le seuil
          → -0.1 au 31ème step, -0.2 au 32ème, etc.
          → plafonné à -2.0 (pour ne pas exploser les Q-values)

        Pourquoi ? Pour briser les boucles : le serpent qui tourne en rond
        sans manger de pomme accumule un malus croissant, ce qui le pousse
        à explorer de nouvelles trajectoires.
        """
        extra = self.idle_steps - IDLE_THRESHOLD
        if extra <= 0:
            return 0.0
        return max(REWARD_IDLE * extra, REWARD_IDLE_CAP)

    def _is_body_surrounded(self):
        """
        Retourne True si le corps est visible dans les 3 directions
        relatives (AHEAD, LEFT, RIGHT) avant le mur.

        Condition : BODY présent dans chaque rayon (quelle que soit la distance).
        Indique que le serpent "s'encercle" lui-même et risque de se couper.
        """
        vision = self.get_vision()
        rel_map = VISION_REL[self.current_direction]

        for rel_dir in ('AHEAD', 'LEFT', 'RIGHT'):
            ray = vision[rel_map[rel_dir]]
            # Si au moins une direction n'a pas de corps visible → pas encerclé
            if BODY not in ray:
                return False
        return True

    def _shaping_body_surround(self):
        """
        Gros malus progressif tant que le corps est visible dans les
        3 directions simultanément (le serpent s'encercle).

        Logique identique à _shaping_trapped : malus × durée, plafonné.
        Pas de bonus à la sortie — le fait de ne plus être encerclé
        ne mérite pas de récompense (c'est l'état normal).
        """
        if self._is_body_surrounded():
            self.surrounded_steps += 1
            malus = REWARD_BODY_SURROUND * self.surrounded_steps
            return max(malus, REWARD_BODY_SURROUND_CAP)
        else:
            # Reset du compteur dès qu'une direction est dégagée
            self.surrounded_steps = 0
            return 0.0

    def _shaping_trapped(self):
        """
        Reward shaping pour la détection de piège/couloir.
        Malus linéaire croissant à chaque step coincé.

        Pas de bonus à la sortie (supprimé après analyse : le bonus
        créait un comportement parasitaire où l'agent cherchait à
        entrer/sortir des pièges pour grinder le bonus).
        """
        if self._is_trapped():
            self.trapped_steps += 1
            malus = REWARD_TRAPPED * self.trapped_steps
            return max(malus, REWARD_TRAPPED_CAP)
        else:
            self.trapped_steps = 0
            return 0.0

    # ==============================================================
    #  Actions sûres (anti-suicide forcé depuis snake.py)
    # ==============================================================

    def get_safe_actions(self):
        """
        Retourne la liste des actions relatives qui ne tuent pas
        immédiatement le serpent (pas de mur ni de corps à distance 1).

        Utilisé par snake.py pour le mouvement aléatoire forcé :
        quand idle_steps ≥ IDLE_RANDOM_THRESHOLD, on force un mouvement
        aléatoire parmi les actions sûres pour briser la boucle sans
        tuer le serpent.

        Retourne [] si toutes les actions mènent à la mort (cas rare :
        serpent dans un cul-de-sac total). Dans ce cas, snake.py laisse
        l'agent choisir (il mourra de toute façon).
        """
        if not self.snake:
            return []

        head_r, head_c = self.snake[0]
        safe = []

        for action in ('STRAIGHT', 'LEFT', 'RIGHT'):
            # Convertir l'action relative en direction absolue
            abs_dir = RELATIVE_TO_ABS[self.current_direction][action]
            dr, dc = DIRECTIONS[abs_dir]
            nr, nc = head_r + dr, head_c + dc

            # Vérifier que la case cible est dans le plateau et pas dans le corps
            if 0 <= nr < self.size and 0 <= nc < self.size:
                if (nr, nc) not in self.snake:
                    safe.append(action)

        return safe

    # ==============================================================
    #  Affichage terminal (debug / mode -visual on en terminal)
    # ==============================================================

    def render_terminal(self):
        """Affiche le plateau dans le terminal (grille ASCII)."""
        body_set = set(self.snake[1:])
        head = self.snake[0] if self.snake else None

        print('+' + '-' * self.size + '+')
        for r in range(self.size):
            row_str = '|'
            for c in range(self.size):
                pos = (r, c)
                if pos == head:
                    row_str += HEAD
                elif pos in body_set:
                    row_str += BODY
                elif pos in self.green_apples:
                    row_str += GREEN_APPLE
                elif pos == self.red_apple:
                    row_str += RED_APPLE
                else:
                    row_str += EMPTY
            row_str += '|'
            print(row_str)
        print('+' + '-' * self.size + '+')

    def print_vision(self):
        """
        Affiche la vision absolue dans le terminal (conforme au sujet).
        Format : une ligne par direction avec les symboles vus.
        """
        vision = self.get_vision()
        for direction in ['UP', 'DOWN', 'LEFT', 'RIGHT']:
            ray = vision[direction]
            print(f"  {direction:5s}: {' '.join(ray)}")
        print(f"  Dir   : {self.current_direction}")
