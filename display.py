"""
display.py — Module Affichage graphique (Pygame)
=================================================
Fenêtre Pygame avec lobby animé, rendu de jeu enrichi (dégradé serpent,
overlay succès), sidebar de statistiques, et écran de résultats final.

Flux d'utilisation depuis snake.py :
  1. Display.__init__()   → création de la fenêtre
  2. show_lobby()         → écran de démarrage (bloque jusqu'à ENTRÉE/ESPACE)
  3. [boucle sessions] render() → dessin d'un frame de jeu
  4. show_results()       → écran de résultats final (bloque jusqu'à touche)
  5. close()              → fermeture propre de Pygame
"""

import pygame
import sys
import math

# ──────────────────────────────────────────────────────────
#  Constantes d'affichage
# ──────────────────────────────────────────────────────────
CELL_SIZE = 50          # Taille d'une case en pixels (grille de jeu)
SIDEBAR_WIDTH = 300     # Largeur du panneau latéral en pixels

# FPS selon le mode de vitesse
FPS_SLOW = 5    # Lent : 5 frames/s → on voit chaque mouvement
FPS_FAST = 30   # Rapide : 30 frames/s → apprentissage accéléré
FPS_ULTRA = 0   # Ultra : pas de limitation → vitesse max (limité par CPU)

# ── Palettes de couleurs (R, G, B) ──
COLOR_BG = (15, 15, 25)              # Fond sombre quasi-noir
COLOR_GRID = (28, 28, 45)            # Lignes de la grille (légèrement visibles)
COLOR_SNAKE_HEAD = (60, 230, 255)    # Tête du serpent : cyan vif
COLOR_SNAKE_BODY_START = (0, 170, 230)  # Corps proche de la tête : bleu clair
COLOR_SNAKE_BODY_END = (0, 70, 130)    # Queue : bleu foncé
COLOR_GREEN_APPLE = (60, 220, 60)    # Pomme verte
COLOR_RED_APPLE = (230, 55, 55)      # Pomme rouge
COLOR_TEXT = (195, 195, 215)         # Texte principal (gris clair bluté)
COLOR_TEXT_DIM = (110, 110, 135)     # Texte secondaire (gris plus sombre)
COLOR_SIDEBAR = (10, 10, 20)         # Fond de la sidebar (plus sombre que BG)
COLOR_ACCENT = (60, 230, 255)        # Couleur d'accentuation (titres, lignes)
COLOR_SEPARATOR = (35, 35, 60)       # Lignes de séparation dans la sidebar


class Display:
    """
    Gère la fenêtre Pygame et tous les écrans du jeu :
      - Écran lobby avant le démarrage
      - Affichage du jeu avec panneau de statistiques (sidebar)
      - Écran de résultats en fin de toutes les sessions
    """

    def __init__(self, board_size=10, initial_speed='slow'):
        """
        Initialise Pygame et crée la fenêtre principale.

        La fenêtre est divisée en deux zones :
          - Zone de jeu (gauche) : board_size × CELL_SIZE pixels de côté
          - Sidebar (droite)     : SIDEBAR_WIDTH pixels de large

        Paramètres :
            board_size    : nombre de cellules par côté du plateau
            initial_speed : 'slow', 'fast' ou 'ultra'
        """
        self.board_size = board_size
        self.cell_size = CELL_SIZE

        # Dimensions de la zone de jeu en pixels
        self.grid_width = board_size * CELL_SIZE    # Ex: 10×50 = 500px
        self.grid_height = board_size * CELL_SIZE

        # Dimensions totales de la fenêtre
        self.width = self.grid_width + SIDEBAR_WIDTH   # Ex: 500 + 300 = 800px
        self.height = max(self.grid_height, 500)       # Au moins 500px de haut

        # Mode de vitesse courante (modifiable avec les touches 1/2/3 pendant le jeu)
        self.fps_mode = initial_speed

        # Historique des longueurs max par session → utilisé pour le graphique
        self.score_history = []

        # ── Initialisation Pygame ──
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Learn2Slither — Snake RL")
        self.clock = pygame.time.Clock()   # Pour limiter le FPS

        # Polices de caractères (monospace pour l'alignement des stats)
        self.font = pygame.font.SysFont("monospace", 15)           # Petite
        self.font_med = pygame.font.SysFont("monospace", 18)       # Moyenne
        self.font_big = pygame.font.SysFont("monospace", 22, bold=True)   # Grande
        self.font_title = pygame.font.SysFont("monospace", 34, bold=True) # Titre

    # ==============================================================
    #  Gestion du FPS
    # ==============================================================

    def get_fps(self):
        """
        Retourne le FPS cible selon le mode courant.
        FPS_ULTRA = 0 signifie "pas de limitation" → vitesse CPU max.
        """
        if self.fps_mode == 'fast':
            return FPS_FAST
        if self.fps_mode == 'ultra':
            return FPS_ULTRA
        return FPS_SLOW   # 'slow' par défaut

    # ==============================================================
    #  Écran Lobby
    # ==============================================================

    def show_lobby(self, model_path=None, sessions=1,
                   board_size=10, dontlearn=False):
        """
        Affiche l'écran de démarrage animé.
        Bloque jusqu'à ce que l'utilisateur appuie sur ENTRÉE ou ESPACE.

        Animations :
          - Titre avec pulsation de luminosité (effet de "battement")
          - Texte de démarrage clignotant (alternance visible/invisible)

        Affiche les informations de configuration :
          - Nombre de sessions, taille du plateau, mode, modèle chargé
          - Contrôles disponibles pendant la partie
        """
        tick = 0   # Compteur de frames pour les animations

        while True:
            # ── Gestion des événements ──
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        return   # Démarrer le jeu
                    if event.key == pygame.K_ESCAPE:
                        pygame.quit()
                        sys.exit()

            # ── Rendu de l'écran de lobby ──
            self.screen.fill(COLOR_BG)
            self._draw_bg_pattern()   # Grille de fond subtile

            # Centre de la fenêtre
            cx = self.width // 2
            cy = self.height // 2

            # ── Titre animé (pulsation de luminosité) ──
            # math.sin(tick × 0.04) oscille entre -1 et 1
            # pulse oscille entre 0.88 et 1.00 → variation subtile de luminosité
            pulse = 0.88 + 0.12 * math.sin(tick * 0.04)
            tc = tuple(int(c * pulse) for c in COLOR_ACCENT)
            title = self.font_title.render("LEARN2SLITHER", True, tc)
            self.screen.blit(
                title, (cx - title.get_width() // 2, cy - 160)
            )

            # Sous-titre fixe
            sub = self.font_med.render(
                "Snake Reinforcement Learning", True, COLOR_TEXT_DIM
            )
            self.screen.blit(sub, (cx - sub.get_width() // 2, cy - 110))

            # Ligne de séparation horizontale
            self._hline(cx, cy - 85, 220)

            # ── Informations de configuration ──
            mode = "Exploitation" if dontlearn else "Apprentissage"
            model_label = model_path or "Nouveau modele"
            info_lines = [
                f"Sessions  : {sessions}",
                f"Plateau   : {board_size}x{board_size}",
                f"Mode      : {mode}",
                f"Modele    : {model_label}",
            ]
            for i, line in enumerate(info_lines):
                surf = self.font.render(line, True, COLOR_TEXT)
                self.screen.blit(surf, (cx - 150, cy - 55 + i * 24))

            self._hline(cx, cy + 45, 220)

            # ── Contrôles ──
            ctrl_lines = [
                "Controles pendant la partie :",
                "  1 = lent    2 = rapide    3 = ultra",
                "  S = basculer mode pas-a-pas",
            ]
            for i, line in enumerate(ctrl_lines):
                color = COLOR_ACCENT if i == 0 else COLOR_TEXT_DIM
                surf = self.font.render(line, True, color)
                self.screen.blit(surf, (cx - 170, cy + 60 + i * 22))

            # ── Texte clignotant "appuyer pour démarrer" ──
            # (tick // 28) % 2 → alterne entre 0 et 1 toutes les 28 frames
            if (tick // 28) % 2 == 0:
                blink = self.font_med.render(
                    "ENTREE  /  ESPACE  pour demarrer",
                    True, COLOR_ACCENT
                )
                self.screen.blit(
                    blink, (cx - blink.get_width() // 2, cy + 150)
                )

            pygame.display.flip()
            self.clock.tick(60)   # Le lobby tourne toujours à 60 FPS
            tick += 1

    # ==============================================================
    #  Écran Résultats
    # ==============================================================

    def show_results(self, stats):
        """
        Affiche l'écran de résultats après la fin de toutes les sessions.
        Bloque jusqu'à ce que l'utilisateur appuie sur n'importe quelle touche.

        Affiche :
          - Nombre de sessions, longueur max, durée max, taille Q-table
          - Liste des succès débloqués pendant les sessions
          - Graphique de l'historique des longueurs par session
        """
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    return   # N'importe quelle touche → quitter

            self.screen.fill(COLOR_BG)
            self._draw_bg_pattern()

            cx = self.width // 2
            cy = self.height // 2

            # ── Titre ──
            title = self.font_title.render("RESULTATS", True, COLOR_ACCENT)
            self.screen.blit(title, (cx - title.get_width() // 2, cy - 185))
            self._hline(cx, cy - 150, 220)

            # ── Statistiques numériques ──
            result_lines = [
                f"Sessions      : {stats.get('total_sessions', 0)}",
                f"Longueur max  : {stats.get('best_length', 0)}",
                f"Duree max     : {stats.get('best_duration', 0)} pas",
                f"Q-table       : {stats.get('q_table_size', 0)} etats",
            ]
            for i, line in enumerate(result_lines):
                surf = self.font_med.render(line, True, COLOR_TEXT)
                self.screen.blit(surf, (cx - 165, cy - 120 + i * 32))

            # ── Graphique des scores ──
            # Affiché seulement si on a au moins 2 points de données
            if len(self.score_history) > 1:
                chart_x = cx - 190
                chart_y = cy + 85
                self._draw_score_chart(chart_x, chart_y, 380, 75)

            self._hline(cx, cy + 175, 220)
            end = self.font_med.render(
                "Appuyez sur une touche pour quitter",
                True, COLOR_TEXT_DIM
            )
            self.screen.blit(end, (cx - end.get_width() // 2, cy + 185))

            pygame.display.flip()
            self.clock.tick(30)

    # ==============================================================
    #  Rendu principal du jeu
    #  Appelé à chaque step depuis run_session() dans snake.py
    # ==============================================================

    def render(self, board, session_info=None,
               agent_info=None, action=None):
        """
        Dessine un frame complet : fond, grille, pommes, serpent, sidebar.

        Ordre de rendu (du bas vers le haut, Pygame dessine par-dessus) :
          1. Fond (fill + grille)
          2. Pommes
          3. Corps du serpent (avec dégradé de couleur)
          4. Tête du serpent
          5. Overlay succès (si actif)
          6. Sidebar
          7. flip() → affichage à l'écran

        La vitesse est gérée en interne : clock.tick(fps) bloque
        jusqu'à ce que le temps écoulé depuis le dernier frame
        soit ≥ 1/fps secondes.
        """
        # ── Gestion des événements clavier ──
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                # Touches 1/2/3 : changement de vitesse en temps réel
                if event.key == pygame.K_1:
                    self.fps_mode = 'slow'
                elif event.key == pygame.K_2:
                    self.fps_mode = 'fast'
                elif event.key == pygame.K_3:
                    self.fps_mode = 'ultra'

        # ── Rendu de la grille ──
        self.screen.fill(COLOR_BG)
        self._draw_grid()

        # ── Rendu des pommes ──
        for pos in board.green_apples:
            self._draw_apple(pos, COLOR_GREEN_APPLE)
        if board.red_apple is not None:
            self._draw_apple(board.red_apple, COLOR_RED_APPLE)

        # ── Rendu du serpent avec dégradé de couleur ──
        # La tête est plus claire, la queue est plus sombre.
        # Effet visuel : on voit immédiatement où est la tête et dans quel sens
        # le serpent se déplace.
        if board.snake:
            n = max(len(board.snake), 1)   # Évite la division par zéro

            # Corps : du segment 1 (derrière la tête) jusqu'à la queue
            for idx, seg in enumerate(board.snake[1:], 1):
                # t va de 1/n (juste derrière la tête) à 1 (queue)
                # → interpolation linéaire entre BODY_START et BODY_END
                t = idx / n
                col = self._lerp(
                    COLOR_SNAKE_BODY_START, COLOR_SNAKE_BODY_END, t
                )
                self._draw_cell(seg, col)

            # Tête : dessinée en dernier pour être au-dessus du corps
            # head=True → coins plus arrondis et padding plus petit → plus visible
            self._draw_cell(board.snake[0], COLOR_SNAKE_HEAD, head=True)

        # ── Sidebar ──
        self._draw_sidebar(board, session_info, agent_info, action)

        # ── Affichage à l'écran ──
        pygame.display.flip()

        # ── Limitation du FPS ──
        fps = self.get_fps()
        if fps > 0:
            self.clock.tick(fps)   # Bloque si on va trop vite (FPS_SLOW ou FPS_FAST)
        # Si fps == 0 (ultra) : pas de limitation → vitesse max

    # ==============================================================
    #  Dessin des éléments de jeu
    # ==============================================================

    def _draw_grid(self):
        """
        Dessine les lignes horizontales et verticales de la grille.
        Ces lignes servent de guide visuel pour délimiter les cases.
        """
        # Lignes horizontales (une par ligne de cases + la bordure basse)
        for r in range(self.board_size + 1):
            y = r * self.cell_size
            pygame.draw.line(
                self.screen, COLOR_GRID, (0, y), (self.grid_width, y)
            )
        # Lignes verticales (une par colonne de cases + la bordure droite)
        for c in range(self.board_size + 1):
            x = c * self.cell_size
            pygame.draw.line(
                self.screen, COLOR_GRID, (x, 0), (x, self.grid_height)
            )

    def _draw_cell(self, pos, color, head=False):
        """
        Dessine un segment du serpent (tête ou corps) dans la case 'pos'.

        La tête a un padding plus petit (3px vs 5px) → rectangle plus grand
        → visuellement plus proéminente que le corps.
        Les coins arrondis (border_radius) donnent un aspect plus doux.

        pos = (row, col) → coordonnées en pixels = (col×cell_size, row×cell_size)
        (attention : row = y, col = x en Pygame)
        """
        row, col = pos
        pad = 3 if head else 5   # Padding intérieur en pixels

        # pygame.Rect(x, y, width, height)
        rect = pygame.Rect(
            col * self.cell_size + pad,       # x = colonne → horizontal
            row * self.cell_size + pad,       # y = ligne → vertical
            self.cell_size - 2 * pad,         # largeur
            self.cell_size - 2 * pad,         # hauteur
        )
        radius = 8 if head else 4   # Rayon des coins arrondis (plus rond pour la tête)
        pygame.draw.rect(self.screen, color, rect, border_radius=radius)

    def _draw_apple(self, pos, color):
        """
        Dessine une pomme sous forme de cercle avec un reflet blanc.
        Le reflet est positionné en haut à gauche du cercle, simulant
        un éclairage venant du coin supérieur gauche.
        """
        row, col = pos
        # Centre de la case en pixels
        cx = col * self.cell_size + self.cell_size // 2
        cy = row * self.cell_size + self.cell_size // 2
        r = self.cell_size // 2 - 6   # Rayon de la pomme (un peu plus petit que la case)

        # Cercle principal de la couleur de la pomme
        pygame.draw.circle(self.screen, color, (cx, cy), r)

        # Reflet : cercle plus clair (interpolation 55% vers le blanc)
        # positionné à r/3 pixels en haut-gauche du centre, rayon = r/3
        hl = self._lerp(color, (255, 255, 255), 0.55)
        pygame.draw.circle(
            self.screen, hl, (cx - r // 3, cy - r // 3), r // 3
        )

    # ==============================================================
    #  Sidebar (panneau latéral de statistiques)
    # ==============================================================

    def _draw_sidebar(self, board, session_info, agent_info, action):
        """
        Dessine le panneau latéral à droite de la grille de jeu.

        Sections (de haut en bas) :
          PARTIE  : longueur courante, max, steps, dernière action
          SESSION : numéro de session, best_length, best_duration
          AGENT   : epsilon, taille Q-table, hyperparamètres
          VITESSE : mode de vitesse courant + rappel des touches
          SUCCES  : liste des succès débloqués (si au moins un)
          Graphique mini en bas de sidebar (si ≥ 2 sessions jouées)
        """
        sx = self.grid_width   # Coordonnée X gauche de la sidebar

        # ── Fond de la sidebar ──
        pygame.draw.rect(
            self.screen, COLOR_SIDEBAR,
            (sx, 0, SIDEBAR_WIDTH, self.height)
        )
        # Ligne de séparation verticale entre la grille et la sidebar
        pygame.draw.line(
            self.screen, COLOR_ACCENT, (sx, 0), (sx, self.height), 2
        )

        # Position courante d'écriture (x fixe, y incrémenté à chaque ligne)
        x = sx + 15
        y = 15
        right = sx + SIDEBAR_WIDTH - 15   # Bord droit pour les lignes de séparation

        # Titre de la sidebar
        title = self.font_big.render("Learn2Slither", True, COLOR_ACCENT)
        self.screen.blit(title, (x, y))
        y += 32
        pygame.draw.line(
            self.screen, COLOR_SEPARATOR, (x, y), (right, y)
        )
        y += 10

        # ── Section PARTIE (état courant de la partie) ──
        self._sb_section("PARTIE", x, y)
        y += 22
        lines_game = [
            f"Longueur  : {len(board.snake)}",    # Longueur courante
            f"Max len   : {board.max_length}",     # Longueur max dans cette session
            f"Pas       : {board.steps}",           # Nombre de steps joués
            f"Action    : {action or '-'}",         # Dernière action de l'agent
        ]
        for line in lines_game:
            self.screen.blit(self.font.render(line, True, COLOR_TEXT), (x, y))
            y += 19
        y += 4
        pygame.draw.line(
            self.screen, COLOR_SEPARATOR, (x, y), (right, y)
        )
        y += 8

        # ── Section SESSION (statistiques inter-sessions) ──
        if session_info:
            self._sb_section("SESSION", x, y)
            y += 22
            sess_lines = [
                (f"Num       : "
                 f"{session_info.get('current', '?')}"
                 f"/{session_info.get('total', '?')}"),
                f"Best len  : {session_info.get('best_len', 0)}",
                f"Best dur  : {session_info.get('best_dur', 0)}",
            ]
            for line in sess_lines:
                self.screen.blit(
                    self.font.render(line, True, COLOR_TEXT), (x, y)
                )
                y += 19
            y += 4
            pygame.draw.line(
                self.screen, COLOR_SEPARATOR, (x, y), (right, y)
            )
            y += 8

        # ── Section AGENT (état de l'agent Q-learning) ──
        # agent.info() retourne une string avec " | " comme séparateur.
        # On la découpe pour l'afficher sur plusieurs lignes.
        if agent_info:
            self._sb_section("AGENT", x, y)
            y += 22
            for part in agent_info.split(' | '):
                self.screen.blit(
                    self.font.render(part.strip(), True, COLOR_TEXT), (x, y)
                )
                y += 19
            y += 4
            pygame.draw.line(
                self.screen, COLOR_SEPARATOR, (x, y), (right, y)
            )
            y += 8

        # ── Section VITESSE (rappel des touches) ──
        speed_label = {
            'slow': 'Lent   (1)',
            'fast': 'Rapide (2)',
            'ultra': 'Ultra  (3)',
        }.get(self.fps_mode, self.fps_mode)
        self._sb_section("VITESSE [1/2/3]", x, y)
        y += 22
        self.screen.blit(
            self.font.render(speed_label, True, COLOR_TEXT), (x, y)
        )
        y += 19

        # ── Mini graphique en bas de la sidebar ──
        # Affiché seulement si on a au moins 2 points de données
        if len(self.score_history) > 1:
            chart_y = self.height - 100
            pygame.draw.line(
                self.screen, COLOR_SEPARATOR,
                (x, chart_y - 18), (right, chart_y - 18)
            )
            self._draw_score_chart(x, chart_y, SIDEBAR_WIDTH - 30, 80)

    def _sb_section(self, label, x, y):
        """
        Dessine un titre de section dans la sidebar (texte accentué).
        Utilisé pour les en-têtes "PARTIE", "SESSION", "AGENT", etc.
        """
        surf = self.font.render(label, True, COLOR_ACCENT)
        self.screen.blit(surf, (x, y))

    # ==============================================================
    #  Graphique des scores
    # ==============================================================

    def _draw_score_chart(self, x, y, w, h):
        """
        Dessine un mini-graphique linéaire des longueurs par session.

        Axes :
          - Axe X : numéro de session (de gauche à droite)
          - Axe Y : longueur maximale atteinte (de bas en haut)

        Chaque point est normalisé par rapport au maximum historique
        pour remplir toute la hauteur disponible.

        Le graphique relie les points avec des lignes (polyline).
        """
        # Rectangle de fond du graphique
        pygame.draw.rect(self.screen, (18, 18, 35), (x, y, w, h))
        pygame.draw.rect(self.screen, COLOR_SEPARATOR, (x, y, w, h), 1)

        # Label "Historique" centré au-dessus du graphique
        label = self.font.render("Historique", True, COLOR_TEXT_DIM)
        self.screen.blit(label, (x + w // 2 - label.get_width() // 2, y - 16))

        hist = self.score_history
        n = len(hist)
        if n < 2:
            return   # Pas assez de données pour tracer une ligne

        # Valeur maximale pour la normalisation (évite la division par zéro)
        max_score = max(hist) or 1

        # Tracer une ligne entre chaque paire de points consécutifs
        for i in range(1, n):
            # Coordonnée X : répartition uniforme sur la largeur
            x1 = x + (i - 1) * (w - 2) // (n - 1)
            x2 = x + i * (w - 2) // (n - 1)

            # Coordonnée Y : normalisée, inversée (0 en bas, max en haut)
            # y + h - 2 = bas du graphique (score 0)
            # y + 2     = haut du graphique (score max)
            y1 = y + h - 2 - int(hist[i - 1] / max_score * (h - 4))
            y2 = y + h - 2 - int(hist[i] / max_score * (h - 4))

            pygame.draw.line(self.screen, COLOR_ACCENT, (x1, y1), (x2, y2), 2)

    # ==============================================================
    #  Mode pas-à-pas
    # ==============================================================

    def wait_for_step(self):
        """
        Attend qu'une touche soit pressée pour avancer d'un step.
        Utilisé en mode -step-by-step.

        Les touches 1/2/3 changent la vitesse sans avancer.
        Toute autre touche (ou clic souris) avance d'un step.

        Retourne True quand l'utilisateur a avancé
        (la valeur de retour n'est pas utilisée dans snake.py).
        """
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_1:
                        self.fps_mode = 'slow'
                    elif event.key == pygame.K_2:
                        self.fps_mode = 'fast'
                    elif event.key == pygame.K_3:
                        self.fps_mode = 'ultra'
                    else:
                        return True   # N'importe quelle autre touche → avancer
                if event.type == pygame.MOUSEBUTTONDOWN:
                    return True       # Clic souris → avancer
            self.clock.tick(30)   # 30 FPS pendant l'attente (économie CPU)

    # ==============================================================
    #  Utilitaires graphiques
    # ==============================================================

    def _draw_bg_pattern(self):
        """
        Dessine une grille de fond subtile pour les écrans lobby et résultats.
        Les lignes sont plus sombres que le fond (légèrement visibles).
        Pas utilisé pendant le jeu (la grille de cases est différente).
        """
        for r in range(0, self.height, 40):
            pygame.draw.line(
                self.screen, (20, 20, 36), (0, r), (self.width, r)
            )
        for c in range(0, self.width, 40):
            pygame.draw.line(
                self.screen, (20, 20, 36), (c, 0), (c, self.height)
            )

    def _hline(self, cx, y, half_w):
        """
        Dessine une ligne horizontale centrée sur cx, de largeur 2×half_w.
        Utilisée comme séparateur visuel dans les écrans lobby et résultats.
        """
        pygame.draw.line(
            self.screen, COLOR_ACCENT,
            (cx - half_w, y), (cx + half_w, y), 1
        )

    @staticmethod
    def _lerp(c1, c2, t):
        """
        Interpolation linéaire entre deux couleurs RGB.

        Formule : c_résultat[i] = c1[i] + (c2[i] - c1[i]) × t
          - t=0   → retourne exactement c1
          - t=1   → retourne exactement c2
          - t=0.5 → retourne le mélange à 50%

        Utilisée pour :
          - Le dégradé du corps du serpent (BODY_START → BODY_END)
          - Le reflet des pommes (couleur_pomme → blanc)
        """
        return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))

    @staticmethod
    def check_quit():
        """
        Vérifie si l'utilisateur a fermé la fenêtre.
        Méthode utilitaire (non utilisée en interne, disponible pour debug).
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

    @staticmethod
    def close():
        """Ferme proprement Pygame. Appelée par snake.py en fin de programme."""
        pygame.quit()
