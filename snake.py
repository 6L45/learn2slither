#!/usr/bin/env python3
"""
snake.py — Point d'entrée principal du projet Learn2Slither
============================================================
Gère le parsing des arguments en ligne de commande, orchestre
les sessions d'entraînement, et coordonne les modules board,
agent et display.

Architecture générale :
  board.py  → environnement (plateau, règles, récompenses)
  agent.py  → cerveau (Q-learning, choix d'action, apprentissage)
  display.py → interface graphique (Pygame)
  snake.py  → chef d'orchestre (boucle principale, CLI)

Usage :
    python snake.py [options]

Options :
    -sessions N       Nombre de sessions d'entraînement (défaut: 1)
    -save PATH        Sauvegarder le modèle entraîné dans PATH
    -load PATH        Charger un modèle pré-entraîné depuis PATH
    -visual on|off    Activer/désactiver l'affichage graphique
    -dontlearn        Désactiver l'apprentissage (exploitation seule)
    -step-by-step     Mode pas-à-pas
    -speed slow|fast|ultra  Vitesse d'affichage (défaut: slow)
    -board-size N     Taille du plateau NxN (défaut: 10)

Exemples :
    python snake.py -sessions 100 -save models/100sess.txt -visual off
    python snake.py -load models/100sess.txt -dontlearn -visual on
    python snake.py -visual on -step-by-step -load models/1000sess.txt
"""

import sys
import os

# Import du module random avec un alias pour éviter les conflits de noms
# (board.py et agent.py importent aussi random dans leur espace de noms)
import random as _random

from board import Board, IDLE_RANDOM_THRESHOLD
from agent import Agent
from display import Display


# ──────────────────────────────────────────────────────────
#  Parsing des arguments en ligne de commande
# ──────────────────────────────────────────────────────────

def parse_args(argv):
    """
    Parse les arguments et retourne un dictionnaire d'options.

    On implémente notre propre parser (plutôt qu'argparse) pour garder
    le format "-option valeur" avec un seul tiret, comme demandé par le sujet.

    Le dictionnaire 'args' contient les valeurs par défaut. Chaque argument
    en ligne de commande écrase la valeur correspondante.
    """
    # Valeurs par défaut de tous les paramètres
    args = {
        'sessions': 1,        # Une seule session par défaut (pour tester)
        'save': None,         # Pas de sauvegarde par défaut
        'load': None,         # Pas de chargement par défaut (nouveau modèle)
        'visual': True,       # Affichage graphique activé par défaut
        'dontlearn': False,   # On apprend par défaut
        'step_by_step': False,# Mode pas-à-pas désactivé par défaut
        'speed': 'slow',      # 5 FPS par défaut (pour observer l'apprentissage)
        'board_size': 10,     # Plateau 10×10 par défaut
    }

    i = 0
    while i < len(argv):
        arg = argv[i]

        if arg == '-sessions':
            i += 1
            args['sessions'] = int(argv[i])

        elif arg == '-save':
            i += 1
            args['save'] = argv[i]

        elif arg == '-load':
            i += 1
            args['load'] = argv[i]

        elif arg == '-visual':
            i += 1
            # Accepte 'on' ou 'off' (insensible à la casse)
            args['visual'] = argv[i].lower() == 'on'

        elif arg == '-dontlearn':
            # Flag sans valeur : sa présence suffit
            args['dontlearn'] = True

        elif arg == '-step-by-step':
            args['step_by_step'] = True

        elif arg == '-speed':
            i += 1
            args['speed'] = argv[i].lower()

        elif arg == '-board-size':
            i += 1
            args['board_size'] = int(argv[i])

        else:
            # Option inconnue → afficher l'aide et quitter
            print(f"Option inconnue : {arg}")
            print(__doc__)
            sys.exit(1)

        i += 1

    return args


# ──────────────────────────────────────────────────────────
#  Boucle principale d'une session de jeu
# ──────────────────────────────────────────────────────────

def run_session(board, agent, display, visual, step_by_step,
                learn, session_info):
    """
    Exécute une session de jeu complète (de la naissance du serpent
    jusqu'au game over ou à la limite de steps).

    Retourne (max_length, total_steps) pour les statistiques.

    La boucle RL standard est :
      1. Observer l'état s
      2. Choisir une action a
      3. Appliquer l'action → obtenir récompense r et état suivant s'
      4. Mettre à jour Q(s, a)
      5. s ← s' et recommencer jusqu'à done=True

    Ici on ajoute un mécanisme anti-boucle :
      Si idle_steps ≥ IDLE_RANDOM_THRESHOLD, on force un mouvement
      aléatoire sûr pour briser la boucle. C'est une heuristique externe
      qui contourne les situations où l'agent est "bloqué" dans un pattern
      répétitif sans progresser vers une pomme.
    """
    # Réinitialise le plateau pour cette session (nouveau serpent, nouvelles pommes)
    board.reset()

    # Limite de steps pour éviter les sessions infinies.
    # size×size×20 = 10×10×20 = 2000 steps pour un plateau 10×10.
    # Un serpent optimal de longueur 99 sur un plateau 10×10 ne peut pas
    # survivre plus de ~1000 steps → 2000 est largement suffisant.
    max_steps = board.size * board.size * 20

    while not board.game_over and board.steps < max_steps:

        # ── Étape 1 : Observer l'état actuel ──
        # État relatif encodé en tuple de 15 bits (voir board.get_state())
        state = board.get_state()

        # ── Étape 2 : Choisir une action ──
        # Mécanisme anti-boucle : si l'agent n'a pas mangé de pomme depuis
        # IDLE_RANDOM_THRESHOLD steps, on force un mouvement aléatoire sûr.
        if board.idle_steps >= IDLE_RANDOM_THRESHOLD:
            safe = board.get_safe_actions()
            if safe:
                # On choisit parmi les actions qui ne tuent pas immédiatement
                action = _random.choice(safe)
                # Reset du compteur : le mouvement forcé compte comme un "repart"
                board.idle_steps = 0
            else:
                # Toutes les actions tuent → l'agent choisit quand même
                # (il mourra de toute façon)
                action = agent.choose_action(state, learn=learn)
        else:
            # Choix normal par politique epsilon-greedy de l'agent
            action = agent.choose_action(state, learn=learn)

        # ── Étape 3a : Affichage terminal (vision + action choisie) ──
        # Uniquement en mode visuel (verbose terminal pour le debug)
        if visual:
            board.print_vision()
            print(f"  Action : {action}")
            print()

        # ── Étape 3b : Appliquer l'action sur le plateau ──
        # board.step() retourne (reward, done)
        reward, done = board.step(action)

        # ── Étape 3c : Nouvel état après l'action ──
        # Si done=True, le serpent est peut-être vide (mort par pommes rouges).
        # Dans ce cas, board.get_state() pourrait lever une IndexError.
        # On réutilise l'ancien état comme next_state (peu importe, done=True
        # signifie qu'il n'y a pas de futur → next_state est ignoré dans learn()).
        next_state = board.get_state() if not done else state

        # ── Étape 4 : Mise à jour de la Q-table ──
        if learn:
            agent.learn(state, action, reward, next_state, done)

        # ── Étape 5 : Affichage graphique Pygame ──
        if visual and display is not None:
            display.render(
                board,
                session_info=session_info,
                agent_info=agent.info(),
                action=action,
            )
            # Mode pas-à-pas : on attend une touche avant de continuer
            if step_by_step:
                display.wait_for_step()

    # Retourne les métriques de la session pour les statistiques globales
    return board.max_length, board.steps


# ──────────────────────────────────────────────────────────
#  Point d'entrée
# ──────────────────────────────────────────────────────────

def main():
    """
    Fonction principale : parse les arguments, initialise les
    modules, lance les sessions, sauvegarde le modèle.
    """
    args = parse_args(sys.argv[1:])

    # ── Initialisation de l'agent ──
    # Nouveau modèle vide par défaut, ou chargement d'un modèle existant.
    agent = Agent()
    if args['load']:
        if not os.path.isfile(args['load']):
            print(f"Erreur : fichier introuvable '{args['load']}'")
            sys.exit(1)
        agent.load(args['load'])
        print(f"Load trained model from {args['load']}")

    # ── Initialisation du plateau ──
    board = Board(board_size=args['board_size'])

    # ── Initialisation de l'affichage ──
    # display reste None si -visual off → pas de dépendance à Pygame dans ce cas.
    display = None
    if args['visual']:
        display = Display(
            board_size=args['board_size'],
            initial_speed=args['speed'],
        )
        # Écran de lobby : attend que l'utilisateur appuie sur ENTRÉE/ESPACE
        display.show_lobby(
            model_path=args['load'],
            sessions=args['sessions'],
            board_size=args['board_size'],
            dontlearn=args['dontlearn'],
        )

    # ── Mode apprentissage ou exploitation seule ──
    # -dontlearn → epsilon=0 implicitement (mais on laisse l'epsilon du modèle chargé)
    # On passe simplement learn=False à run_session() qui le transmet à agent.choose_action()
    learn = not args['dontlearn']
    if args['dontlearn']:
        print("Mode exploitation uniquement (pas d'apprentissage)")

    # ── Boucle des sessions ──
    total_sessions = args['sessions']
    best_length = 0     # Meilleure longueur atteinte sur toutes les sessions
    best_duration = 0   # Plus longue partie (en steps) sur toutes les sessions

    print(
        f"Démarrage de {total_sessions} session(s) d'entraînement..."
    )
    print(
        f"Taille du plateau : {args['board_size']}x{args['board_size']}"
    )
    print()

    for session in range(1, total_sessions + 1):
        # Dictionnaire d'infos transmis à display.render() pour la sidebar
        session_info = {
            'current': session,
            'total': total_sessions,
            'best_len': best_length,
            'best_dur': best_duration,
        }

        # Lance une session complète et récupère les métriques
        max_len, duration = run_session(
            board, agent, display,
            visual=args['visual'],
            step_by_step=args['step_by_step'],
            learn=learn,
            session_info=session_info,
        )

        # Mise à jour des records
        best_length = max(best_length, max_len)
        best_duration = max(best_duration, duration)

        # Historique pour le graphique dans la sidebar / écran de résultats
        if display is not None:
            display.score_history.append(max_len)

        # Décroissance d'epsilon à la fin de chaque session (si on apprend)
        # → Moins d'exploration au fil des sessions, plus d'exploitation
        if learn:
            agent.decay_epsilon()

        # ── Affichage terminal du résumé ──
        # On n'affiche pas toutes les sessions si leur nombre est grand :
        # on affiche environ 20 lignes, réparties uniformément.
        show = (
            total_sessions <= 20
            or session % max(1, total_sessions // 20) == 0
            or session == total_sessions  # Toujours afficher la dernière
        )
        if show:
            print(
                f"Session {session:>6}/{total_sessions} | "
                f"max_len={max_len:>3} duration={duration:>4} | "
                f"best_len={best_length:>3} "
                f"best_dur={best_duration:>4} | "
                f"epsilon={agent.epsilon:.4f} | "
                f"Q-table={len(agent.q_table)}"
            )

    # ── Résumé final dans le terminal ──
    print()
    print(
        f"Game over, max length = {best_length}, "
        f"max duration = {best_duration}"
    )

    # ── Sauvegarde du modèle ──
    # Le modèle est sauvegardé APRÈS toutes les sessions (pas entre chaque).
    if args['save']:
        agent.save(args['save'])
        print(f"Save learning state in {args['save']}")

    # ── Écran de résultats ──
    # Affiché uniquement si l'affichage graphique est actif.
    # Bloque jusqu'à ce que l'utilisateur appuie sur une touche.
    if display is not None:
        display.show_results({
            'total_sessions': total_sessions,
            'best_length': best_length,
            'best_duration': best_duration,
            'q_table_size': len(agent.q_table),
        })
        display.close()


if __name__ == '__main__':
    main()
