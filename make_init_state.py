"""
make_init_state.py — one-time setup helper
-------------------------------------------
Opens Pokémon Red in a window so YOU can play past the intro / name-entry (which
an RL agent can't navigate), then saves a PyBoy snapshot to states\\init.state.
Every training run resets to that snapshot, so the AI starts already in-game.

Just double-click "1. Make Init State.bat" (or run `python make_init_state.py`).

Controls:
    Arrow keys = move        Z = A        X = B
    ENTER = START            R-SHIFT = SELECT
    F5 = SAVE the state now (and keep playing)
    ESC or closing the window = SAVE and quit

Tip: play until you're walking around freely (ideally just after you get your
first Pokémon), then press F5 / close the window. Done.
"""

import os

import numpy as np
import pygame

import config

KEYMAP = {
    pygame.K_UP: "up", pygame.K_DOWN: "down",
    pygame.K_LEFT: "left", pygame.K_RIGHT: "right",
    pygame.K_z: "a", pygame.K_x: "b",
    pygame.K_RETURN: "start", pygame.K_RSHIFT: "select",
}

WIN_W, WIN_H = 480, 480   # the GB screen is 160x144; we upscale into this window


def save_state(pyboy, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pyboy.save_state(f)
    print(f"[make_init_state] saved -> {os.path.abspath(path)}")


def main():
    rom = config.ROM_PATH
    if not rom or not os.path.exists(rom):
        raise SystemExit(f"ROM not found at config.ROM_PATH={rom!r}. "
                         "Put PokemonRed.gb in roms\\ and set config.ROM_PATH.")
    out = config.INIT_STATE or r"states\init.state"

    from pyboy import PyBoy
    pyboy = PyBoy(rom, window="null", sound_emulated=False)
    pyboy.set_emulation_speed(0)        # we pace ourselves at 60fps below

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H + 60))
    pygame.display.set_caption("MAKE INIT STATE — play, then F5 / close to save")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16, bold=True)
    small = pygame.font.SysFont("consolas", 13)
    held, saved_flash = set(), 0

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_F5:
                    save_state(pyboy, out)
                    saved_flash = 90
                elif e.key in KEYMAP:
                    pyboy.button_press(KEYMAP[e.key])
                    held.add(e.key)
            elif e.type == pygame.KEYUP and e.key in KEYMAP:
                pyboy.button_release(KEYMAP[e.key])
                held.discard(e.key)

        pyboy.tick(1, True)

        # draw the GB screen upscaled
        frame = np.ascontiguousarray(pyboy.screen.ndarray[:, :, :3])
        surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        screen.fill((10, 10, 14))
        screen.blit(pygame.transform.scale(surf, (WIN_W, WIN_H)), (0, 0))

        # instructions strip
        l1 = "Arrows move   Z=A  X=B   ENTER=Start   R-SHIFT=Select"
        l2 = "F5 = SAVE now    |    ESC / close window = SAVE & quit"
        screen.blit(small.render(l1, True, (200, 200, 210)), (8, WIN_H + 6))
        screen.blit(small.render(l2, True, (255, 200, 90)), (8, WIN_H + 26))
        if saved_flash > 0:
            saved_flash -= 1
            txt = font.render("SAVED  states\\init.state", True, (80, 255, 120))
            screen.blit(txt, (WIN_W - txt.get_width() - 8, WIN_H + 16))

        pygame.display.flip()
        clock.tick(60)

    # save on the way out, release any held buttons, clean up
    for k in list(held):
        pyboy.button_release(KEYMAP[k])
    save_state(pyboy, out)
    pyboy.stop(save=False)
    pygame.quit()
    print("[make_init_state] Done. You can now run training:  "
          "python train.py --allow-commercial")


if __name__ == "__main__":
    main()
