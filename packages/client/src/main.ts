import type { GameConfig } from '@go-life/engine';
import { buildShareLink, type ServerMessage } from '@go-life/protocol';
import { LEARNED_PLAYER_IDS } from './ai/players';
import { playerLabel, setPlayerModelInfo } from './ai/playerLabels';
import { loadModelInfo } from './ai/learned/modelInfo';
import { GameController, type ControllerEvent } from './controller';
import { NetClient, autoJoinFromUrl } from './net';
import { Renderer } from './render';
import { SpectatorController, moveView, type MoveDelay, type SpectatorEvent } from './spectator';
import { createGameUI, type GameUI, type NewGameRequest } from './ui';

/**
 * WebSocket endpoint of the Game_Server, in order of precedence:
 * the `?server=ws://host:port` query parameter, the `VITE_SERVER_URL` build setting
 * (used for hosted deployments such as Render), then port 8080 on the page's host.
 */
function serverUrl(): string {
  const isWs = (u: string | undefined): u is string => !!u && /^wss?:\/\//.test(u);
  const override = new URLSearchParams(location.search).get('server') ?? undefined;
  if (isWs(override)) return override;
  const configured = (import.meta.env?.VITE_SERVER_URL as string | undefined)?.trim();
  if (isWs(configured)) return configured;
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  return `${scheme}://${location.hostname || 'localhost'}:8080`;
}

function main(): void {
  const container = document.getElementById('app');
  if (!container) throw new Error('Missing #app element');

  const reducedMotion =
    typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

  let ui!: GameUI;
  let renderer!: Renderer;
  let joining = false;
  let reducedMotionOn = reducedMotion;

  const refreshSpectatorUI = (): void => {
    ui.updateSpectator(spectator.getState(), {
      playback: spectator.getPlayback(),
      moveDelayMs: spectator.getMoveDelay(),
      thinking: spectator.isThinking(),
      players: spectator.getPlayers(),
    });
  };

  const onSpectatorEvent = (event: SpectatorEvent): void => {
    switch (event.type) {
      case 'state': {
        if (event.previous && event.trace && !reducedMotionOn) {
          renderer.playTrace(event.previous, event.state, event.trace, () => spectator.animationDone());
          renderer.setLastMove(moveView(event.state).lastPoint);
          refreshSpectatorUI();
        } else {
          renderer.setState(event.state);
          renderer.setLastMove(moveView(event.state).lastPoint);
          refreshSpectatorUI();
          spectator.animationDone();
        }
        break;
      }
      case 'notice':
        ui.showNotice(event.message);
        break;
      case 'thinking':
      case 'playback':
        if (spectator.isActive()) refreshSpectatorUI();
        break;
    }
  };

  const spectator = new SpectatorController({ onEvent: onSpectatorEvent });

  const refreshUI = (): void => {
    if (spectator.isActive()) return;
    ui.update(controller.getState(), {
      mode: controller.getMode(),
      canUndo: controller.canUndo(),
      thinking: controller.isThinking(),
      opponentName: playerLabel(controller.getOpponent()),
      myTeam: controller.getMyTeam(),
    });
  };

  const onControllerEvent = (event: ControllerEvent): void => {
    switch (event.type) {
      case 'state':
        if (event.previous && event.trace) {
          renderer.playTrace(event.previous, event.state, event.trace);
        } else {
          renderer.setState(event.state);
        }
        renderer.setLastMove(null);
        refreshUI();
        break;
      case 'notice':
        ui.showNotice(event.message);
        break;
      case 'thinking':
        refreshUI();
        break;
    }
  };

  const net = new NetClient({
    url: serverUrl(),
    onMessage: (msg: ServerMessage) => {
      if (msg.type === 'created' || msg.type === 'joined') {
        joining = false;
        ui.hideJoinError();
        ui.setRoom({ code: msg.code, link: buildShareLink(msg.code) });
      } else if (msg.type === 'error' && joining) {
        // Join failed: show the reason and offer manual code entry (12.20, 12.21).
        joining = false;
        ui.showJoinError(msg.message);
        return;
      } else if (msg.type === 'rejected') {
        ui.showRejection(msg.reason);
        return;
      }
      controller.handleServerMessage(msg);
      refreshUI();
    },
    onGiveUp: (reason) => {
      ui.setRoom(null);
      ui.showNotice(reason);
    },
  });

  const controller = new GameController({ net, onEvent: onControllerEvent });

  const startOnline = (config: GameConfig | undefined, code: string | null): void => {
    spectator.stop();
    net.close();
    ui.setRoom(null);
    controller.startNew({ mode: 'online', ...(config ? { config } : {}) });
    if (code) {
      joining = true;
      net.join(code);
    } else {
      net.create(config);
    }
  };

  const callbacks = {
    onNewGame(req: NewGameRequest): void {
      if (req.mode === 'spectator') {
        net.close();
        ui.setRoom(null);
        ui.hideJoinError();
        controller.suspend();
        spectator.start(req.config, req.spectatorPlayers);
        return;
      }
      spectator.stop();
      net.close();
      if (req.mode === 'online' && req.online) {
        if (req.online.action === 'join') startOnline(undefined, req.online.code);
        else startOnline(req.config, null);
        return;
      }
      ui.setRoom(null);
      ui.hideJoinError();
      controller.startNew({ mode: req.mode, config: req.config, humanTeam: req.humanTeam, opponent: req.opponent });
    },
    onSpectatorPause(): void {
      spectator.pause();
    },
    onSpectatorResume(): void {
      spectator.resume();
    },
    onSpectatorStep(): void {
      spectator.step();
    },
    onSpectatorDelay(ms: MoveDelay): void {
      spectator.setMoveDelay(ms);
    },
    onSpectatorStop(): void {
      spectator.stop();
      renderer.setLastMove(null);
      renderer.setState(controller.getState());
      refreshUI();
    },
    onSpectatorRestart(): void {
      spectator.restart();
    },
    onPass(): void {
      const r = controller.pass();
      if (!r.ok) ui.showRejection(r.reason);
    },
    onResign(): void {
      const r = controller.resign();
      if (!r.ok) ui.showRejection(r.reason);
    },
    onUndo(): void {
      controller.undo();
    },
    onPreviewChange(enabled: boolean): void {
      renderer.setShowPreview(enabled);
    },
    onReducedMotionChange(enabled: boolean): void {
      reducedMotionOn = enabled;
      renderer.setReducedMotion(enabled);
    },
    onJoinCode(code: string): void {
      startOnline(undefined, code);
    },
  };

  ui = createGameUI(container, callbacks, { initialReducedMotion: reducedMotion });
  renderer = new Renderer(ui.canvas, {
    reducedMotion,
    handlers: {
      onSelect(point) {
        if (spectator.isActive()) {
          const sr = spectator.place();
          if (!sr.ok) ui.showRejection(sr.reason);
          return;
        }
        ui.clearMessages();
        const r = controller.place(point);
        if (!r.ok) ui.showRejection(r.reason);
      },
    },
  });
  window.addEventListener('resize', () => renderer.resize());
  window.addEventListener('pagehide', () => spectator.dispose());
  renderer.resize();
  renderer.setState(controller.getState());
  refreshUI();

  // Manifest-only fetch for each learned player; labels update when it arrives.
  for (const id of LEARNED_PLAYER_IDS) {
    void loadModelInfo(id).then((info) => {
      setPlayerModelInfo(id, info);
      if (!spectator.isActive()) refreshUI();
    });
  }

  // Startup: share link first, then a stored online seat, then a saved local game.
  if (autoJoinFromUrl({ join: (code) => startOnline(undefined, code) }, location.href) !== null) return;
  if (net.getSession()) {
    controller.startNew({ mode: 'online' });
    if (net.resumeStoredSession()) return;
  }
  controller.restore();
}

main();
