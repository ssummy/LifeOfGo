import type { GameConfig } from '@go-life/engine';
import { buildShareLink, type ServerMessage } from '@go-life/protocol';
import { GameController, type ControllerEvent } from './controller';
import { NetClient, autoJoinFromUrl } from './net';
import { Renderer } from './render';
import { createGameUI, type GameUI, type NewGameRequest } from './ui';

/** WebSocket endpoint of the Game_Server. Override with `?server=ws://host:port`. */
function serverUrl(): string {
  const override = new URLSearchParams(location.search).get('server');
  if (override && /^wss?:\/\//.test(override)) return override;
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

  const refreshUI = (): void => {
    ui.update(controller.getState(), {
      mode: controller.getMode(),
      canUndo: controller.canUndo(),
      thinking: controller.isThinking(),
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
      net.close();
      if (req.mode === 'online' && req.online) {
        if (req.online.action === 'join') startOnline(undefined, req.online.code);
        else startOnline(req.config, null);
        return;
      }
      ui.setRoom(null);
      ui.hideJoinError();
      controller.startNew({ mode: req.mode, config: req.config, humanTeam: req.humanTeam });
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
        ui.clearMessages();
        const r = controller.place(point);
        if (!r.ok) ui.showRejection(r.reason);
      },
    },
  });
  window.addEventListener('resize', () => renderer.resize());
  renderer.resize();
  renderer.setState(controller.getState());
  refreshUI();

  // Startup: share link first, then a stored online seat, then a saved local game.
  if (autoJoinFromUrl({ join: (code) => startOnline(undefined, code) }, location.href) !== null) return;
  if (net.getSession()) {
    controller.startNew({ mode: 'online' });
    if (net.resumeStoredSession()) return;
  }
  controller.restore();
}

main();
