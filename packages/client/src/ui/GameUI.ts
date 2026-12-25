import { DEFAULT_CONFIG } from '@go-life/engine';
import type { GameConfig, GameState, Team } from '@go-life/engine';
import { copyShareLink, createJoinErrorView, showSelectableLink } from '../net/shareJoin';
import type { JoinErrorView } from '../net/shareJoin';
import {
  configToFormValues,
  parseConfigForm,
  rejectionMessage,
  resultView,
  rulesSummary,
} from './format';
import type { ConfigField, ConfigFormValues } from './format';
import { MOVE_DELAYS_MS, controlsFor, moveView } from '../spectator/spectatorModel';
import type { MoveDelay, Playback } from '../spectator/spectatorModel';
import { DEFAULT_PLAYER, PLAYER_IDS, resolvePlayer } from '../ai/players';
import { onPlayerLabelsChange, playerLabel, setupNote } from '../ai/playerLabels';
import type { PlayerId } from '../ai/players';
import type { SpectatorPlayers } from '../spectator/SpectatorController';

export type UIMode = 'local' | 'single' | 'online' | 'spectator';

export interface NewGameRequest {
  mode: UIMode;
  /** Human team in single-player mode (11.2). */
  humanTeam: Team;
  /** Validated config. For an online join the creator's config applies instead (13.6). */
  config: GameConfig;
  /** Computer opponent in single-player mode. */
  opponent: PlayerId;
  /** Computer player per side in spectator mode. */
  spectatorPlayers: SpectatorPlayers;
  /** Online only: create a room, or join with a manually entered code (12.21). */
  online?: { action: 'create' } | { action: 'join'; code: string };
}

export interface UICallbacks {
  onNewGame(req: NewGameRequest): void;
  onPass(): void;
  onResign(): void;
  onUndo(): void;
  onPreviewChange(enabled: boolean): void;
  onReducedMotionChange(enabled: boolean): void;
  /** Manual room code entered after a join error (12.20, 12.21). */
  onJoinCode(code: string): void;
  /** Spectator controls (5, 6, 7, 8). Optional so non-spectator wiring keeps working. */
  onSpectatorPause?(): void;
  onSpectatorResume?(): void;
  onSpectatorStep?(): void;
  onSpectatorDelay?(ms: MoveDelay): void;
  onSpectatorStop?(): void;
  onSpectatorRestart?(): void;
}

/** Spectator facts the view needs that are not part of GameState. */
export interface SpectatorViewContext {
  playback: Playback;
  moveDelayMs: MoveDelay;
  thinking: boolean;
  /** Computer player for each side. */
  players: SpectatorPlayers;
}

/** Controller facts the view needs that are not part of GameState. */
export interface UIContext {
  mode: UIMode;
  canUndo: boolean;
  thinking: boolean;
  /** Display name of the computer opponent. */
  opponentName: string;
  /** Online seat, or null. */
  myTeam: Team | null;
}

export interface GameUIOptions {
  doc?: Document;
  initialReducedMotion?: boolean;
  initialPreview?: boolean;
  /** Which element receives the board canvas. */
  config?: GameConfig;
}

export interface GameUI {
  readonly root: HTMLElement;
  readonly canvas: HTMLCanvasElement;
  /** Updates controls, result panel, and rules text from the game state. */
  update(state: GameState, ctx: UIContext): void;
  /** Spectator view: controls from `controlsFor`, status from `moveView`, result when finished. */
  updateSpectator(state: GameState, ctx: SpectatorViewContext): void;
  /** Shows a rejection message for an engine or controller reason (2.4, 7.3). */
  showRejection(reason: string): void;
  /** Shows a general notice. */
  showNotice(message: string): void;
  clearMessages(): void;
  /** Displays the room code and Share_Link with a copy control, or hides them when null (12.16). */
  setRoom(room: { code: string; link: string } | null): void;
  /** Shows a join error and the manual code entry (12.20). */
  showJoinError(message: string): void;
  hideJoinError(): void;
  /** The config last accepted by the form. */
  getConfig(): GameConfig;
}

const STYLE = `
.gl-app{display:flex;flex-wrap:wrap;gap:16px;font-family:sans-serif;max-width:1000px;margin:0 auto;padding:8px}
.gl-board{flex:1 1 360px;min-width:280px}
.gl-board canvas{width:100%;aspect-ratio:1/1.05;display:block}
.gl-side{flex:1 1 280px;display:flex;flex-direction:column;gap:12px}
.gl-side fieldset{border:1px solid #bbb;border-radius:4px}
.gl-side label{display:block;margin:4px 0}
.gl-field-error{color:#b00020;font-size:.85em;margin:0}
.gl-message{min-height:1.4em;margin:0}
.gl-message[data-kind="error"]{color:#b00020}
.gl-controls button{margin-right:6px}
.gl-result{border:2px solid #333;padding:8px}
.gl-result table{border-collapse:collapse}
.gl-result th,.gl-result td{padding:2px 8px;text-align:right}
.gl-result th:first-child,.gl-result td:first-child{text-align:left}
.share-link-fallback{width:100%}
.gl-preview-legend{margin:0;padding-left:1.2em;font-size:.85em;color:#444}
`;

const FIELDS: ReadonlyArray<{
  key: ConfigField;
  label: string;
  type: 'select' | 'number';
  options?: ReadonlyArray<[string, string]>;
  step?: string;
}> = [
  { key: 'size', label: 'Board size', type: 'select', options: [['9', '9x9'], ['13', '13x13'], ['19', '19x19']] },
  { key: 'komi', label: 'Komi', type: 'number', step: '0.5' },
  { key: 'lifeActivationTurn', label: 'Life activation turn (1 to 50)', type: 'number', step: '1' },
  { key: 'borderRuleGraceTurns', label: 'Border rule grace turns (0 to 100)', type: 'number', step: '1' },
  {
    key: 'repetitionRule',
    label: 'Repetition rule',
    type: 'select',
    // The border rule is an unimplemented stub in the engine, so it is not offered.
    options: [['positional-superko', 'Positional superko']],
  },
];

export function createGameUI(container: HTMLElement, callbacks: UICallbacks, options: GameUIOptions = {}): GameUI {
  const doc = options.doc ?? container.ownerDocument;
  const make = <K extends keyof HTMLElementTagNameMap>(
    tag: K,
    props: Partial<HTMLElementTagNameMap[K]> & { className?: string } = {},
    ...children: Array<Node | string>
  ): HTMLElementTagNameMap[K] => {
    const e = doc.createElement(tag);
    Object.assign(e, props);
    e.append(...children);
    return e;
  };

  let config: GameConfig = options.config ?? { ...DEFAULT_CONFIG };

  const style = make('style', { textContent: STYLE });
  const root = make('div', { className: 'gl-app' });
  root.append(style);

  // ---- board column ----
  const canvas = make('canvas');
  canvas.width = 600;
  canvas.height = 630;
  canvas.setAttribute('aria-label', 'Go-Life board');
  const opponentInfo = make('p', { className: 'gl-opponent' });
  opponentInfo.hidden = true;
  const message = make('p', { className: 'gl-message' });
  message.setAttribute('role', 'status');
  message.setAttribute('aria-live', 'polite');
  const resultBox = make('section', { className: 'gl-result' });
  resultBox.hidden = true;
  resultBox.setAttribute('aria-label', 'Game result');
  root.append(make('div', { className: 'gl-board' }, canvas, opponentInfo, message, resultBox));

  // ---- setup form ----
  const side = make('div', { className: 'gl-side' });
  root.append(side);

  const form = make('form', { className: 'gl-setup' });
  form.noValidate = true;

  const modeSet = make('fieldset', {}, make('legend', { textContent: 'Game mode' }));
  const modeInputs = new Map<UIMode, HTMLInputElement>();
  for (const [value, text] of [
    ['local', 'Two players on this device'],
    ['single', 'Play the computer'],
    ['online', 'Play online'],
    ['spectator', 'Watch AI vs AI'],
  ] as const) {
    const input = make('input', { type: 'radio', name: 'gl-mode', value, checked: value === 'local' });
    modeInputs.set(value, input);
    modeSet.append(make('label', {}, input, ` ${text}`));
  }

  const teamSelect = make('select', { name: 'gl-team' });
  teamSelect.append(make('option', { value: 'black', textContent: 'Black (moves first)' }));
  teamSelect.append(make('option', { value: 'white', textContent: 'White' }));
  const teamRow = make('label', {}, 'Your team ', teamSelect);

  const playerSelect = (name: string, label: string): HTMLSelectElement => {
    const sel = make('select', { name });
    for (const id of PLAYER_IDS) sel.append(make('option', { value: id, textContent: playerLabel(id) }));
    sel.value = DEFAULT_PLAYER;
    sel.setAttribute('aria-label', label);
    return sel;
  };
  const opponentSelect = playerSelect('gl-opponent', 'Computer opponent');
  const makeNote = (): HTMLParagraphElement => {
    const p = make('p', { className: 'gl-player-note' });
    p.setAttribute('role', 'status');
    return p;
  };
  const opponentNote = makeNote();
  const blackNote = makeNote();
  const whiteNote = makeNote();
  const opponentRow = make('div', {}, make('label', {}, 'Computer opponent ', opponentSelect), opponentNote);
  const blackSelect = playerSelect('gl-black-player', 'Black player');
  const whiteSelect = playerSelect('gl-white-player', 'White player');
  const spectatorRow = make(
    'div',
    {},
    make('label', {}, 'Black player ', blackSelect),
    blackNote,
    make('label', {}, 'White player ', whiteSelect),
    whiteNote,
  );

  const onlineChoice = make('select', { name: 'gl-online' });
  onlineChoice.append(make('option', { value: 'create', textContent: 'Create a room' }));
  onlineChoice.append(make('option', { value: 'join', textContent: 'Join with a room code' }));
  const codeInput = make('input', { type: 'text', maxLength: 6, autocomplete: 'off' });
  codeInput.setAttribute('aria-label', 'Room code');
  const codeError = make('p', { className: 'gl-field-error' });
  const onlineRow = make('div', {}, make('label', {}, 'Online ', onlineChoice), make('label', {}, 'Room code ', codeInput), codeError);

  const cfgSet = make('fieldset', {}, make('legend', { textContent: 'Game settings' }));
  const inputs = new Map<ConfigField, HTMLInputElement | HTMLSelectElement>();
  const fieldErrors = new Map<ConfigField, HTMLElement>();
  for (const f of FIELDS) {
    let control: HTMLInputElement | HTMLSelectElement;
    if (f.type === 'select') {
      const sel = make('select', { name: f.key });
      for (const [v, t] of f.options ?? []) sel.append(make('option', { value: v, textContent: t }));
      control = sel;
    } else {
      control = make('input', { type: 'number', name: f.key, step: f.step ?? '1' });
    }
    control.setAttribute('aria-label', f.label);
    const err = make('p', { className: 'gl-field-error' });
    err.setAttribute('role', 'alert');
    inputs.set(f.key, control);
    fieldErrors.set(f.key, err);
    cfgSet.append(make('label', {}, `${f.label} `, control), err);
  }
  const writeForm = (c: GameConfig): void => {
    const v = configToFormValues(c);
    for (const f of FIELDS) inputs.get(f.key)!.value = v[f.key];
  };
  writeForm(config);

  const newGameBtn = make('button', { type: 'submit', textContent: 'New Game' });
  form.append(modeSet, teamRow, opponentRow, spectatorRow, onlineRow, cfgSet, newGameBtn);
  side.append(form);

  const selectedMode = (): UIMode => {
    for (const [m, input] of modeInputs) if (input.checked) return m;
    return 'local';
  };
  const isJoin = (): boolean => selectedMode() === 'online' && onlineChoice.value === 'join';
  const refreshPlayerNotes = (): void => {
    const size = Number(inputs.get('size')!.value);
    opponentNote.textContent = setupNote(resolvePlayer(opponentSelect.value), size) ?? '';
    blackNote.textContent = setupNote(resolvePlayer(blackSelect.value), size) ?? '';
    whiteNote.textContent = setupNote(resolvePlayer(whiteSelect.value), size) ?? '';
  };
  const refreshPlayerOptions = (): void => {
    for (const sel of [opponentSelect, blackSelect, whiteSelect]) {
      for (const opt of Array.from(sel.options)) opt.textContent = playerLabel(resolvePlayer(opt.value));
    }
  };
  const syncForm = (): void => {
    const mode = selectedMode();
    teamRow.hidden = mode !== 'single';
    opponentRow.hidden = mode !== 'single';
    spectatorRow.hidden = mode !== 'spectator';
    onlineRow.hidden = mode !== 'online';
    codeInput.parentElement!.hidden = !isJoin();
    // A joiner plays with the creator's settings (13.6).
    cfgSet.disabled = isJoin();
    refreshPlayerNotes();
  };
  form.addEventListener('change', syncForm);
  syncForm();

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    codeError.textContent = '';
    for (const err of fieldErrors.values()) err.textContent = '';

    const mode = selectedMode();
    let online: NewGameRequest['online'];
    if (mode === 'online') {
      if (isJoin()) {
        const code = codeInput.value.trim().toUpperCase();
        if (!/^[A-Z0-9]{6}$/.test(code)) {
          codeError.textContent = 'Room codes are 6 letters or digits.';
          return;
        }
        online = { action: 'join', code };
      } else {
        online = { action: 'create' };
      }
    }

    if (!(online && online.action === 'join')) {
      const values = {} as ConfigFormValues;
      for (const f of FIELDS) values[f.key] = inputs.get(f.key)!.value;
      const parsed = parseConfigForm(values, config);
      if (!parsed.ok) {
        // Reject the values and keep the previous setting (13.4).
        for (const f of FIELDS) {
          const msg = parsed.errors[f.key];
          if (msg) fieldErrors.get(f.key)!.textContent = msg;
        }
        writeForm(config);
        showMessage('Some settings are out of range. The previous settings were kept.', 'error');
        return;
      }
      config = parsed.config;
    }
    clearMessages();
    callbacks.onNewGame({
      mode,
      humanTeam: teamSelect.value === 'white' ? 'white' : 'black',
      config,
      opponent: resolvePlayer(opponentSelect.value),
      spectatorPlayers: { black: resolvePlayer(blackSelect.value), white: resolvePlayer(whiteSelect.value) },
      ...(online ? { online } : {}),
    });
  });

  // ---- game controls ----
  const passBtn = make('button', { type: 'button', textContent: 'Pass' });
  const resignBtn = make('button', { type: 'button', textContent: 'Resign' });
  const undoBtn = make('button', { type: 'button', textContent: 'Undo' });
  passBtn.addEventListener('click', () => callbacks.onPass());
  resignBtn.addEventListener('click', () => callbacks.onResign());
  undoBtn.addEventListener('click', () => callbacks.onUndo());
  const controls = make('div', { className: 'gl-controls' }, passBtn, resignBtn, undoBtn);
  side.append(controls);

  // ---- spectator controls ----
  const specPause = make('button', { type: 'button', textContent: 'Pause' });
  const specResume = make('button', { type: 'button', textContent: 'Resume' });
  const specStep = make('button', { type: 'button', textContent: 'Step' });
  const specStop = make('button', { type: 'button', textContent: 'Stop' });
  const specRestart = make('button', { type: 'button', textContent: 'Restart' });
  const specNewGame = make('button', { type: 'button', textContent: 'New game' });
  const delaySelect = make('select', { name: 'gl-delay' });
  for (const ms of MOVE_DELAYS_MS) delaySelect.append(make('option', { value: String(ms), textContent: `${ms} ms` }));
  delaySelect.setAttribute('aria-label', 'Move delay');
  const specStatus = make('p', { className: 'gl-spectator-status' });
  specStatus.setAttribute('role', 'status');
  const specTotal = make('p', { className: 'gl-spectator-total' });
  const specBlack = make('p', { textContent: `Black: ${playerLabel(DEFAULT_PLAYER)}` });
  const specWhite = make('p', { textContent: `White: ${playerLabel(DEFAULT_PLAYER)}` });
  let lastSpectatorPlayers: SpectatorPlayers | null = null;
  const renderSpectatorLabels = (): void => {
    if (!lastSpectatorPlayers) return;
    specBlack.textContent = `Black: ${playerLabel(lastSpectatorPlayers.black)}`;
    specWhite.textContent = `White: ${playerLabel(lastSpectatorPlayers.white)}`;
  };
  onPlayerLabelsChange(() => {
    refreshPlayerOptions();
    renderSpectatorLabels();
    refreshPlayerNotes();
  });
  const spectatorBox = make(
    'section',
    { className: 'gl-spectator' },
    specBlack,
    specWhite,
    make('div', { className: 'gl-controls' }, specPause, specResume, specStep, specStop, specRestart, specNewGame),
    make('label', {}, 'Move delay ', delaySelect),
    specStatus,
    specTotal,
  );
  spectatorBox.hidden = true;
  spectatorBox.setAttribute('aria-label', 'Spectator controls');
  side.append(spectatorBox);

  specPause.addEventListener('click', () => callbacks.onSpectatorPause?.());
  specResume.addEventListener('click', () => callbacks.onSpectatorResume?.());
  specStep.addEventListener('click', () => callbacks.onSpectatorStep?.());
  specRestart.addEventListener('click', () => callbacks.onSpectatorRestart?.());
  delaySelect.addEventListener('change', () => {
    const ms = Number(delaySelect.value);
    const match = MOVE_DELAYS_MS.find((d) => d === ms);
    if (match !== undefined) callbacks.onSpectatorDelay?.(match);
  });
  const setSpectatorLayout = (on: boolean): void => {
    spectatorBox.hidden = !on;
    controls.hidden = on;
    form.hidden = on;
  };
  specStop.addEventListener('click', () => {
    callbacks.onSpectatorStop?.();
    setSpectatorLayout(false);
    clearMessages();
    resultBox.hidden = true;
  });
  specNewGame.addEventListener('click', () => {
    setSpectatorLayout(false);
    const radio = modeInputs.get('spectator')!;
    radio.checked = true;
    syncForm();
    radio.focus();
  });

  // ---- toggles ----
  const previewBox = make('input', { type: 'checkbox', checked: options.initialPreview ?? false });
  const motionBox = make('input', { type: 'checkbox', checked: options.initialReducedMotion ?? false });
  const previewLegend = make('ul', { className: 'gl-preview-legend' });
  previewLegend.setAttribute('aria-label', 'Preview markers');
  for (const text of [
    'Faint stone: born in the next Life step',
    'Red cross: dies in the next Life step',
    'Dashed orange ring: group in atari (one liberty left)',
    'Purple square: captured by Go rules after the Life step',
  ]) {
    previewLegend.append(make('li', { textContent: text }));
  }
  previewLegend.hidden = !previewBox.checked;
  previewBox.addEventListener('change', () => {
    previewLegend.hidden = !previewBox.checked;
    callbacks.onPreviewChange(previewBox.checked);
  });
  motionBox.addEventListener('change', () => callbacks.onReducedMotionChange(motionBox.checked));
  side.append(
    make('div', {}, make('label', {}, previewBox, ' Preview next turn'), make('label', {}, motionBox, ' Reduce motion')),
    previewLegend,
  );

  // ---- room display ----
  const roomBox = make('section', { className: 'gl-room' });
  roomBox.hidden = true;
  roomBox.setAttribute('aria-label', 'Online room');
  const roomCode = make('strong');
  const linkText = make('span', { className: 'gl-link' });
  const copyBtn = make('button', { type: 'button', textContent: 'Copy link' });
  const copyStatus = make('span', { className: 'gl-copy-status' });
  copyStatus.setAttribute('role', 'status');
  const fallbackHost = make('div');
  roomBox.append(
    make('p', {}, 'Room code: ', roomCode),
    make('p', {}, 'Share link: ', linkText),
    copyBtn,
    copyStatus,
    fallbackHost,
  );
  let currentLink = '';
  copyBtn.addEventListener('click', () => {
    void copyShareLink(currentLink).then((r) => {
      fallbackHost.replaceChildren();
      if (r.ok) {
        copyStatus.textContent = 'Link copied.';
      } else {
        copyStatus.textContent = 'Copying is not available. Copy the link below.';
        showSelectableLink(fallbackHost, r.fallbackText);
      }
    });
  });
  side.append(roomBox);

  const joinHost = make('div');
  const joinView: JoinErrorView = createJoinErrorView(joinHost, (code) => callbacks.onJoinCode(code));
  side.append(joinHost);

  // ---- rules panel ----
  const rules = make('details', { className: 'gl-rules' }, make('summary', { textContent: 'Rules' }));
  const rulesBody = make('div');
  rules.append(rulesBody);
  const renderRules = (turn: number): void => {
    rulesBody.replaceChildren(
      ...rulesSummary(turn).flatMap((s) => [make('h3', { textContent: s.title }), make('p', { textContent: s.body })]),
    );
  };
  renderRules(config.lifeActivationTurn);
  side.append(rules);

  container.append(root);

  // ---- behavior ----
  function showMessage(text: string, kind: 'info' | 'error'): void {
    message.textContent = text;
    message.dataset.kind = kind;
  }
  function clearMessages(): void {
    message.textContent = '';
    delete message.dataset.kind;
  }

  const renderResult = (state: GameState): void => {
    if (state.status !== 'ended' || !state.result) {
      resultBox.hidden = true;
      resultBox.replaceChildren();
      return;
    }
    const view = resultView(state.result);
    const children: Node[] = [make('h2', { textContent: view.headline })];
    if (view.rows.length > 0) {
      const head = make('tr', {}, ...['Player', 'Stones', 'Area', 'Komi', 'Total'].map((t) => make('th', { textContent: t, scope: 'col' })));
      const body = view.rows.map((r) =>
        make(
          'tr',
          {},
          make('td', { textContent: r.team === 'black' ? 'Black' : 'White' }),
          make('td', { textContent: String(r.stones) }),
          make('td', { textContent: String(r.area) }),
          make('td', { textContent: String(r.komi) }),
          make('td', { textContent: String(r.total) }),
        ),
      );
      children.push(make('table', {}, make('thead', {}, head), make('tbody', {}, ...body)));
    }
    resultBox.replaceChildren(...children);
    resultBox.hidden = false;
  };

  return {
    root,
    canvas,
    updateSpectator(state, ctx) {
      setSpectatorLayout(true);
      const c = controlsFor(ctx.playback, state.status);
      specPause.hidden = !c.pause;
      specResume.hidden = !c.resume;
      specStep.hidden = ctx.playback === 'finished';
      specStep.disabled = !c.step;
      specStop.hidden = !c.stop;
      specRestart.hidden = !c.restart;
      specNewGame.hidden = !c.newGame;
      delaySelect.value = String(ctx.moveDelayMs);
      opponentInfo.hidden = true;
      lastSpectatorPlayers = ctx.players;
      renderSpectatorLabels();

      const v = moveView(state);
      const name = (t: Team | null): string => (t === 'black' ? 'Black' : 'White');
      const parts = [`Move ${v.moveNumber}`];
      if (v.lastMover) parts.push(v.passedTeam ? `${name(v.passedTeam)} passed` : `${name(v.lastMover)} moved`);
      if (v.toMove) parts.push(`${name(v.toMove)} to move`);
      parts.push(`Stones: Black ${v.stones.black}, White ${v.stones.white}`);
      specStatus.textContent = parts.join('. ') + '.';
      specTotal.textContent = state.status === 'ended' ? `Game finished after ${v.moveNumber} moves.` : '';

      renderResult(state);
      renderRules(state.config.lifeActivationTurn);
      const thinkingText = `${name(state.toMove)} (${playerLabel(ctx.players[state.toMove])}) is thinking...`;
      if (ctx.thinking && state.status === 'playing') showMessage(thinkingText, 'info');
      else if (message.dataset.kind === 'info' && /^(Black|White)( \(.+\))? is thinking\.\.\.$/.test(message.textContent ?? '')) clearMessages();
    },
    update(state, ctx) {
      if (!spectatorBox.hidden) setSpectatorLayout(false);
      const playing = state.status === 'playing';
      const myTurnOnline = ctx.mode !== 'online' || (ctx.myTeam !== null && ctx.myTeam === state.toMove);
      passBtn.disabled = !playing || ctx.thinking || !myTurnOnline;
      resignBtn.disabled = !playing || (ctx.mode === 'online' && ctx.myTeam === null);
      undoBtn.disabled = ctx.mode === 'online' || !ctx.canUndo || ctx.thinking;
      renderResult(state);
      renderRules(state.config.lifeActivationTurn);
      opponentInfo.hidden = ctx.mode !== 'single';
      opponentInfo.textContent = ctx.mode === 'single' ? `Opponent: ${ctx.opponentName}` : '';
      const thinkingText = `${ctx.opponentName} is thinking...`;
      if (ctx.thinking) showMessage(thinkingText, 'info');
      else if (message.dataset.kind === 'info' && message.textContent === thinkingText) clearMessages();
    },
    showRejection(reason) {
      showMessage(rejectionMessage(reason), 'error');
    },
    showNotice(text) {
      showMessage(text, 'info');
    },
    clearMessages,
    setRoom(room) {
      fallbackHost.replaceChildren();
      copyStatus.textContent = '';
      if (!room) {
        roomBox.hidden = true;
        currentLink = '';
        return;
      }
      currentLink = room.link;
      roomCode.textContent = room.code;
      linkText.textContent = room.link;
      roomBox.hidden = false;
    },
    showJoinError(text) {
      joinView.show(text);
    },
    hideJoinError() {
      joinView.hide();
    },
    getConfig() {
      return config;
    },
  };
}
