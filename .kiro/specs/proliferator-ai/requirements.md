# Requirements Document

## Introduction

The game has two selectable computer players: "UCT MCTS" and "Do Better Bob". This feature adds a third, "Proliferator". Proliferator is a one-ply greedy player like Bob. On each turn it simulates every candidate placement next to an existing piece and a pass, including the one Life generation that follows each action, and plays the action that leaves it with the most own pieces. Unlike Bob, Proliferator assigns no value to enemy pieces. Capturing enemy pieces matters to it only if the capture frees space that lets its own piece count grow.

Open questions from the request are resolved as follows. The score of a non-final board is the Own_Pieces count alone, so the Enemy_Pieces count has no effect on the score. Ties are broken with the injected random source, as Bob does. Games that end on the evaluated action keep the same win, loss and draw ranking as Bob, because ending the game is a result and not a piece count. Please confirm or change these choices during review.

Existing code: Bob lives in `packages/client/src/ai/bob.ts` (candidate points, `scoreState`, `bobBestAction`). The player registry is `packages/client/src/ai/players.ts`. The worker dispatch is `packages/client/src/ai/ai.worker.ts` and `packages/client/src/ai/index.ts`. The single-player flow is `packages/client/src/controller/GameController.ts`, the AI-vs-AI flow is in `packages/client/src/spectator`, saved games are handled by `packages/client/src/controller/LocalStore.ts`, and the setup and labels are in `packages/client/src/ui/GameUI.ts`. This feature reuses that infrastructure, including the candidate point rule from Bob.

## Glossary

- **Game**: The Go-Life game, whose rules are implemented by the Engine.
- **Engine**: The `@go-life/engine` package, which resolves actions with `applyAction`.
- **Piece**: A stone of one team on the board.
- **Own_Pieces**: The Pieces belonging to the team that Proliferator plays.
- **Enemy_Pieces**: The Pieces belonging to the opposing team.
- **UCT_MCTS_Player**: The existing computer player that uses Monte Carlo tree search. Its display name is "UCT MCTS".
- **Bob**: The existing computer player whose display name is "Do Better Bob".
- **Proliferator**: The new computer player whose display name is "Proliferator".
- **Computer_Player**: Any one of the UCT_MCTS_Player, Bob, or Proliferator.
- **Candidate_Point**: An empty board point that is one of the eight points surrounding at least one Piece of either team, as defined for Bob.
- **Candidate_Action**: A placement on a Candidate_Point, or a pass.
- **Next_State**: The Game state produced by applying a Candidate_Action to the current state with the Engine, including the Life generation and captures that follow the action.
- **Proliferation_Score**: The number Proliferator assigns to a Next_State that has not ended the Game. It equals the Own_Pieces count on the board of that Next_State.
- **Terminal_Score**: The number assigned to a Next_State that has ended the Game, using the same win, loss and draw values as Bob.
- **Setup_Screen**: The UI screen where the player picks a game mode, team, and options.
- **Spectator_Mode**: The mode in which two Computer_Players play each other and the user watches.
- **Saved_Game**: A game persisted in local storage that records which Computer_Player is in use.
- **AI_Request**: The message sent to the worker that asks a Computer_Player for a move.
- **Computer_Label**: Any text in the UI that names a computer opponent.

## Requirements

### Requirement 1: Register Proliferator as a Computer_Player

**User Story:** As a player, I want a third computer player named "Proliferator", so that I can face an opponent that only tries to grow its own army.

#### Acceptance Criteria

1. THE Game SHALL identify Proliferator with the player identifier "proliferator" and the display name "Proliferator".
2. THE Game SHALL show the display name "Proliferator" in every Computer_Label that refers to that player.
3. THE Game SHALL list Proliferator after "UCT MCTS" and "Do Better Bob" wherever Computer_Players are listed.
4. WHEN a Computer_Player identifier is validated, THE Game SHALL accept "proliferator" as valid.
5. WHERE a Computer_Player identifier is missing, unknown, or malformed, THE Game SHALL resolve that identifier to the UCT_MCTS_Player.

### Requirement 2: Select Proliferator in single-player mode

**User Story:** As a player, I want to choose Proliferator as my opponent in single-player mode, so that I can play against it.

#### Acceptance Criteria

1. WHERE the mode "Play the computer" is selected, THE Setup_Screen SHALL offer "UCT MCTS", "Do Better Bob" and "Proliferator" as the opponent choices.
2. WHERE the mode "Play the computer" is selected and the player makes no choice, THE Setup_Screen SHALL preselect "UCT MCTS".
3. WHEN a single-player game starts with Proliferator selected, THE Game SHALL use Proliferator for every computer move in that game.
4. WHILE a single-player game with Proliferator is in progress, THE Game SHALL display the name "Proliferator" as the opponent, including in the thinking message and in any fallback notice.
5. WHEN the player undoes a move in a single-player game against Proliferator, THE Game SHALL keep Proliferator selected.

### Requirement 3: Select Proliferator in AI-vs-AI mode

**User Story:** As a spectator, I want to choose Proliferator for either side in AI-vs-AI mode, so that I can watch it play against the other computer players or against itself.

#### Acceptance Criteria

1. WHERE the mode "Watch AI vs AI" is selected, THE Setup_Screen SHALL offer "UCT MCTS", "Do Better Bob" and "Proliferator" for the Black side and for the White side independently.
2. WHERE the mode "Watch AI vs AI" is selected and the user makes no choice, THE Setup_Screen SHALL preselect "UCT MCTS" for both sides.
3. WHILE Spectator_Mode is active, THE Game SHALL display the name of the selected Computer_Player next to each team label, including "Proliferator" when selected.
4. WHEN a Spectator_Mode game restarts, THE Game SHALL use the same Computer_Player for each side as in the previous game.
5. WHEN it is a side's turn in Spectator_Mode and that side uses Proliferator, THE Game SHALL request the move from Proliferator.

### Requirement 4: Persist Proliferator in Saved_Games

**User Story:** As a player, I want a saved game against Proliferator to resume against Proliferator, so that my game continues unchanged.

#### Acceptance Criteria

1. WHEN a game with Proliferator as a Computer_Player is saved, THE Game SHALL record the identifier "proliferator" in the Saved_Game.
2. WHEN a Saved_Game that records "proliferator" is loaded, THE Game SHALL use Proliferator for the corresponding side.
3. WHEN a Saved_Game created before this feature is loaded, THE Game SHALL use the same Computer_Players as before this feature.
4. IF a Saved_Game records an unknown Computer_Player identifier, THEN THE Game SHALL use the UCT_MCTS_Player for that side.

### Requirement 5: Candidate placements adjacent to pieces

**User Story:** As a player, I want Proliferator to examine placements next to existing pieces, so that it plays where the game is happening.

#### Acceptance Criteria

1. WHEN it is Proliferator's turn, THE Proliferator SHALL use the same Candidate_Points as Bob.
2. WHEN it is Proliferator's turn, THE Proliferator SHALL treat a placement on each Candidate_Point and a pass as the Candidate_Actions.
3. WHEN a Candidate_Action is rejected by the Engine, THE Proliferator SHALL exclude that Candidate_Action from consideration.
4. IF the board has no Pieces, THEN THE Proliferator SHALL treat the empty point nearest the board center as the only Candidate_Point.
5. IF every Candidate_Action is rejected by the Engine, THEN THE Proliferator SHALL choose a pass.

### Requirement 6: One-generation lookahead evaluation

**User Story:** As a player, I want Proliferator to judge each move by the board it leads to, so that it accounts for what the Life generation does to its pieces.

#### Acceptance Criteria

1. WHEN Proliferator evaluates a Candidate_Action, THE Proliferator SHALL obtain the Next_State by applying the Candidate_Action to the current state with the Engine.
2. WHEN a Next_State has not ended the Game, THE Proliferator SHALL compute the Proliferation_Score from the board after the Life generation and the follow-up captures.
3. THE Proliferator SHALL leave the current Game state unmodified during evaluation.

### Requirement 7: Own piece count as the only objective

**User Story:** As a player, I want Proliferator to care only about how many pieces it has, so that its behavior is simple and distinct from Bob.

#### Acceptance Criteria

1. THE Proliferation_Score SHALL equal the Own_Pieces count of the evaluated board.
2. THE Proliferation_Score SHALL remain the same for two boards that have the same Own_Pieces count and different Enemy_Pieces counts.
3. THE Proliferation_Score SHALL increase when the Own_Pieces count increases.
4. WHEN a Next_State has ended the Game, THE Proliferator SHALL assign the Terminal_Score in place of the Proliferation_Score.
5. WHEN a Candidate_Action ends the Game with Proliferator as the winner, THE Proliferator SHALL rank that Candidate_Action above every Candidate_Action that does not end the Game.
6. WHEN a Candidate_Action ends the Game with Proliferator as the loser, THE Proliferator SHALL rank that Candidate_Action below every Candidate_Action that does not end the Game.

### Requirement 8: Move selection and tie-breaking

**User Story:** As a player, I want Proliferator to pick the best-scoring move predictably, so that its behavior is explainable.

#### Acceptance Criteria

1. WHEN Proliferator has evaluated all Candidate_Actions, THE Proliferator SHALL choose a Candidate_Action whose Next_State has the highest score.
2. WHEN more than one Candidate_Action has the highest score, THE Proliferator SHALL choose among them using the injected random source.
3. WHEN the same seed is supplied with the same game state, THE Proliferator SHALL choose the same Candidate_Action each time.
4. THE Proliferator SHALL return an action that the Engine accepts for the current state.
5. IF the game status is not "playing", THEN THE Proliferator SHALL return a pass.

### Requirement 9: Responsiveness and dispatch

**User Story:** As a player, I want Proliferator to move promptly without freezing the page, so that games stay responsive.

#### Acceptance Criteria

1. WHEN Proliferator receives a move request, THE Proliferator SHALL run in the same Web Worker request and response flow that the other Computer_Players use.
2. WHEN Proliferator receives a move request on a 19x19 board, THE Proliferator SHALL return an action within 500 ms.
3. WHEN a move request for Proliferator does not return within the existing timeout, THE Game SHALL apply the existing fallback behavior.
4. WHEN an AI_Request identifies Proliferator, THE Game SHALL dispatch the request to the Proliferator algorithm.
5. IF an AI_Request names an unknown Computer_Player, THEN THE Game SHALL use the UCT_MCTS_Player.
6. WHEN an AI_Request identifies the UCT_MCTS_Player or Bob, THE Game SHALL dispatch it to the same algorithm as before this feature.

### Requirement 10: Automated test coverage

**User Story:** As a developer, I want Proliferator's decisions covered by automated tests, so that changes to the scoring or candidate logic are caught.

#### Acceptance Criteria

1. THE Proliferator SHALL return only actions that the Engine accepts, for all generated legal game states.
2. FOR ALL pairs of boards that have the same Own_Pieces count and different Enemy_Pieces counts, THE Proliferation_Score SHALL be equal.
3. FOR ALL pairs of boards that have the same Enemy_Pieces count and different Own_Pieces counts, THE Proliferation_Score SHALL be higher for the board with more Own_Pieces.
4. FOR ALL generated game states with a seed, THE Proliferator SHALL return the same action on repeated calls.
5. FOR ALL values of the player identifier, THE Game SHALL resolve each valid identifier to itself and every other value to the UCT_MCTS_Player.
6. THE Game SHALL cover the display names, selector options, Saved_Game round trip, and worker dispatch for Proliferator with automated tests.
