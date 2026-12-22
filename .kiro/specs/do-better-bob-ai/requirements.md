# Requirements Document

## Introduction

The game currently has one computer player, a Monte Carlo tree search (UCT) player that is named only "Computer" in the interface. This feature names that player "UCT MCTS" and adds a second computer player, "Do Better Bob". Bob is a one-ply greedy player. On each turn he simulates every candidate placement next to an existing piece, including the one Life generation that follows the placement, scores each resulting board with a piece-count heuristic, and plays the highest-scoring candidate. The heuristic rewards own pieces and penalizes enemy pieces, and the penalty weight grows as enemy pieces dwindle. Removing the last enemy piece has ultimate priority.

Existing code: the UCT search lives in `packages/client/src/ai` (`search.ts`, `ai.worker.ts`), the single-player flow in `packages/client/src/controller/GameController.ts`, the AI-vs-AI flow in `packages/client/src/spectator`, and the setup and labels in `packages/client/src/ui/GameUI.ts`. The engine's `applyAction` already performs placement, Go capture, one Life generation (once `lifeActivationTurn` is reached) and the follow-up capture, so Bob can use it to obtain the next-turn state.

## Glossary

- **Game**: The Go-Life game, whose rules are implemented by the Engine.
- **Engine**: The `@go-life/engine` package, which resolves actions with `applyAction`.
- **Piece**: A stone of one team on the board.
- **Own_Pieces**: The Pieces belonging to the team that Bob plays.
- **Enemy_Pieces**: The Pieces belonging to the opposing team.
- **UCT_MCTS_Player**: The existing computer player that uses Monte Carlo tree search with UCT selection. Its display name is "UCT MCTS".
- **Bob**: The new computer player whose display name is "Do Better Bob".
- **Computer_Player**: Either the UCT_MCTS_Player or Bob.
- **Candidate_Point**: An empty board point that is one of the eight points surrounding at least one Piece of either team.
- **Candidate_Action**: A placement on a Candidate_Point, or a pass.
- **Next_State**: The Game state produced by applying a Candidate_Action to the current state with the Engine, including the Life generation and captures that follow the action.
- **Heuristic_Score**: The number Bob assigns to a board, computed from the Own_Pieces count and the Enemy_Pieces count.
- **Enemy_Weight**: The factor applied to each Enemy_Piece in the Heuristic_Score.
- **Own_Weight**: The factor applied to each Own_Piece in the Heuristic_Score.
- **Setup_Screen**: The UI screen where the player picks a game mode, team, and options.
- **Spectator_Mode**: The mode in which two Computer_Players play each other and the user watches.
- **Computer_Label**: Any text in the UI that names a computer opponent.

## Requirements

### Requirement 1: Rename the existing AI to UCT MCTS

**User Story:** As a player, I want the existing computer player to be called "UCT MCTS", so that I can tell it apart from the new player.

#### Acceptance Criteria

1. THE Game SHALL identify the existing Monte Carlo tree search player with the display name "UCT MCTS".
2. THE Game SHALL show the display name "UCT MCTS" in every Computer_Label that refers to that player.
3. WHEN the UCT_MCTS_Player is selected, THE Game SHALL choose its moves with the same search algorithm and parameters that it used before this feature.
4. WHEN the UCT_MCTS_Player is selected, THE Game SHALL show the thinking message with the name "UCT MCTS" in place of the word "Computer".
5. WHEN a Computer_Player returns an unusable move and the Game substitutes a fallback move, THE Game SHALL show a notice that names that Computer_Player.

### Requirement 2: Select the opponent in single-player mode

**User Story:** As a player, I want to choose which computer player I face in single-player mode, so that I can play against Do Better Bob.

#### Acceptance Criteria

1. WHERE the mode "Play the computer" is selected, THE Setup_Screen SHALL offer a choice between "UCT MCTS" and "Do Better Bob".
2. WHERE the mode "Play the computer" is selected and the player makes no choice, THE Setup_Screen SHALL preselect "UCT MCTS".
3. WHEN a single-player game starts, THE Game SHALL use the Computer_Player that the player selected for every computer move in that game.
4. WHILE a single-player game is in progress, THE Game SHALL display the name of the selected Computer_Player as the opponent.
5. WHEN the player undoes a move in a single-player game, THE Game SHALL keep the same Computer_Player selected.

### Requirement 3: Select players in AI-vs-AI mode

**User Story:** As a spectator, I want to choose the computer player for each side in AI-vs-AI mode, so that I can watch Do Better Bob play against UCT MCTS or against itself.

#### Acceptance Criteria

1. WHERE the mode "Watch AI vs AI" is selected, THE Setup_Screen SHALL offer a choice between "UCT MCTS" and "Do Better Bob" for the Black side and for the White side independently.
2. WHERE the mode "Watch AI vs AI" is selected and the user makes no choice, THE Setup_Screen SHALL preselect "UCT MCTS" for both sides.
3. WHILE Spectator_Mode is active, THE Game SHALL display the name of the selected Computer_Player next to each team label.
4. WHEN a Spectator_Mode game restarts, THE Game SHALL use the same Computer_Player for each side as in the previous game.
5. WHEN it is a side's turn in Spectator_Mode, THE Game SHALL request the move from the Computer_Player selected for that side.

### Requirement 4: Candidate placements adjacent to pieces

**User Story:** As a player, I want Bob to examine placements next to existing pieces, so that he plays in the area where the game is happening.

#### Acceptance Criteria

1. WHEN it is Bob's turn, THE Bob SHALL build the set of Candidate_Points from all empty points among the eight points surrounding any Piece of either team.
2. WHEN it is Bob's turn, THE Bob SHALL treat a placement on each Candidate_Point and a pass as the Candidate_Actions.
3. WHEN a Candidate_Action is rejected by the Engine, THE Bob SHALL exclude that Candidate_Action from consideration.
4. IF the board has no Pieces, THEN THE Bob SHALL treat the empty point nearest the board center as the only Candidate_Point.
5. IF every Candidate_Point is rejected by the Engine, THEN THE Bob SHALL choose a pass.

### Requirement 5: One-generation lookahead evaluation

**User Story:** As a player, I want Bob to judge each move by the board it leads to, so that he accounts for what the Life generation does to the position.

#### Acceptance Criteria

1. WHEN Bob evaluates a Candidate_Action, THE Bob SHALL obtain the Next_State by applying the Candidate_Action to the current state with the Engine.
2. WHEN Bob evaluates a Candidate_Action, THE Bob SHALL compute the Heuristic_Score from the board of the Next_State.
3. WHEN Bob evaluates a Candidate_Action, THE Bob SHALL count Own_Pieces and Enemy_Pieces on the board of the Next_State after the Life generation and the follow-up captures.
4. WHEN Bob evaluates the current state, THE Bob SHALL compute its Heuristic_Score with the same function used for each Next_State.
5. THE Bob SHALL leave the current Game state unmodified during evaluation.

### Requirement 6: Own piece count priority

**User Story:** As a player, I want Bob's heuristic to favor having more of his own pieces first, so that his play is aggressive about growth.

#### Acceptance Criteria

1. THE Heuristic_Score SHALL increase when the Own_Pieces count increases and the Enemy_Pieces count stays the same.
2. WHILE at least one Enemy_Piece remains on the board, THE Heuristic_Score SHALL use an Own_Weight that is greater than the Enemy_Weight.
3. THE Own_Weight SHALL remain constant for all boards.

### Requirement 7: Enemy piece count priority

**User Story:** As a player, I want Bob to value removing enemy pieces more as the enemy runs low, so that he presses toward eliminating the last piece.

#### Acceptance Criteria

1. THE Heuristic_Score SHALL increase when the Enemy_Pieces count decreases and the Own_Pieces count stays the same.
2. WHEN the Enemy_Pieces count decreases, THE Heuristic_Score SHALL apply an Enemy_Weight that is greater than or equal to the Enemy_Weight applied at the higher count.
3. WHEN the Enemy_Pieces count is greater than zero, THE Heuristic_Score SHALL apply an Enemy_Weight that is less than the Own_Weight.
4. WHEN a board has zero Enemy_Pieces, THE Heuristic_Score SHALL be greater than the Heuristic_Score of any board that has at least one Enemy_Piece, for any Own_Pieces counts on either board that fit on the board.

### Requirement 8: Move selection

**User Story:** As a player, I want Bob to pick the best-scoring move, so that his behavior is predictable and explainable.

#### Acceptance Criteria

1. WHEN Bob has evaluated all Candidate_Actions, THE Bob SHALL choose a Candidate_Action whose Next_State has the highest Heuristic_Score.
2. WHEN more than one Candidate_Action has the highest Heuristic_Score, THE Bob SHALL choose among them using the injected random source.
3. WHEN a seed is supplied with the same game state, THE Bob SHALL choose the same Candidate_Action each time.
4. WHEN a Candidate_Action ends the Game with Bob as the winner, THE Bob SHALL rank that Candidate_Action above every Candidate_Action that does not end the Game.
5. THE Bob SHALL return an action that the Engine accepts for the current state.

### Requirement 9: Responsiveness and dispatch

**User Story:** As a player, I want Bob to move promptly without freezing the page, so that games stay responsive.

#### Acceptance Criteria

1. WHEN Bob receives a move request, THE Bob SHALL run in the same Web Worker request and response flow that the UCT_MCTS_Player uses.
2. WHEN Bob receives a move request on a 19x19 board, THE Bob SHALL return an action within 500 ms.
3. WHEN a move request for Bob does not return within the existing timeout, THE Game SHALL apply the existing fallback behavior.
4. WHEN the AI request identifies a Computer_Player, THE Game SHALL dispatch the request to the algorithm that belongs to that Computer_Player.
5. IF an AI request names an unknown Computer_Player, THEN THE Game SHALL use the UCT_MCTS_Player.

### Requirement 10: Automated test coverage

**User Story:** As a developer, I want Bob's decisions to be covered by automated tests, so that changes to the heuristic or candidate logic are caught.

#### Acceptance Criteria

1. THE Bob SHALL return only actions that the Engine accepts, for all generated legal game states.
2. FOR ALL pairs of boards that have the same Own_Pieces count and different Enemy_Pieces counts, THE Heuristic_Score SHALL be higher for the board with fewer Enemy_Pieces.
3. FOR ALL pairs of boards that have the same Enemy_Pieces count and different Own_Pieces counts, THE Heuristic_Score SHALL be higher for the board with more Own_Pieces.
4. FOR ALL generated game states with a seed, THE Bob SHALL return the same action on repeated calls.
5. WHEN a placement removes the last Enemy_Piece, THE Bob SHALL choose a placement that removes the last Enemy_Piece over any placement that does not.
