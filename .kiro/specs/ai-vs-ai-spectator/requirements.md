# Requirements Document

## Introduction

This feature adds a Spectator_Mode to the Go-Life game. In Spectator_Mode the Computer_Player chooses the actions for both Black and White, and the user watches the game unfold. The feature reuses the existing Game_Engine, Computer_Player (Monte Carlo search in a Web Worker), Renderer, Erase_Animation, and Game_Config. The user can pause, resume, step through moves, change the delay between moves, stop, and restart. Spectator games run only in the Client and are never saved to local storage and never sent to the Game_Server. The rules of Go-Life are defined in the `go-life-game` spec and are not changed by this feature.

## Glossary

- **Game**: The Go-Life web browser application, as defined in the `go-life-game` spec.
- **Client**: The browser application instance, as defined in the `go-life-game` spec.
- **Game_Engine**: The component that holds the rules and game state, as defined in the `go-life-game` spec.
- **Game_Config**: The set of configurable settings (Board size, Komi, Life_Activation_Turn, Border_Rule_Grace_Turns, Repetition_Rule), as defined in the `go-life-game` spec.
- **Computer_Player**: The component that chooses actions for a Player using the Game_Engine, as defined in the `go-life-game` spec.
- **Renderer**: The component that draws the Board and game state, including the Erase_Animation, as defined in the `go-life-game` spec.
- **Erase_Animation**: The 250 millisecond diagonal wipe that removes a Stone from a Point, as defined in the `go-life-game` spec.
- **Game_Controller**: The Client component that owns the game state, the game mode, and the scheduling of Computer_Player requests.
- **Game_UI**: The Client component that shows menus, controls, status, and results.
- **Spectator_Mode**: A game mode in which the Computer_Player chooses actions for both Black and White and the user takes no part in play.
- **Spectator_Game**: One game played in Spectator_Mode, from its start until it ends or is stopped.
- **Move_Delay**: The minimum time in milliseconds between the end of one Spectator_Game move and the start of the next move request.
- **Playback_State**: One of Running, Paused, or Finished, describing whether the Spectator_Game advances automatically.
- **Running**: The Playback_State in which the Game_Controller requests moves automatically.
- **Paused**: The Playback_State in which the Game_Controller requests no moves unless the user triggers a Step.
- **Finished**: The Playback_State after the Spectator_Game has ended.
- **Step**: One user-triggered advance of the Spectator_Game by exactly one move (a Placement or a Pass) followed by its Turn_Resolution.
- **Move_Number**: The count of moves applied in the current Spectator_Game, beginning at 0 before the first move.
- **Local_Store**: The browser local storage record of the current local or single-player game.

## Requirements

### Requirement 1: Mode Selection

**User Story:** As a user, I want to choose a "Watch AI vs AI" option from the game mode menu, so that I can watch two computer players play each other.

#### Acceptance Criteria

1. THE Game_UI SHALL offer a "Watch AI vs AI" option alongside the existing local, single-player, and online options.
2. WHEN the user selects the "Watch AI vs AI" option, THE Game_UI SHALL display the Game_Config settings before the Spectator_Game starts.
3. WHEN the user confirms the Game_Config for a Spectator_Game, THE Game_Controller SHALL start a new Spectator_Game in Spectator_Mode.
4. WHEN a Spectator_Game starts, THE Game_UI SHALL hide the Placement, Pass, Resign, and Undo controls.
5. WHEN a Spectator_Game starts, THE Game_UI SHALL display the label "Black: Computer" and the label "White: Computer".

### Requirement 2: Game Configuration Reuse

**User Story:** As a user, I want to use the same rule settings as other games, so that I can watch the computer play on the board size and rules I choose.

#### Acceptance Criteria

1. THE Game_Controller SHALL create each Spectator_Game from the same Game_Config settings and defaults that the Game offers for local and single-player games.
2. WHEN a Spectator_Game starts, THE Game_Controller SHALL create the game state with the Game_Engine from the confirmed Game_Config.
3. IF the confirmed Game_Config contains a value outside the range accepted by the Game_Engine, THEN THE Game_UI SHALL display an error message naming the invalid setting and THE Game_Controller SHALL not start a Spectator_Game.

### Requirement 3: Computer Play for Both Teams

**User Story:** As a user, I want the computer to choose every move for both sides, so that I can watch without taking part.

#### Acceptance Criteria

1. WHILE the Playback_State is Running, WHEN the Game_Engine reports that the game status is playing and the Move_Delay has elapsed since the previous move was applied, THE Game_Controller SHALL request an action from the Computer_Player for the Player to move.
2. WHEN the Computer_Player returns a legal action, THE Game_Controller SHALL apply the action with the Game_Engine.
3. IF the Computer_Player returns no action, an unusable action, or no response within the existing Computer_Player timeout, THEN THE Game_Controller SHALL apply a random legal Placement, or a Pass when no legal Placement exists.
4. WHEN the Player to move has no legal Placement, THE Game_Controller SHALL apply a Pass for that Player and display a notice naming the Team that passed.
5. THE Game_Controller SHALL run Computer_Player requests for Spectator_Mode in the same Web Worker mechanism used for single-player mode, so that the Renderer remains responsive to user input during search.
6. WHILE a Computer_Player request is in progress in Spectator_Mode, THE Game_UI SHALL indicate that the Team to move is thinking.
7. THE Game_Controller SHALL refuse Placement, Pass, and Resign actions submitted by the user during a Spectator_Game.

### Requirement 4: Rendering and Animation

**User Story:** As a user, I want to see each move, capture, birth, and death clearly, so that I can follow the game.

#### Acceptance Criteria

1. WHEN a move is applied in a Spectator_Game, THE Renderer SHALL display the Turn_Resolution result using the same animation and the same Erase_Animation as in single-player games.
2. WHERE a reduced-motion setting is enabled, THE Renderer SHALL display Spectator_Game Turn_Resolution results without animation.
3. WHEN a move is applied, THE Game_UI SHALL display the Move_Number, the Team that moved, and the Team to move next.
4. WHEN a move is applied, THE Game_UI SHALL highlight the Point of the last Placement, or display a notice naming the Team that passed when the move was a Pass.
5. WHEN a move is applied, THE Game_UI SHALL display the current Stone count of each Team.
6. WHILE a Turn_Resolution animation is playing, THE Game_Controller SHALL delay the next move request until the animation ends.

### Requirement 5: Pause and Resume

**User Story:** As a user, I want to pause and resume the game, so that I can study the board at my own pace.

#### Acceptance Criteria

1. WHEN a Spectator_Game starts, THE Game_Controller SHALL set the Playback_State to Running.
2. WHEN the user activates the pause control while the Playback_State is Running, THE Game_Controller SHALL set the Playback_State to Paused.
3. WHEN the user activates the resume control while the Playback_State is Paused, THE Game_Controller SHALL set the Playback_State to Running.
4. WHEN the Playback_State changes to Paused while a Computer_Player request is in progress, THE Game_Controller SHALL discard the Computer_Player response and apply no move from that request.
5. WHILE the Playback_State is Paused, THE Game_Controller SHALL keep the game state unchanged unless the user triggers a Step.
6. WHILE the Playback_State is Running, THE Game_UI SHALL show the pause control and hide the resume control.
7. WHILE the Playback_State is Paused, THE Game_UI SHALL show the resume control and hide the pause control.

### Requirement 6: Step Control

**User Story:** As a user, I want to advance the game one move at a time, so that I can examine each move and its effects.

#### Acceptance Criteria

1. WHILE the Playback_State is Paused and the game status is playing, THE Game_UI SHALL enable the Step control.
2. WHILE the Playback_State is Running or Finished, THE Game_UI SHALL disable the Step control.
3. WHEN the user activates the Step control, THE Game_Controller SHALL request one action from the Computer_Player, apply it, and keep the Playback_State Paused.
4. WHILE a Step is in progress, THE Game_Controller SHALL ignore further Step activations until the Step completes.
5. WHEN a Step ends the game, THE Game_Controller SHALL set the Playback_State to Finished.

### Requirement 7: Speed Control

**User Story:** As a user, I want to control how fast the game plays, so that I can watch at a comfortable speed.

#### Acceptance Criteria

1. THE Game_UI SHALL offer a Move_Delay control with the values 0 ms, 250 ms, 500 ms, 1000 ms, and 2000 ms.
2. WHEN a Spectator_Game starts, THE Game_Controller SHALL set the Move_Delay to 500 ms.
3. WHEN the user changes the Move_Delay, THE Game_Controller SHALL apply the new value to the next move request without restarting the Spectator_Game.
4. WHEN the user changes the Move_Delay while the Playback_State is Paused, THE Game_Controller SHALL keep the Playback_State Paused.
5. WHEN a Spectator_Game starts, THE Game_Controller SHALL keep the Move_Delay chosen in the previous Spectator_Game of the same browser session.
6. WHEN the Computer_Player search takes longer than the Move_Delay, THE Game_Controller SHALL apply the move when the search completes without adding further delay.

### Requirement 8: Stop and Restart

**User Story:** As a user, I want to stop the game or start a new one, so that I can leave or try different settings.

#### Acceptance Criteria

1. WHEN the user activates the stop control during a Spectator_Game, THE Game_Controller SHALL cancel any in-progress Computer_Player request and end Spectator_Mode.
2. WHEN the user activates the stop control, THE Game_UI SHALL return to the mode selection menu.
3. WHEN the user activates the restart control, THE Game_Controller SHALL cancel any in-progress Computer_Player request and start a new Spectator_Game with the same Game_Config.
4. WHEN a restarted Spectator_Game starts, THE Game_Controller SHALL set the Playback_State to Running and the Move_Number to 0.
5. WHEN the user activates the "New game" control while the Playback_State is Finished, THE Game_UI SHALL display the Game_Config settings for a new Spectator_Game.
6. WHEN the Client is disposed or the page is closed, THE Game_Controller SHALL terminate the Spectator_Mode Computer_Player requests.

### Requirement 9: End of Game Display

**User Story:** As a user, I want to see who won and by how much, so that I know the outcome of the match.

#### Acceptance Criteria

1. WHEN the Game_Engine reports that a Spectator_Game has ended, THE Game_Controller SHALL set the Playback_State to Finished.
2. WHEN a Spectator_Game ends, THE Game_UI SHALL display the winner, the Stone count and Area of each Team, Komi, and the final Scores, in the same form as for single-player games.
3. WHEN a Spectator_Game ends, THE Game_UI SHALL display the total Move_Number.
4. WHEN a Spectator_Game ends, THE Game_UI SHALL offer the restart control and the "New game" control.
5. WHEN a Spectator_Game ends, THE Game_UI SHALL hide the pause, resume, and Step controls.

### Requirement 10: Isolation from Saving and Online Play

**User Story:** As a user, I want a watched game to stay private to my browser and not overwrite my saved game, so that spectating does not affect my other games.

#### Acceptance Criteria

1. THE Game_Controller SHALL not write Spectator_Game state to the Local_Store.
2. WHEN a Spectator_Game starts, THE Game_Controller SHALL leave any existing Local_Store record unchanged.
3. WHEN the page is reloaded during a Spectator_Game, THE Game_UI SHALL display the mode selection menu and THE Game_Controller SHALL restore the Local_Store record from before the Spectator_Game, if one exists.
4. THE Game_Controller SHALL send no Spectator_Game data to the Game_Server.
5. THE Game_UI SHALL not display a Room_Code or Share_Link during a Spectator_Game.
6. WHEN the user starts a Spectator_Game while an online game connection is open, THE Game_Controller SHALL close the connection before the first move.

### Requirement 11: Engine Correctness in Spectator Games

**User Story:** As a developer, I want Spectator_Games to obey the same rules as every other game, so that the results are trustworthy.

#### Acceptance Criteria

1. FOR ALL Spectator_Games, THE Game_Controller SHALL apply every move through the Game_Engine, so that each resulting state equals the Game_Engine result for the preceding state and that move.
2. FOR ALL Spectator_Games with a fixed random seed and a deterministic Computer_Player, THE Game_Controller SHALL produce the same move sequence on every run.
3. FOR ALL Spectator_Games, THE Game_Controller SHALL reach the Finished Playback_State within moveCap + 2 moves, WHERE moveCap equals 4 multiplied by the square of the Board size.
4. FOR ALL Spectator_Games, serializing the final game state and parsing the serialized state SHALL produce an equivalent game state (round-trip property).
