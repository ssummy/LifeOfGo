# Requirements Document

## Introduction

Go-Life is a two-player web browser game that combines Go with Conway's Game of Life. Two players, Black and White, alternate turns on a square grid. In each turn the active player places a stone (or passes), Go captures of enemy groups are applied, and then one Life generation runs on the whole board. Life rules are inactive until a configurable activation turn (default 15), so the opening is plain Go. Stones can be removed by standard Go captures (4-neighbor liberties) and by Life rules (8-neighbor underpopulation and overpopulation). New stones can appear through Life births, which are team-specific. The winner is decided by area scoring with komi.

The game supports three modes: two players on one device, one player against a computer opponent, and online play against another person using a room code. A single rules engine written in TypeScript is shared by the browser client, the computer opponent, and the online server.

Decisions made by the user are fixed in these requirements. Items marked **[ASSUMPTION]** are defaults chosen so the spec is complete and are not yet confirmed. Genuinely open items are listed in the Open Questions section at the end. The Border-based Repetition_Rule is optional and may never be implemented.

## Glossary

- **Game**: The Go-Life web browser application.
- **Board**: The square grid of Points on which play occurs.
- **Point**: One intersection or cell of the Board. A Point is Empty, Black, or White.
- **Stone**: A Black or White occupant of a Point. Also called a live cell.
- **Team**: The color, Black or White, of a Stone or Player.
- **Friendly_Stone**: A Stone of the same Team as the Stone or Point being evaluated.
- **Enemy_Stone**: A Stone of the opposite Team to the Stone or Point being evaluated.
- **Player**: One of the two participants, Black or White. Black moves first.
- **Turn**: One Player action (Placement or Pass) followed by the Turn Resolution sequence.
- **Turn_Number**: The count of Turns started in the game, beginning at 1.
- **Placement**: Putting a Stone of the active Player's Team on an Empty Point.
- **Pass**: A Turn in which the active Player places no Stone.
- **Orthogonal_Neighbors**: The up to 4 Points sharing an edge with a Point. Used for Go liberties and groups.
- **Moore_Neighbors**: The up to 8 Points sharing an edge or corner with a Point. Used for Life rules.
- **Group**: A maximal set of same-Team Stones connected through Orthogonal_Neighbors.
- **Liberty**: An Empty Point that is an Orthogonal_Neighbor of a Stone in a Group.
- **Go_Capture**: Removal of every Stone of a Group that has zero Liberties.
- **Life_Generation**: One simultaneous update of all Points using the Life_Rules.
- **Life_Rules**: The birth, survival, underpopulation, and overcrowding rules defined in Requirement 4.
- **Life_Activation_Turn**: The configurable Turn_Number from which Life_Generations run. The default value is 15.
- **Turn_Resolution**: The ordered sequence executed after a Placement or Pass, defined in Requirement 5.
- **Area**: A connected region of Empty Points (connected through Orthogonal_Neighbors) whose bordering Stones are all of one Team.
- **Score**: A Player's Stone count plus the count of Empty Points in that Player's Area, plus Komi for White.
- **Komi**: A fixed number of points added to White's Score.
- **Position**: The complete Board state (the color of every Point) together with the Player to move.
- **Repetition_Rule**: The rule that restricts repeating earlier Positions, defined in Requirement 7.
- **Border**: The set of pairs of Orthogonal_Neighbor Points where one Point holds a Black Stone and the other holds a White Stone.
- **Border_Rule_Grace_Turns**: The configurable number N of initial Turns during which the Border-based Repetition_Rule is not applied. The default value is 20.
- **Game_Config**: The set of configurable settings: Board size, Komi, Life_Activation_Turn, Border_Rule_Grace_Turns, and active Repetition_Rule.
- **Erase_Animation**: A 250 millisecond diagonal wipe that removes a Stone's image from one corner of its Point's cell to the opposite corner.
- **Share_Link**: A URL that contains a Room_Code and, when opened in a browser, starts the join flow for that Room.
- **Renderer**: The component that draws the Board and game state in the browser, using Canvas or SVG.
- **Game_Engine**: The component that holds the rules and game state, independent of the Renderer and of browser APIs.
- **Serializer**: The component that converts a game state to and from a text format.
- **Computer_Player**: The component that chooses actions for a Player in single-player mode, using the Game_Engine.
- **Game_Server**: The Node.js server component that hosts online games, using WebSocket connections and the Game_Engine.
- **Room**: A server-side session that holds one online game and up to two connected Players.
- **Room_Code**: A short text code that identifies a Room.
- **Client**: The browser application instance used by one human Player.

## Requirements

### Requirement 1: Board and Game Setup

**User Story:** As a player, I want to start a new game on a board of a chosen size, so that I can play at a length that suits me.

#### Acceptance Criteria

1. THE Game SHALL offer Board sizes of 9x9, 13x13, and 19x19.
2. WHEN a player starts a new game without selecting a size, THE Game SHALL create a 19x19 Board.
3. WHEN a new game starts, THE Game_Engine SHALL set every Point to Empty and set Black as the active Player.
4. THE Game_Engine SHALL treat the Board edges as hard boundaries, so that Points on an edge have fewer Orthogonal_Neighbors and Moore_Neighbors than interior Points (no wrap-around).
5. WHEN a new game starts, THE Game SHALL set Komi to 6.5 points unless the Game_Config specifies another value.

### Requirement 2: Stone Placement

**User Story:** As a player, I want to place a stone on an empty point during my turn, so that I can build groups and territory.

#### Acceptance Criteria

1. WHEN the active Player selects an Empty Point, THE Game_Engine SHALL place a Stone of the active Player's Team on that Point.
2. IF the active Player selects a Point that holds a Stone, THEN THE Game_Engine SHALL reject the Placement and leave the game state unchanged.
3. IF a Placement would leave the placed Stone's Group with zero Liberties after Go_Captures of enemy Groups have been applied, THEN THE Game_Engine SHALL reject the Placement and leave the game state unchanged (suicide is not allowed).
4. IF a Placement is rejected, THEN THE Game SHALL display the reason for rejection and keep the same Player active.
5. WHEN the game has ended, THE Game_Engine SHALL reject all Placements.

### Requirement 3: Go Captures

**User Story:** As a player, I want to capture enemy groups by removing their liberties, so that Go tactics remain meaningful.

#### Acceptance Criteria

1. THE Game_Engine SHALL compute Groups and Liberties using Orthogonal_Neighbors only.
2. WHEN a Go_Capture is evaluated, THE Game_Engine SHALL remove every Stone of each evaluated Group that has zero Liberties.
3. WHEN a Placement completes, THE Game_Engine SHALL apply Go_Capture to every enemy Group that has zero Liberties, before checking the placed Stone's own Group.
4. WHEN a Group's Stones are removed by Go_Capture, THE Game_Engine SHALL set those Points to Empty.

### Requirement 4: Life Rules with Team-Specific Counting

**User Story:** As a player, I want stones to be born, survive, and die by Life rules with teams kept mostly separate, so that each side grows its own colonies while enemy stones can crowd them out.

#### Acceptance Criteria

1. THE Game_Engine SHALL compute Life neighbor counts using Moore_Neighbors only.
2. WHEN a Life_Generation runs, THE Game_Engine SHALL compute the next state of all Points from the pre-generation state, so that all Points update simultaneously.
3. WHEN a Life_Generation runs and an Empty Point has exactly 3 Black Stones among its Moore_Neighbors, THE Game_Engine SHALL set that Point to Black in the next state, regardless of the number of White Stones among its Moore_Neighbors (birth counts Friendly_Stones only).
4. WHEN a Life_Generation runs and an Empty Point has exactly 3 White Stones among its Moore_Neighbors, THE Game_Engine SHALL set that Point to White in the next state, regardless of the number of Black Stones among its Moore_Neighbors.
5. IF an Empty Point has exactly 3 Black Stones and exactly 3 White Stones among its Moore_Neighbors, THEN THE Game_Engine SHALL keep that Point Empty in the next state (a Stone placed there would have 6 Moore_Neighbors and would be overcrowded under criterion 8).
6. WHEN a Life_Generation runs and a Stone has fewer than 2 Friendly_Stones among its Moore_Neighbors, THE Game_Engine SHALL remove that Stone in the next state (underpopulation).
7. WHEN a Life_Generation runs and a Stone has 2 or 3 Friendly_Stones among its Moore_Neighbors and the total number of Stones (Friendly_Stones plus Enemy_Stones) among its Moore_Neighbors is 3 or fewer, THE Game_Engine SHALL keep that Stone in the next state (survival counts Friendly_Stones only).
8. WHEN a Life_Generation runs and the total number of Stones (Friendly_Stones plus Enemy_Stones) among the Moore_Neighbors of a Stone is greater than 3, THE Game_Engine SHALL remove that Stone in the next state (overcrowding, in which Enemy_Stones contribute). For example, a Stone with 3 Friendly_Stones and 1 Enemy_Stone among its Moore_Neighbors is removed.
9. THE Game_Engine SHALL apply the same Life_Rules to Black and White.

### Requirement 5: Turn Resolution

**User Story:** As a player, I want a clear, fixed order of events each turn, so that I can predict the result of my move.

#### Acceptance Criteria

1. WHEN a Turn begins, THE Game_Engine SHALL execute the Turn_Resolution steps in this order: (1) Placement or Pass, (2) Go_Capture of enemy Groups with zero Liberties, (3) one Life_Generation, (4) Go_Capture of every Group with zero Liberties, starting with the opponent's Groups and then the active Player's Groups, (5) switch the active Player.
2. WHEN a Pass is made, THE Game_Engine SHALL still execute steps (3) to (5) of the Turn_Resolution.
3. WHILE the Turn_Number is less than the Life_Activation_Turn, THE Game_Engine SHALL skip step (3) of the Turn_Resolution and apply only Go rules.
4. WHILE the Turn_Number is equal to or greater than the Life_Activation_Turn, THE Game_Engine SHALL run exactly one Life_Generation per Turn.
5. WHEN Turn_Resolution completes, THE Game_Engine SHALL record the resulting Position in the game history.
6. THE Game SHALL display the Board after step (2) and the Board after step (4) of Turn_Resolution, so that players can see the effect of the Life_Generation. **[ASSUMPTION: shown as the Erase_Animation and instant births of Requirement 9, plus a one-step preview.]**

### Requirement 6: Pass and End of Game

**User Story:** As a player, I want to pass and end the game when neither side wants to move, so that the game has a finish.

#### Acceptance Criteria

1. WHEN the active Player chooses Pass, THE Game_Engine SHALL treat the Turn as a Pass.
2. WHEN two consecutive Turns are Passes, THE Game_Engine SHALL end the game and compute the final Score.
3. WHEN a Player chooses to resign, THE Game_Engine SHALL end the game and declare the other Player the winner.
4. IF the Board has no Empty Point at which the active Player can legally place a Stone, THEN THE Game_Engine SHALL treat the Turn as a Pass.
5. WHEN the game ends, THE Game SHALL display the winner, the Stone count and Area of each Player, Komi, and the final Scores.

### Requirement 7: Repetition Rule

**User Story:** As a player, I want the game to prevent endless repetition, so that every game can reach a conclusion.

#### Acceptance Criteria

1. THE Game_Engine SHALL use positional superko as the default Repetition_Rule.
2. IF a Placement would produce a Position that already occurred earlier in the game after Turn_Resolution, THEN THE Game_Engine SHALL reject the Placement while positional superko is the active Repetition_Rule.
3. IF a Placement is rejected under the Repetition_Rule, THEN THE Game SHALL display that the move repeats an earlier Position.
4. THE Game_Engine SHALL evaluate the Repetition_Rule against the Position after the full Turn_Resolution, including the Life_Generation.
5. THE Game_Engine SHALL expose the Repetition_Rule as a replaceable module, so that a Border-based rule can be substituted without changes to the rest of the Game_Engine.
6. WHERE the Border-based Repetition_Rule is enabled, THE Game_Engine SHALL reject a Placement if the resulting Border equals a Border that occurred after an earlier Turn_Resolution. **[OPTIONAL: the exact Border definition is deferred and is defined only if superko proves insufficient. This rule may never be implemented.]**
7. WHERE the Border-based Repetition_Rule is enabled and the Turn_Number is less than or equal to the Border_Rule_Grace_Turns, THE Game_Engine SHALL skip the Border check for that Turn.
8. WHERE the Border-based Repetition_Rule is enabled, THE Game SHALL use a default Border_Rule_Grace_Turns of 20 and accept integer values from 0 to 100 as a configured value. **[OPTIONAL: applies only if the Border-based rule is implemented.]**

### Requirement 8: Area Scoring

**User Story:** As a player, I want the winner determined by area, so that outcomes are stable while stones appear and disappear.

#### Acceptance Criteria

1. WHEN the game ends by consecutive Passes, THE Game_Engine SHALL compute each Player's Area from the final Board.
2. THE Game_Engine SHALL assign an Area region to a Team only when all Stones bordering the region belong to that Team.
3. THE Game_Engine SHALL assign a region of Empty Points that borders Stones of both Teams, or borders no Stones, to neither Player.
4. THE Game_Engine SHALL set each Player's Score to the count of that Player's Stones on the Board, plus the count of Empty Points in that Player's Area, plus Komi for White.
5. WHEN the Scores are computed, THE Game_Engine SHALL declare the Player with the higher Score the winner.
6. IF the Scores are equal, THEN THE Game_Engine SHALL declare the game a draw.
7. THE Game SHALL treat all Stones on the Board at game end as alive, with no dead-stone marking phase.

### Requirement 9: User Interface

**User Story:** As a player, I want a clear browser interface, so that I can play without reading rules documentation.

#### Acceptance Criteria

1. THE Renderer SHALL draw the Board, all Stones, and the active Player in a web browser without a plug-in.
2. WHEN the active Player hovers over an Empty Point, THE Renderer SHALL highlight that Point.
3. WHERE the preview option is enabled, THE Renderer SHALL show the Points that would be born or die in the next Life_Generation.
4. THE Renderer SHALL display the Turn number, the Stone count of each Team, the Komi, and whether the Life_Rules are active.
5. THE Game SHALL provide controls for New Game, Pass, Resign, and Undo.
6. WHEN the active Player activates Undo in a local mode, THE Game_Engine SHALL restore the Position before that Player's last Turn_Resolution (in single-player mode, before the Computer_Player's reply as well).
7. THE Game SHALL provide a rules summary panel describing Go captures, the Life_Rules, the Life_Activation_Turn, and Turn_Resolution.
8. THE Renderer SHALL distinguish Black and White Stones by a shape or pattern in addition to color.
9. THE Game SHALL support mouse and touch input.
10. WHEN Stones are removed by a Life_Generation, THE Renderer SHALL play the Erase_Animation on each removed Stone, lasting 250 milliseconds.
11. WHEN Stones are removed by a Go_Capture, THE Renderer SHALL play the Erase_Animation on each removed Stone, lasting 250 milliseconds.
12. WHEN Stones are born in a Life_Generation, THE Renderer SHALL display each new Stone immediately, without animation.
13. THE Renderer SHALL play the Erase_Animations of all Stones removed in one Turn_Resolution step simultaneously.
14. WHERE a reduced-motion setting is enabled, THE Renderer SHALL display Turn_Resolution results without animation.

### Requirement 10: Game Modes

**User Story:** As a player, I want to play against another person on one device, against a computer, or online, so that I can play whenever I want.

#### Acceptance Criteria

1. THE Game SHALL support a local two-player mode in which both Players use the same Client in turn.
2. THE Game SHALL support a single-player mode in which one human Player plays against the Computer_Player on the same Client.
3. THE Game SHALL support an online mode in which two human Players play from separate Clients through the Game_Server.
4. WHEN a new game starts, THE Game SHALL let the Player choose the game mode.
5. WHEN the page is reloaded during a local or single-player game, THE Game SHALL restore the current game from browser local storage.

### Requirement 11: Computer Opponent

**User Story:** As a player, I want to play against a computer opponent, so that I can play without another person.

#### Acceptance Criteria

1. WHEN it is the Computer_Player's Turn, THE Computer_Player SHALL choose a legal Placement or Pass using the Game_Engine to evaluate the Turn_Resolution outcome.
2. WHEN single-player mode starts, THE Game SHALL let the human Player choose the Team.
3. THE Computer_Player SHALL provide a single strength level, implemented as a Monte Carlo or heuristic search that simulates Turn_Resolution through the shared Game_Engine, chosen for the highest strength reachable with low implementation effort.
4. WHEN the Computer_Player's Turn begins, THE Computer_Player SHALL submit an action within 5 seconds on a 19x19 Board.
5. THE Game SHALL treat further improvements to Computer_Player strength, including multiple difficulty levels, as out of scope for the first version.
6. THE Computer_Player SHALL choose only actions that the Game_Engine accepts as legal.
7. THE Computer_Player SHALL run without blocking the Renderer's user input handling.

### Requirement 12: Online Play

**User Story:** As a player, I want to play against a friend online using a room code, so that we can play from different devices.

#### Acceptance Criteria

1. WHEN a Player requests a new online game, THE Game_Server SHALL create a Room, generate a unique Room_Code, and return the Room_Code to that Player.
2. WHEN a Player submits a valid Room_Code for a Room with one connected Player, THE Game_Server SHALL add that Player to the Room and start the game.
3. IF a Player submits a Room_Code that matches no Room, THEN THE Game_Server SHALL return a descriptive error.
4. IF a Player submits a Room_Code for a Room that already has two connected Players, THEN THE Game_Server SHALL return a descriptive error.
5. WHEN a Room starts a game, THE Game_Server SHALL assign Black and White to the two Players and send the Game_Config and initial state to both Clients.
6. THE Game_Server SHALL hold the authoritative game state for each Room and validate every submitted action with the Game_Engine.
7. WHEN the Game_Server accepts an action, THE Game_Server SHALL broadcast the resulting state or action to both Clients in the Room.
8. IF a Client submits an action out of turn or an action the Game_Engine rejects, THEN THE Game_Server SHALL reject the action, leave the Room state unchanged, and return the reason to that Client.
9. THE Game_Server and the Client SHALL use the same Game_Engine module for rule evaluation.
10. WHEN a Client disconnects from a Room during a game, THE Game_Server SHALL notify the other Client and keep the Room state for a reconnection window of 120 seconds.
11. WHEN a disconnected Player reconnects within the reconnection window using the Room_Code and a Player token issued at join time, THE Game_Server SHALL restore that Player to the Room and send the current state.
12. IF a disconnected Player does not reconnect within the reconnection window, THEN THE Game_Server SHALL end the game and declare the connected Player the winner.
13. WHERE online mode is active, THE Game SHALL disable Undo.
14. THE Game_Server SHALL close and delete a Room 1 hour after the game ends or after the last Client disconnects.
15. THE Game_Server SHALL validate the format and size of every received message and discard messages that fail validation.
16. WHEN a Room is created, THE Game SHALL generate a Share_Link that contains the Room_Code and display it to the creating Player together with the Room_Code.
17. WHEN the creating Player activates the copy control, THE Game SHALL copy the Share_Link to the system clipboard and display a confirmation.
18. IF the system clipboard is unavailable, THEN THE Game SHALL display the Share_Link as selectable text so that the Player can copy it manually.
19. WHEN a Client opens a Share_Link, THE Game SHALL extract the Room_Code and submit it to the Game_Server as a join request, without requiring the Player to type the Room_Code.
20. IF the Room_Code in an opened Share_Link is invalid, matches no Room, or matches a full Room, THEN THE Game SHALL display the error described in criteria 3 and 4 and offer manual Room_Code entry.
21. THE Game SHALL accept a manually entered Room_Code as an alternative to a Share_Link.
22. THE Share_Link SHALL contain the Room_Code and no Player token.

### Requirement 13: Game Configuration

**User Story:** As a player, I want to adjust key rule settings, so that I can tune how the game plays.

#### Acceptance Criteria

1. THE Game SHALL provide the Game_Config settings Board size, Komi, Life_Activation_Turn, Border_Rule_Grace_Turns, and active Repetition_Rule.
2. THE Game SHALL set the default Life_Activation_Turn to 5.
3. WHEN a Player sets the Life_Activation_Turn, THE Game SHALL accept integer values from 1 to 50. **[ASSUMPTION: range]**
4. IF a submitted Game_Config value is outside its allowed range, THEN THE Game SHALL reject the value and keep the previous setting.
5. WHEN a game starts, THE Game_Engine SHALL fix the Game_Config for the duration of that game.
6. WHEN an online game starts, THE Game_Server SHALL apply the Game_Config of the Player who created the Room to both Players.

### Requirement 14: State Serialization

**User Story:** As a player, I want to save and share a game as text, so that I can resume or replay it.

#### Acceptance Criteria

1. THE Serializer SHALL convert a game state, including Game_Config, Position, and move history, into a JSON text.
2. THE Serializer SHALL parse JSON text produced by the Serializer back into a game state.
3. FOR ALL valid game states, serializing then parsing then serializing SHALL produce equivalent text (round-trip property).
4. IF the Serializer receives invalid or incompatible JSON, THEN THE Serializer SHALL return a descriptive error and leave the current game unchanged.
5. FOR ALL valid game states, parsing the serialized state and replaying the recorded move history from an empty Board SHALL produce the same Position (replay determinism).

### Requirement 15: Engine Correctness Properties

**User Story:** As a developer, I want the rules engine to be deterministic and verifiable, so that gameplay is trustworthy.

#### Acceptance Criteria

1. THE Game_Engine SHALL produce the same resulting state for the same prior state and the same action (determinism).
2. FOR ALL Boards, a Life_Generation SHALL never change the Board size.
3. FOR ALL Boards that have no Stones, a Life_Generation SHALL produce a Board with no Stones.
4. FOR ALL Boards, mirroring the Board horizontally, running a Life_Generation, then mirroring again SHALL produce the same Board as running a Life_Generation directly (symmetry invariant).
5. FOR ALL Boards, swapping every Black Stone with a White Stone, running a Life_Generation, then swapping again SHALL produce the same Board as running a Life_Generation directly (team symmetry invariant).
6. AFTER Turn_Resolution completes, THE Game_Engine SHALL leave no Group with zero Liberties on the Board.
7. THE Game_Engine SHALL contain no dependency on browser APIs or Node.js APIs, so that rules can be tested in any environment and shared by Client and Game_Server.
8. FOR ALL games, WHILE the Turn_Number is less than the Life_Activation_Turn, THE Game_Engine SHALL leave Stones unchanged by any step other than Placement and Go_Capture.

### Requirement 16: Technology Stack

**User Story:** As a developer, I want a defined technology stack, so that the code is consistent and testable.

#### Acceptance Criteria

1. THE Game SHALL implement the Game_Engine, Client, and Game_Server in TypeScript.
2. THE Game_Engine SHALL be implemented as a framework-free module.
3. THE Renderer SHALL draw using HTML Canvas or SVG.
4. THE Game SHALL use Vite to build the Client.
5. THE Game_Server SHALL run on Node.js and communicate with Clients over WebSocket.
6. THE Game SHALL use Vitest for unit tests and fast-check for property-based tests.

## Open Questions

1. **Border-based repetition rule definition (deferred).** The exact definition of Border (adjacent Black-White pairs, Territory boundary, or Group outline) is defined only if superko proves insufficient. The rule is optional and may never be implemented. Superko is active for now. If implemented, Border_Rule_Grace_Turns defaults to 20 and is configurable.
2. **Life_Activation_Turn range.** The accepted range of 1 to 50 (Requirement 13.3) is an unconfirmed default.
3. **Turn_Resolution display.** Requirement 5.6 (show the Board after steps 2 and 4, as the Erase_Animation plus a one-step preview) is an unconfirmed default.