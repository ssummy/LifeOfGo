# Requirements Document

## Introduction

This feature adds an elimination win condition to the Go-Life game engine. When a team loses its last stone during a resolution that belongs to round 6 or later, the game ends immediately with the result reason `elimination`. A round consists of one Black action and one White action: round `r` covers `turnNumber` `2r-1` and `2r`. The rule is configurable through the `eliminationRound` setting (default 5, `0` disables). The Engine decides the outcome. The Protocol, Server, Client and AI consume the result.

## Glossary

- **Engine**: The `@go-life/engine` package, which resolves actions through `applyAction`.
- **Protocol**: The `@go-life/protocol` package, which defines and validates client and server messages.
- **Server**: The `@go-life/server` package, which hosts online rooms and runs the Engine as the authority.
- **Client**: The `@go-life/client` package, including the result panel, the AI search and the spectator playback.
- **Serializer**: The Engine module that converts a game to and from its stored text form by config and move list.
- **Config_Validator**: The Engine function `validateConfig`.
- **Result_Panel**: The Client function `resultView` that builds the headline and score rows for a finished game.
- **Round**: A pair of consecutive actions. Round `r` covers `turnNumber` `2r-1` and `2r`.
- **Resolution**: The complete processing of one action: placement, Go capture, Life step and final Go capture.
- **Stone_Count**: The number of stones of one team on the board.
- **Elimination_Round**: The `eliminationRound` config value, an integer from 0 to 100. A Resolution can eliminate a team only when its Round is greater than this value.
- **Elimination**: The event in which a team's Stone_Count goes from at least 1 to 0 during one Resolution.
- **Armed_Resolution**: A Resolution whose Round is greater than a non-zero Elimination_Round.

## Requirements

### Requirement 1: Elimination Win Condition

**User Story:** As a player, I want the game to end when a team loses its last stone after round 5, so that a wiped-out opponent produces a clear winner.

#### Acceptance Criteria

1. WHEN an Armed_Resolution reduces the Stone_Count of exactly one team from at least 1 to 0, THE Engine SHALL end the game with the other team as winner and the result reason `elimination`.
2. WHEN an Armed_Resolution reduces the Stone_Count of both teams from at least 1 to 0, THE Engine SHALL end the game with winner `draw` and the result reason `elimination`.
3. WHEN an Armed_Resolution removes the last stone of the team that made the action through the Life step, THE Engine SHALL end the game with the opposing team as winner and the result reason `elimination`.
4. WHEN a Resolution has a Round less than or equal to a non-zero Elimination_Round, THE Engine SHALL continue the game regardless of Stone_Count changes.
5. WHEN a team has a Stone_Count of 0 before an Armed_Resolution and the Resolution does not change that count, THE Engine SHALL continue the game.
6. THE Engine SHALL compute the Round of a Resolution as the ceiling of `turnNumber` divided by 2.

### Requirement 2: Elimination Precedence and Result

**User Story:** As a player, I want elimination to take priority over scoring, so that the stated reason for the end of the game is accurate.

#### Acceptance Criteria

1. WHEN an Armed_Resolution causes an Elimination and the action is the second consecutive pass, THE Engine SHALL end the game with the result reason `elimination`.
2. WHEN a game ends with the result reason `elimination`, THE Engine SHALL omit score breakdowns from the result.
3. IF a placement is rejected by the repetition rule, THEN THE Engine SHALL reject the placement without ending the game, even when the placement would cause an Elimination.
4. WHEN a game has ended by elimination, THE Engine SHALL reject any further action with the error `game-over`.

### Requirement 3: Configurable Elimination Round

**User Story:** As a game host, I want to configure or disable the elimination rule, so that I can adjust the game length or play without it.

#### Acceptance Criteria

1. THE Engine SHALL provide a default Elimination_Round of 5.
2. WHERE the Elimination_Round is 0, THE Engine SHALL disable the elimination rule.
3. WHERE the Elimination_Round is a value from 1 to 100, THE Engine SHALL arm the elimination rule for Resolutions whose Round is greater than that value.
4. IF the Elimination_Round is not an integer from 0 to 100, THEN THE Config_Validator SHALL reject the config with an error on the field `eliminationRound`.

### Requirement 4: Serialization Consistency

**User Story:** As a player, I want saved and shared games to replay with the same outcome, so that stored games remain consistent.

#### Acceptance Criteria

1. THE Serializer SHALL write the `eliminationRound` value into the config of every serialized game.
2. WHEN the Serializer parses stored text whose config has no `eliminationRound`, THE Serializer SHALL use an Elimination_Round of 0.
3. FOR ALL valid games of the current version, parsing the serialized text SHALL produce a game equivalent to the original (round-trip property).
4. WHEN the Serializer replays a game that ended by elimination, THE Serializer SHALL produce the same final status and result as the original game.
5. IF a stored move list contains a move after an eliminating move, THEN THE Serializer SHALL return an error that names the move number and the reason `game-over`.

### Requirement 5: Online Play

**User Story:** As an online player, I want both seats to receive the elimination result, so that an online game ends the same way as a local game.

#### Acceptance Criteria

1. THE Protocol SHALL accept an integer from 0 to 100 as the `eliminationRound` value in the config schema.
2. IF a config message contains an `eliminationRound` that is not an integer from 0 to 100, THEN THE Protocol SHALL reject the message.
3. WHERE a `create` message omits `eliminationRound`, THE Server SHALL create the room with an Elimination_Round of 5.
4. THE Protocol SHALL accept `elimination` as a reason in the `ended` message.
5. WHEN the Engine ends a room's game by elimination, THE Server SHALL send an `update` message and then an `ended` message with the reason `elimination` to both seats.
6. WHILE a room's game has ended by elimination, THE Server SHALL stop the automatic pass loop for that room.

### Requirement 6: Result Panel

**User Story:** As a player, I want the result panel to describe an elimination, so that I understand why the game ended.

#### Acceptance Criteria

1. WHEN the result has a winner of `black` or `white` and the reason `elimination`, THE Result_Panel SHALL show the headline "<Team> wins by elimination." with no score rows.
2. WHEN the result has the winner `draw` and the reason `elimination`, THE Result_Panel SHALL show the headline "The game is a draw. Both players lost their last piece." with no score rows.
3. WHEN an online game ends with the reason `elimination`, THE Client SHALL display the same result as a local game.
4. WHEN a spectated game ends by elimination, THE Client SHALL end playback and show the finished controls.

### Requirement 7: AI Evaluation

**User Story:** As a player facing the AI, I want the AI to treat elimination as a decisive outcome, so that it seeks or avoids elimination correctly.

#### Acceptance Criteria

1. WHEN the AI evaluates a state whose result has a winner, THE Client SHALL score the state as a win for that winner and a loss for the other team.
2. WHEN the AI evaluates a state whose result is `draw` by elimination, THE Client SHALL score the state as a draw.
3. WHEN a playout reaches an ended state, THE Client SHALL stop the playout.
4. WHEN one available move causes an Elimination of the opponent and no other move wins immediately, THE Client SHALL choose that move for a fixed seed and iteration budget.
