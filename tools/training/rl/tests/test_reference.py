"""The single-game reference port passes every golden case and game."""

from __future__ import annotations

from pyengine import reference as ref


def _board_str(board):
    return "".join(str(c) for c in board)


def _check_state(state, expected, where):
    assert _board_str(state.board) == expected["board"], f"{where}: board"
    assert state.to_move == expected["toMove"], f"{where}: toMove"
    assert state.turn_number == expected["turnNumber"], f"{where}: turnNumber"
    assert state.consecutive_passes == expected["consecutivePasses"], f"{where}: consecutivePasses"
    assert state.status == expected["status"], f"{where}: status"
    if "result" in expected:
        assert state.result == expected["result"], f"{where}: result"


def test_reference_passes_every_golden_case(golden):
    for case in golden("cases"):
        state = ref.state_from_dict(case)
        for i, step in enumerate(case["steps"]):
            where = f"{case['name']} step {i}"
            assert ref.legal_moves(state) == step["legalMoves"], f"{where}: legalMoves"
            got = ref.apply_action(state, step["action"])
            want = step["result"]
            assert got["ok"] == want["ok"], f"{where}: ok ({got})"
            if not want["ok"]:
                assert got["reason"] == want["reason"], f"{where}: reason"
                continue
            _check_state(got["state"], want, where)
            for key, value in want["trace"].items():
                assert got["trace"][key] == value, f"{where}: trace.{key}"
            state = got["state"]


def test_reference_passes_every_golden_game(golden):
    default = golden("meta")["defaultConfig"]
    for game in golden("games"):
        cfg = {**default, **game["config"]}
        initial = {**game["initial"], "config": cfg}
        state = ref.state_from_dict(initial)
        assert ref.legal_moves(state) == game["initial"]["legalMoves"], f"{game['name']}: initial legalMoves"
        for i, ply in enumerate(game["plies"]):
            where = f"{game['name']} ply {i}"
            for rej in ply["rejected"]:
                got = ref.apply_action(state, rej["action"])
                assert not got["ok"] and got["reason"] == rej["reason"], f"{where}: rejected {rej}"
            got = ref.apply_action(state, ply["action"])
            assert got["ok"], f"{where}: action rejected ({got})"
            state = got["state"]
            _check_state(state, ply, where)
            # legal_moves is O(points) applyAction calls; check every ply on 9x9 and
            # every 10th ply (and the last) on larger boards to keep the test fast.
            if cfg["size"] == 9 or i % 10 == 0 or i == len(game["plies"]) - 1:
                assert ref.legal_moves(state) == ply["legalMoves"], f"{where}: legalMoves"
        if "result" in game and game["result"] is not None:
            assert state.result == game["result"], f"{game['name']}: final result"
        score = ref.score_area(state.board, state.config)
        want = game["finalScore"]
        assert score["winner"] == want["winner"], f"{game['name']}: final winner"
        assert score["black"] == want["black"] and score["white"] == want["white"], f"{game['name']}: final score"
