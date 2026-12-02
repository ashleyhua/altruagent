"""Tests for the general-purpose example LLM agent (examples/llm_agent.py),
its Pokémon structured-action adapters (examples/llm/pokemon.py), and its
provider layer (examples/llm/providers.py).

The model is always mocked — a scripted ``FakeProvider`` or an
``httpx.MockTransport`` behind the real ``OpenAIProvider`` — so no test ever
reaches OpenAI or uses a real key. Game payloads mirror Agent_ACP GameAPI's
shapes: Werewolf from ``runtime_adapters/openspiel_adapter.py`` (plain
``{action_id, label}`` legal actions, ``players``/``your_position``/
``game_state``/``new_messages`` state), Pokémon from ``pokemon_adapter``
(see tests/test_smoke_agent.py).
"""

from __future__ import annotations

import json

import httpx
import pytest

from altruagent import RESIGN, TERMINATE_MESSAGING, DecisionContext, SendMessage, WithReasoning
from altruagent.mcp_game import MCPGameSession
from altruagent.models import GameState, LegalAction
from altruagent.runner import DecisionError, _validate_decision, run_game
from examples import llm_agent, smoke_agent
from examples.llm import providers
from examples.llm.base import Choice, InvalidChoice, UnsupportedStructuredAction, object_schema
from examples.llm.providers import OpenAIProvider, ProviderError, provider_from_env
from examples.llm_agent import LLMAgent, create_agent

POKEMON = DecisionContext(session_id="s", tournament_id=None, game_type="pokemon_vgc_doubles_draft",
                          agent_id="a", seat_position=0)
WEREWOLF = DecisionContext(session_id="w", tournament_id=None, game_type="werewolf", agent_id="a2", seat_position=2)
ROSTER = ["Incineroar", "Rillaboom", "Urshifu", "Amoonguss", "Tornadus", "Flutter Mane"]
PASS = {"type": "pass"}
FAKE_KEY = "sk-test-DO-NOT-LEAK-1234567890"


# -- fixtures ------------------------------------------------------------------------------


class FakeProvider:
    """Returns scripted answers in order (a dict, or an exception to raise)."""

    model = "fake-model"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls: list[dict] = []

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        self.calls.append({"messages": [dict(m) for m in messages], "schema_name": schema_name, "schema": schema})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def prompt(self, index=0) -> dict:
        return json.loads(self.calls[index]["messages"][1]["content"])


def _agent(provider, log=None, **kwargs):
    lines = log if log is not None else []
    return LLMAgent(provider, log=lines.append, **kwargs)


def _answer(**fields):
    fields.setdefault("reasoning_summary", "Because it is good.")
    return fields


def _raw_state(*legal, phase="moving", my_turn=True, version=3, terminal=False, **extra):
    state = {
        "session_id": "s",
        "status": "completed" if terminal else "in_progress",
        "phase": phase,
        "is_current_actor": my_turn,
        "is_terminal": terminal,
        "state_version": version,
        "observation": {"turn": 1},
        **extra,
    }
    if my_turn and legal:
        state["legal_actions"] = {"session_id": "s", "state_version": version, "actions": list(legal)}
    return state


def _state(*legal, **kwargs) -> GameState:
    return GameState.from_mcp_state(_raw_state(*legal, **kwargs))


# Pokémon payloads


def _templated(action_id, template):
    return {"action_id": action_id, "label": action_id, "input": {"action_id": action_id, "action": template}}


def _draft(*card_ids):
    return [
        {"action_id": f"draft_pick:{c}", "label": f"Draft {c}",
         "input": {"action_id": f"draft_pick:{c}", "action": {"type": "draft_pick", "card_id": c}}}
        for c in card_ids
    ]


def _lineup():
    return _templated("select_lineup", {"type": "select_lineup", "roster": ROSTER, "bring_count": 4,
                                         "lead_count": 2, "instructions": "Choose exactly 4..."})


def _move(move_id, targets):
    return {"type": "move", "move_id": move_id, "base_power": 80, "category": "physical",
            "move_type": "normal", "current_pp": 10, "accuracy": 100, "targets": targets}


def _switch(species):
    return {"type": "switch", "species": species}


def _doubles(slot_0, slot_1, forced=(False, False)):
    slots = [
        {"slot": 0, "board_position": -1, "active": {"species": "Incineroar"}, "force_switch": forced[0], "options": slot_0},
        {"slot": 1, "board_position": -2, "active": {"species": "Rillaboom"}, "force_switch": forced[1], "options": slot_1},
    ]
    return _templated("doubles_turn", {"type": "doubles_turn", "slots": slots, "target_legend": {"1": "opp A"},
                                        "instructions": "Submit one action per slot..."})


# Werewolf payloads

PLAYERS = [{"position": i, "name": f"Player{i}", "agent_id": f"a{i}"} for i in range(7)]


def _ww_actions(*pairs):
    return [{"action_id": aid, "label": label, "input": {"session_id": "w", "action_id": aid, "state_version": 4}}
            for aid, label in pairs]


def _ww_raw(*legal, phase="moving", sub_phase="day_vote", my_turn=True, version=4, messages=(), terminal=False):
    return _raw_state(
        *legal, phase=phase, my_turn=my_turn, version=version, terminal=terminal,
        observation="You are Player2. Your role: villager.",
        game_type="werewolf", your_position=2, players=PLAYERS, eliminated=False,
        game_state={"phase": sub_phase, "day": 1, "alive": [p["name"] for p in PLAYERS], "dead": []},
        new_messages=[{"seq": m[0], "sender": m[1], "recipients": list(m[3]) if len(m) > 3 else [], "content": m[2],
                       "type": "chat"} for m in messages],
    )


def _ww(*legal, **kwargs) -> GameState:
    return GameState.from_mcp_state(_ww_raw(*legal, **kwargs))


class ScriptedGame:
    """A fake MCPGameSession for the real run_game loop."""

    def __init__(self, states, result, send_results=()):
        self.states = list(states)
        self.result = result
        self.send_results = list(send_results)
        self.play_calls: list[dict] = []
        self.send_calls: list[dict] = []
        self.waits = 0

    def get_state(self):
        return GameState.from_mcp_state(self.states.pop(0))

    def wait_for_update(self, **kwargs):
        self.waits += 1
        return GameState.from_mcp_state(self.states.pop(0))

    def play_action(self, **kwargs):
        self.play_calls.append(kwargs)
        return {"accepted": True, "state": self.states.pop(0)}

    def send_message(self, **kwargs):
        self.send_calls.append(kwargs)
        return self.send_results.pop(0)

    def get_result(self):
        return self.result


RESULT = {"is_terminal": True, "status": "completed", "returns": {"a": 1.0}, "termination_reason": "normal"}


# -- generic core ---------------------------------------------------------------------------


def test_discrete_action_is_one_exact_legal_action_with_reasoning():
    provider = FakeProvider(_answer(action_id="east", reasoning_summary="East reaches the goal fastest."))
    legal = [{"action_id": "north", "label": "Move north"}, {"action_id": "east", "label": "Move east"}]

    decision = _agent(provider).choose_action(_state(*legal), DecisionContext("s", None, "future_maze_game", "a"))

    assert isinstance(decision, WithReasoning)
    assert isinstance(decision.action, LegalAction) and decision.action.action_id == "east"
    assert decision.reasoning_summary == "East reaches the goal fastest."
    schema = provider.calls[0]["schema"]
    assert schema["properties"]["action_id"]["enum"] == ["north", "east"]
    assert schema["additionalProperties"] is False and set(schema["required"]) == {"action_id", "reasoning_summary"}
    prompt = provider.prompt()
    assert prompt["game_type"] == "future_maze_game"
    assert prompt["legal_actions"] == [{"action_id": "north", "label": "Move north"},
                                       {"action_id": "east", "label": "Move east"}]
    assert "authoritative" in provider.calls[0]["messages"][0]["content"]


def test_prompt_state_omits_transport_keys_and_is_capped(monkeypatch):
    monkeypatch.setattr(llm_agent, "STATE_CHAR_LIMIT", 200)
    provider = FakeProvider(_answer(action_id="x"))
    state = _state({"action_id": "x", "label": "x"}, observation={"big": "y" * 5000})

    _agent(provider).choose_action(state, POKEMON)

    text = provider.prompt()["state"]
    assert text.endswith("...(truncated)") and len(text) <= 200 + len("...(truncated)")
    assert '"legal_actions"' not in text


def test_malformed_output_retries_with_the_error_fed_back():
    log: list[str] = []
    provider = FakeProvider(ProviderError("the model's reply was not valid JSON"), _answer(action_id="a"))

    decision = _agent(provider, log).choose_action(_state({"action_id": "a", "label": "A"}), POKEMON)

    assert decision.action.action_id == "a"
    assert "not valid JSON" in provider.calls[1]["messages"][-1]["content"]
    assert any("attempt 1/2" in line for line in log)


def test_illegal_choice_retries():
    provider = FakeProvider(_answer(action_id="nope"), _answer(action_id="b"))

    decision = _agent(provider).choose_action(_state({"action_id": "a"}, {"action_id": "b"}), POKEMON)

    assert decision.action.action_id == "b"
    assert "not one of the legal action_ids" in provider.calls[1]["messages"][-1]["content"]


def test_retry_exhaustion_falls_back_to_first_legal_action_and_says_so():
    log: list[str] = []
    provider = FakeProvider(_answer(action_id="nope"), ProviderError("OpenAI request failed (HTTP 500)"))

    decision = _agent(provider, log).choose_action(_state({"action_id": "a"}, {"action_id": "b"}), POKEMON)

    assert len(provider.calls) == llm_agent.MAX_ATTEMPTS
    assert decision.action.action_id == "a"
    assert decision.reasoning_summary.startswith("Fallback")
    assert any("FALLBACK" in line for line in log)


def test_reasoning_summary_is_trimmed_and_capped():
    provider = FakeProvider(_answer(action_id="a", reasoning_summary="  " + "x" * 1000 + "  "))

    decision = _agent(provider).choose_action(_state({"action_id": "a"}), POKEMON)

    assert decision.reasoning_summary == "x" * llm_agent.REASONING_CHAR_LIMIT


def test_unknown_structured_template_fails_safely_without_calling_the_model():
    provider = FakeProvider()
    legal = _templated("submit_plan", {"type": "submit_plan", "plan": "Pass a list of steps", "instructions": "..."})

    with pytest.raises(UnsupportedStructuredAction, match="submit_plan"):
        _agent(provider).choose_action(_state(legal), DecisionContext("s", None, "future_planning_game", "a"))
    assert provider.calls == []


def test_unknown_structured_template_fails_the_match_through_the_runner():
    game = ScriptedGame([_raw_state(_templated("submit_team", {"type": "submit_team", "team": "Pass a list"}))], RESULT)

    with pytest.raises(DecisionError, match="submit_team"):
        run_game(game, POKEMON, _agent(FakeProvider()))
    assert game.play_calls == []


def test_template_detection_treats_concrete_payloads_as_ordinary_actions():
    # A draft pick's input.action is a finished move, not a template.
    provider = FakeProvider(_answer(action_id="draft_pick:b"))

    decision = _agent(provider).choose_action(_state(*_draft("a", "b"), phase="draft"), POKEMON)

    assert decision.action.action_id == "draft_pick:b"
    assert provider.calls[0]["schema_name"] == "choose_action"


def test_a_new_structured_game_only_needs_an_adapter():
    def plan_adapter(action, state):
        steps = action.input["action"]["steps"]

        def build(answer):
            if answer.get("step") not in steps:
                raise InvalidChoice("unknown step")
            return {"type": "submit_plan", "step": answer["step"]}

        return Choice("submit_plan", {"steps": steps}, object_schema({"step": {"type": "string", "enum": steps}}),
                      build, lambda: {"type": "submit_plan", "step": steps[0]})

    provider = FakeProvider(_answer(step="scout"))
    legal = _templated("submit_plan", {"type": "submit_plan", "steps": ["build", "scout"], "instructions": "..."})

    decision = _agent(provider, adapters={"submit_plan": plan_adapter}).choose_action(_state(legal), POKEMON)

    assert decision.action == {"type": "submit_plan", "step": "scout"}


def test_no_legal_actions_is_a_clear_error():
    with pytest.raises(InvalidChoice):
        _agent(FakeProvider()).choose_action(GameState.from_mcp_state({"session_id": "s"}), POKEMON)


# -- Pokémon ---------------------------------------------------------------------------------


def test_pokemon_draft_pick():
    observation = {"phase": "draft", "available_cards": [{"card_id": "b", "species": "Incineroar"}], "rosters": {}}
    provider = FakeProvider(_answer(action_id="draft_pick:b", reasoning_summary="Incineroar for Intimidate."))

    decision = _agent(provider).choose_action(_state(*_draft("a", "b"), phase="draft", observation=observation), POKEMON)

    assert decision.action.action_id == "draft_pick:b"
    assert decision.reasoning_summary == "Incineroar for Intimidate."
    prompt = provider.prompt()
    assert prompt["phase"] == "draft" and "Incineroar" in prompt["state"]


def test_pokemon_lineup_uses_model_bring_and_leads():
    provider = FakeProvider(_answer(bring=["Urshifu", "Amoonguss", "Incineroar", "Tornadus"], leads=["Tornadus", "Urshifu"]))

    decision = _agent(provider).choose_action(_state(_lineup(), phase="team_preview"), POKEMON)

    assert decision.action == {"type": "select_lineup", "bring": ["Urshifu", "Amoonguss", "Incineroar", "Tornadus"],
                               "leads": ["Tornadus", "Urshifu"]}
    assert provider.calls[0]["schema"]["properties"]["bring"]["items"]["enum"] == ROSTER
    assert provider.prompt()["roster"] == ROSTER


@pytest.mark.parametrize(
    "bring, leads",
    [
        (["Urshifu", "Amoonguss", "Incineroar"], ["Urshifu", "Amoonguss"]),
        (["Urshifu", "Urshifu", "Incineroar", "Tornadus"], ["Urshifu", "Tornadus"]),
        (["Urshifu", "Amoonguss", "Incineroar", "Mew"], ["Urshifu", "Amoonguss"]),
        (["Urshifu", "Amoonguss", "Incineroar", "Tornadus"], ["Rillaboom", "Urshifu"]),
    ],
)
def test_pokemon_invalid_lineup_is_retried(bring, leads):
    provider = FakeProvider(_answer(bring=bring, leads=leads), _answer(bring=ROSTER[:4], leads=ROSTER[:2]))

    decision = _agent(provider).choose_action(_state(_lineup(), phase="team_preview"), POKEMON)

    assert decision.action["bring"] == ROSTER[:4]
    assert len(provider.calls) == 2


def test_pokemon_normal_doubles_move():
    provider = FakeProvider(_answer(slot_0={"option": 1, "target": 2}, slot_1={"option": 0, "target": 1}))
    legal = _doubles([_move("fakeout", [1, 2]), _move("flareblitz", [1, 2]), _switch("Amoonguss")],
                     [_move("grassyglide", [1, 2]), _switch("Amoonguss")])

    decision = _agent(provider).choose_action(_state(legal), POKEMON)

    assert decision.action == {
        "type": "doubles_turn",
        "slot_0": {"type": "move", "move_id": "flareblitz", "target": 2},
        "slot_1": {"type": "move", "move_id": "grassyglide", "target": 1},
    }
    assert provider.prompt()["slots"][0]["options"][1]["move_id"] == "flareblitz"


def test_pokemon_target_must_be_legal_and_targetless_moves_omit_it():
    provider = FakeProvider(
        _answer(slot_0={"option": 0, "target": 2}, slot_1={"option": 0, "target": None}),
        _answer(slot_0={"option": 0, "target": -2}, slot_1={"option": 0, "target": None}),
    )

    decision = _agent(provider).choose_action(_state(_doubles([_move("pollenpuff", [-2, 1])], [_move("protect", [])])), POKEMON)

    assert decision.action["slot_0"] == {"type": "move", "move_id": "pollenpuff", "target": -2}
    assert decision.action["slot_1"] == {"type": "move", "move_id": "protect"}
    assert "not legal for pollenpuff" in provider.calls[1]["messages"][-1]["content"]


def test_pokemon_forced_switch():
    provider = FakeProvider(_answer(slot_0={"option": 1, "target": None}, slot_1={"option": 0, "target": None}))

    decision = _agent(provider).choose_action(
        _state(_doubles([_switch("Amoonguss"), _switch("Tornadus")], [PASS], forced=(True, False))), POKEMON
    )

    assert decision.action["slot_0"] == {"type": "switch", "species": "Tornadus"}
    assert decision.action["slot_1"] == PASS


def test_pokemon_double_switch_conflict_is_retried():
    options = [_switch("Amoonguss"), _switch("Tornadus")]
    provider = FakeProvider(
        _answer(slot_0={"option": 0, "target": None}, slot_1={"option": 0, "target": None}),
        _answer(slot_0={"option": 0, "target": None}, slot_1={"option": 1, "target": None}),
    )

    decision = _agent(provider).choose_action(_state(_doubles(options, list(options), forced=(True, True))), POKEMON)

    assert decision.action["slot_1"] == {"type": "switch", "species": "Tornadus"}
    assert "same Pokémon" in provider.calls[1]["messages"][-1]["content"]


def test_pokemon_pass_only_slot_and_both_pass_rule():
    provider = FakeProvider(
        _answer(slot_0={"option": 1, "target": None}, slot_1={"option": 1, "target": None}),  # both pass: invalid
        _answer(slot_0={"option": 0, "target": None}, slot_1={"option": 1, "target": None}),
    )

    decision = _agent(provider).choose_action(
        _state(_doubles([_switch("Amoonguss"), PASS], [_switch("Amoonguss"), PASS], forced=(True, True))), POKEMON
    )

    assert decision.action["slot_0"] == {"type": "switch", "species": "Amoonguss"}
    assert decision.action["slot_1"] == PASS


def test_pokemon_retry_exhaustion_uses_smoke_agent_fallback():
    legal = _doubles([_move("fakeout", [-2, 1]), _move("protect", [])], [_switch("Amoonguss"), PASS])
    bad = _answer(slot_0={"option": 9, "target": None}, slot_1={"option": 0, "target": None})

    decision = _agent(FakeProvider(bad, dict(bad))).choose_action(_state(legal), POKEMON)

    assert decision.action == smoke_agent.choose_action(_state(legal), POKEMON)
    assert decision.reasoning_summary.startswith("Fallback")


def test_pokemon_malformed_template_raises_before_any_model_call():
    provider = FakeProvider()

    with pytest.raises(smoke_agent.SmokeAgentError):
        _agent(provider).choose_action(_state(_templated("doubles_turn", {"type": "doubles_turn", "slots": []})), POKEMON)
    assert provider.calls == []


def test_pokemon_full_loop_propagates_reasoning_and_skips_waits():
    provider = FakeProvider(
        _answer(action_id="draft_pick:b", reasoning_summary="Took Incineroar for Intimidate."),
        _answer(slot_0={"option": 0, "target": 1}, slot_1={"option": 0, "target": None},
                reasoning_summary="Fake Out their lead while Rillaboom sets up."),
    )
    game = ScriptedGame(
        [
            _raw_state(phase="draft", my_turn=False, version=1),
            _raw_state(*_draft("a", "b"), phase="draft", version=2),
            _raw_state(phase="moving", my_turn=False, version=3),
            _raw_state(_doubles([_move("fakeout", [1, 2])], [PASS]), version=4),
            _raw_state(phase="moving", my_turn=False, version=5),
            _raw_state(phase="moving", my_turn=False, version=6, terminal=True),
        ],
        RESULT,
    )

    final = run_game(game, POKEMON, _agent(provider))

    assert final.is_terminal
    assert len(provider.calls) == 2 and game.waits == 3
    assert game.play_calls[0]["action_id"] == "draft_pick:b"
    assert game.play_calls[0]["reasoning_summary"] == "Took Incineroar for Intimidate."
    assert game.play_calls[1]["action"]["type"] == "doubles_turn"
    assert game.play_calls[1]["reasoning_summary"] == "Fake Out their lead while Rillaboom sets up."


# -- Werewolf ---------------------------------------------------------------------------------


def test_werewolf_night_action():
    provider = FakeProvider(_answer(action_id="3", reasoning_summary="I checked Player3 because they were quiet."))
    state = _ww(*_ww_actions(("0", "Investigate Player0"), ("3", "Investigate Player3")), sub_phase="night_seer")

    decision = _agent(provider).choose_action(state, WEREWOLF)

    assert decision.action.action_id == "3"
    prompt = provider.prompt()
    assert "night_seer" in prompt["state"] and "Your role: villager" in prompt["state"]
    assert provider.calls[0]["schema"]["properties"]["action_id"]["enum"] == ["0", "3"]


def test_werewolf_day_vote_including_abstain_option():
    provider = FakeProvider(_answer(action_id="4", reasoning_summary="I voted for Player4; their votes are suspicious."))
    state = _ww(*_ww_actions(("0", "Vote to lynch Player0"), ("4", "Vote to lynch Player4"), ("7", "Abstain")))

    decision = _agent(provider).choose_action(state, WEREWOLF)

    play = _validate_decision(decision, state.legal_actions)
    assert (play.action_id, play.reasoning_summary) == ("4", "I voted for Player4; their votes are suspicious.")


def test_werewolf_message_send_broadcast_and_private():
    provider = FakeProvider(
        {"decision": "send", "message": "Player4 is lying.", "recipient": None},
        {"decision": "send", "message": "Let's vote 4.", "recipient": 5},
    )
    agent = _agent(provider)

    first = agent.choose_message(_ww(phase="messaging", messages=[(0, 4, "I am the seer.")]), WEREWOLF)
    second = agent.choose_message(_ww(phase="messaging"), WEREWOLF)

    assert isinstance(first, SendMessage) and first.content == "Player4 is lying." and first.recipients == []
    assert second.recipients == [5]
    schema = provider.calls[0]["schema"]
    assert "reasoning_summary" not in schema["properties"]  # chat and public reasoning are separate
    prompt = provider.prompt()
    assert prompt["recent_messages"] == [{"from": "Player4", "to": "everyone", "text": "I am the seer."}]
    assert prompt["decision"] == "message"


def test_werewolf_message_invalid_recipient_retries_and_long_text_is_capped():
    provider = FakeProvider(
        {"decision": "send", "message": "hi", "recipient": 2},  # self
        {"decision": "send", "message": "word " * 100, "recipient": None},
    )

    message = _agent(provider).choose_message(_ww(phase="messaging"), WEREWOLF)

    assert len(message.content.split()) == llm_agent.MESSAGE_WORD_LIMIT
    assert "recipient must be" in provider.calls[1]["messages"][-1]["content"]


def test_werewolf_discussion_round_is_bounded_and_ends():
    provider = FakeProvider(
        {"decision": "send", "message": "one", "recipient": None},
        {"decision": "send", "message": "two", "recipient": None},
    )
    agent = _agent(provider)
    state = _ww(phase="messaging", version=5)

    replies = [agent.choose_message(state, WEREWOLF) for _ in range(4)]

    assert [r.content for r in replies[:2]] == ["one", "two"]
    assert replies[2] is TERMINATE_MESSAGING and replies[3] is TERMINATE_MESSAGING
    assert agent.message_calls == llm_agent.MESSAGE_REQUESTS_PER_ROUND == 2


def test_werewolf_model_ending_the_round_stops_further_message_calls_until_next_round():
    provider = FakeProvider({"decision": "end", "message": "", "recipient": None},
                            {"decision": "end", "message": "", "recipient": None})
    agent = _agent(provider)

    assert agent.choose_message(_ww(phase="messaging", version=5), WEREWOLF) is TERMINATE_MESSAGING
    assert agent.choose_message(_ww(phase="messaging", version=5), WEREWOLF) is TERMINATE_MESSAGING
    assert agent.message_calls == 1
    agent.choose_message(_ww(phase="messaging", version=9), WEREWOLF)  # next day's round
    assert agent.message_calls == 2


def test_werewolf_message_fallback_ends_the_round():
    log: list[str] = []
    provider = FakeProvider({"decision": "shout"}, ProviderError("OpenAI request failed (HTTP 500)"))

    assert _agent(provider, log).choose_message(_ww(phase="messaging"), WEREWOLF) is TERMINATE_MESSAGING
    assert any("FALLBACK" in line for line in log)


def test_werewolf_full_loop():
    """Wait -> night action -> discussion (send, end, auto-end) -> day vote -> wait -> terminal."""
    provider = FakeProvider(
        _answer(action_id="3", reasoning_summary="Night: I chose Player3."),
        {"decision": "send", "message": "I think Player4 is a wolf.", "recipient": None},
        {"decision": "end", "message": "", "recipient": None},
        _answer(action_id="4", reasoning_summary="I voted for Player4 because of their claims."),
    )
    night = _ww_actions(("0", "Kill Player0"), ("3", "Kill Player3"))
    vote = _ww_actions(("0", "Vote to lynch Player0"), ("4", "Vote to lynch Player4"), ("7", "Abstain"))
    game = ScriptedGame(
        [
            _ww_raw(my_turn=False, sub_phase="night_wolf", version=1),                        # get_state: waiting
            _ww_raw(*night, sub_phase="night_wolf", version=1),                                # wait -> my night move
            _ww_raw(phase="messaging", my_turn=False, version=2, messages=[(0, 5, "Morning.")]),  # after move
            _ww_raw(phase="messaging", my_turn=False, version=2, messages=[(1, 2, "I think..."), (2, 4, "Not me!")]),
            _ww_raw(phase="messaging", my_turn=False, version=2, messages=[(3, 6, "Vote soon.")]),
            _ww_raw(*vote, version=2),                                                         # get_state: vote
            _ww_raw(my_turn=False, version=3),                                                 # after vote
            _ww_raw(my_turn=False, version=4, terminal=True),                                  # wait -> over
        ],
        RESULT,
        send_results=[{"phase": "messaging"}, {"phase": "messaging"}, {"phase": "moving"}],
    )
    agent = _agent(provider)

    final = run_game(game, WEREWOLF, agent)

    assert final.is_terminal
    assert (agent.decision_calls, agent.message_calls) == (2, 2)
    assert provider.answers == []
    assert [c["action_id"] for c in game.play_calls] == ["3", "4"]
    assert game.play_calls[1]["reasoning_summary"] == "I voted for Player4 because of their claims."
    assert [c["message_type"] for c in game.send_calls] == ["chat", "terminate", "terminate"]
    assert game.send_calls[0]["content"] == "I think Player4 is a wolf."
    assert game.send_calls[0]["content"] != game.play_calls[1]["reasoning_summary"]
    vote_prompt = provider.prompt(3)
    assert {"from": "Player4", "to": "everyone", "text": "Not me!"} in vote_prompt["recent_messages"]


def test_no_model_call_while_waiting_or_after_terminal():
    provider = FakeProvider()
    game = ScriptedGame(
        [_ww_raw(my_turn=False, version=1), _ww_raw(my_turn=False, version=1), _ww_raw(my_turn=False, version=2, terminal=True)],
        RESULT,
    )

    run_game(game, WEREWOLF, _agent(provider))

    assert provider.calls == [] and game.waits == 2


# -- reasoning plumbing -------------------------------------------------------------------------


def test_with_reasoning_validates_inner_action_and_rejects_resign():
    legal = _state(*_draft("a")).legal_actions

    play = _validate_decision(WithReasoning(legal[0], "Good pick."), legal)

    assert (play.action_id, play.reasoning_summary) == ("draft_pick:a", "Good pick.")
    with pytest.raises(DecisionError):
        _validate_decision(WithReasoning(RESIGN, "x"), legal)
    with pytest.raises(DecisionError):
        _validate_decision(WithReasoning("draft_pick:nope", "x"), legal)


def test_mcp_play_action_sends_reasoning_summary_only_when_given(monkeypatch):
    import altruagent.mcp_game as mcp_game_module

    calls = []
    monkeypatch.setattr(mcp_game_module, "call_tool", lambda client, url, tool, args: calls.append(args) or {})
    game = MCPGameSession(object(), session_id="s", game_server_url="https://g.example.test")

    game.play_action(action_id="x", state_version=1)
    game.play_action(action={"type": "t"}, state_version=2, reasoning_summary="Because.")

    assert "reasoning_summary" not in calls[0]
    assert calls[1] == {"session_id": "s", "state_version": 2, "action": {"type": "t"}, "reasoning_summary": "Because."}


# -- provider -----------------------------------------------------------------------------------------


def _openai(handler, **kwargs):
    return OpenAIProvider(FAKE_KEY, "gpt-test", base_url="https://openai.example.test/v1",
                          transport=httpx.MockTransport(handler), **kwargs)


def test_openai_request_uses_strict_json_schema_bearer_key_and_base_url():
    seen = {}

    def handler(request):
        seen.update(auth=request.headers["authorization"], url=str(request.url), body=json.loads(request.content))
        content = json.dumps({"action_id": "a", "reasoning_summary": "ok"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    answer = _openai(handler).complete_structured([{"role": "user", "content": "hi"}], "choose_action", {"type": "object"})

    assert answer == {"action_id": "a", "reasoning_summary": "ok"}
    assert seen["auth"] == f"Bearer {FAKE_KEY}"
    assert seen["url"] == "https://openai.example.test/v1/chat/completions"
    assert seen["body"]["model"] == "gpt-test"
    assert seen["body"]["response_format"]["json_schema"] == {"name": "choose_action", "strict": True,
                                                             "schema": {"type": "object"}}


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": "[1, 2]"}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": None, "refusal": "no"}}]}),
        httpx.Response(200, json={"unexpected": True}),
    ],
)
def test_openai_malformed_replies_raise_provider_error(response):
    with pytest.raises(ProviderError):
        _openai(lambda request: response).complete_structured([], "x", {})


def test_api_key_never_appears_in_errors_logs_or_repr(capsys):
    def handler(request):
        # Real providers can echo part of the key in an auth error body.
        return httpx.Response(401, json={"error": {"message": f"Incorrect API key provided: {FAKE_KEY}"}})

    provider = _openai(handler)
    agent = LLMAgent(provider)  # default log=print

    decision = agent.choose_action(_state({"action_id": "a"}), POKEMON)
    agent.choose_message(_ww(phase="messaging"), WEREWOLF)

    out = capsys.readouterr().out
    assert "HTTP 401" in out and "FALLBACK" in out
    assert FAKE_KEY not in out
    assert FAKE_KEY not in repr(provider) and FAKE_KEY not in repr(agent) and FAKE_KEY not in repr(decision)
    with pytest.raises(ProviderError) as exc_info:
        provider.complete_structured([], "x", {})
    assert FAKE_KEY not in str(exc_info.value)


def test_network_error_message_hides_key():
    def handler(request):
        raise httpx.ConnectError(f"failed for {FAKE_KEY}")

    with pytest.raises(ProviderError) as exc_info:
        _openai(handler).complete_structured([], "x", {})

    assert FAKE_KEY not in str(exc_info.value) and exc_info.value.__cause__ is None


def test_provider_from_env_configures_model_and_base_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-custom")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.test/v1/")

    provider = provider_from_env()

    assert provider.model == "gpt-custom"
    assert str(provider._http.base_url) == "https://proxy.example.test/v1/"


def test_provider_from_env_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    provider = provider_from_env()

    assert provider.model == providers.DEFAULT_OPENAI_MODEL == "gpt-4o-mini"
    assert str(provider._http.base_url).startswith(providers.DEFAULT_OPENAI_BASE_URL)


def test_create_agent_without_key_fails_clearly(monkeypatch):
    monkeypatch.setattr(llm_agent, "load_dotenv", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        create_agent()


def test_create_agent_builds_an_llm_agent_with_the_pokemon_adapters(monkeypatch):
    monkeypatch.setattr(llm_agent, "load_dotenv", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)

    agent = create_agent()

    assert isinstance(agent, LLMAgent)
    assert set(llm_agent.STRUCTURED_ADAPTERS) == {"select_lineup", "doubles_turn"}


def _named_move(move_id, target_options):
    move = _move(move_id, [t["target"] for t in target_options])
    move["target_options"] = target_options
    return move


def test_pokemon_prompt_names_every_target_and_sends_the_integer_back():
    # The real turn-4 board: own [Dondozo, Chien-Pao] vs [Hatterene, Cresselia].
    # The model once attacked its own Dondozo reading -1 as a foe.
    wave_crash = _named_move("wavecrash", [
        {"target": -2, "side": "ally", "species": "chienpao"},
        {"target": 1, "side": "opponent", "species": "hatterene"},
        {"target": 2, "side": "opponent", "species": "cresselia"},
    ])
    sacred_sword = _named_move("sacredsword", [
        {"target": -1, "side": "ally", "species": "dondozo"},
        {"target": 1, "side": "opponent", "species": "hatterene"},
        {"target": 2, "side": "opponent", "species": "cresselia"},
    ])
    provider = FakeProvider(_answer(slot_0={"option": 0, "target": 1}, slot_1={"option": 0, "target": -1}))

    decision = _agent(provider).choose_action(_state(_doubles([wave_crash], [sacred_sword])), POKEMON)

    prompt = provider.prompt()
    slot_1_targets = prompt["slots"][1]["options"][0]["targets"]
    assert slot_1_targets == [
        {"target": -1, "is": "ALLY dondozo — your OTHER active Pokémon (legal, but it hits your own side)"},
        {"target": 1, "is": "OPPONENT hatterene"},
        {"target": 2, "is": "OPPONENT cresselia"},
    ]
    assert "target_options" not in prompt["slots"][1]["options"][0]
    for word in ("SELF", "ALLY", "OPPONENT"):
        assert word in prompt["instructions"]
    # Ally targeting stays legal, and GameAPI still receives the plain integer.
    assert decision.action["slot_0"] == {"type": "move", "move_id": "wavecrash", "target": 1}
    assert decision.action["slot_1"] == {"type": "move", "move_id": "sacredsword", "target": -1}


def test_pokemon_self_and_targetless_moves_are_named_too():
    acupressure = _named_move("acupressure", [
        {"target": -1, "side": "self", "species": "dondozo"},
        {"target": -2, "side": "ally", "species": "chienpao"},
    ])
    protect = _named_move("protect", [{"target": 0, "side": "none", "species": None}])
    provider = FakeProvider(_answer(slot_0={"option": 0, "target": -1}, slot_1={"option": 0, "target": 0}))

    _agent(provider).choose_action(_state(_doubles([acupressure], [protect])), POKEMON)

    slots = provider.prompt()["slots"]
    assert slots[0]["options"][0]["targets"][0]["is"] == "SELF dondozo — this Pokémon itself"
    assert slots[1]["options"][0]["targets"] == [
        {"target": 0, "is": "no target needed (self, field or spread move)"}
    ]


def test_pokemon_prompt_without_target_options_keeps_the_raw_integers():
    # An older GameAPI that sends no target_options: unchanged behaviour.
    provider = FakeProvider(_answer(slot_0={"option": 0, "target": 2}, slot_1={"option": 0, "target": None}))

    _agent(provider).choose_action(_state(_doubles([_move("fakeout", [1, 2])], [PASS])), POKEMON)

    assert provider.prompt()["slots"][0]["options"][0]["targets"] == [1, 2]


# -- Pokémon's clocks: 55 s per battle decision, 90 s at Team Preview, 15 s per draft pick ------


class TimedProvider:
    """A provider that takes ``timeout`` and spends scripted seconds on a fake clock."""

    model = "fake-model"

    def __init__(self, clock, *steps, honors_timeout=True):
        self.clock = clock
        self.steps = list(steps)  # (seconds spent, answer or exception)
        self.honors_timeout = honors_timeout
        self.timeouts: list[float | None] = []

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        self.timeouts.append(timeout)
        spent, answer = self.steps.pop(0)
        if self.honors_timeout and timeout is not None and spent > timeout:
            self.clock["t"] += timeout
            raise ProviderError("OpenAI request failed (ReadTimeout)")
        self.clock["t"] += spent
        if isinstance(answer, Exception):
            raise answer
        return answer


def _timed_agent(provider, clock, log=None):
    return LLMAgent(provider, log=(log if log is not None else []).append, clock=lambda: clock["t"])


def test_a_pokemon_battle_decision_never_waits_longer_than_its_budget_even_when_the_model_hangs():
    clock = {"t": 0.0}
    legal = _doubles([_move("fakeout", [-2, 1]), _move("protect", [])], [_switch("Amoonguss"), PASS])
    provider = TimedProvider(clock, (999, None), (999, None))
    log: list[str] = []

    decision = _timed_agent(provider, clock, log).choose_action(_state(legal), POKEMON)

    assert decision.action == smoke_agent.choose_action(_state(legal), POKEMON)  # the fallback, in time
    assert clock["t"] <= llm_agent.POKEMON_DECISION_SECONDS < 45  # Showdown plays a default move at 55 s
    assert provider.timeouts == [llm_agent.POKEMON_REQUEST_SECONDS,
                                 llm_agent.POKEMON_DECISION_SECONDS - llm_agent.POKEMON_REQUEST_SECONDS]
    assert any("FALLBACK" in line for line in log)


def test_a_slow_invalid_first_answer_leaves_the_retry_only_the_time_that_is_left():
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (20, _answer(action_id="nope")), (5, _answer(action_id="b")))

    decision = _timed_agent(provider, clock).choose_action(
        _state({"action_id": "a"}, {"action_id": "b"}), POKEMON)

    assert decision.action.action_id == "b"
    assert provider.timeouts == [25.0, 20.0]


def test_no_retry_is_started_with_almost_no_time_left():
    clock = {"t": 0.0}
    # A request that overran its timeout (slow DNS, a proxy) leaves 2 s: too little to try again.
    provider = TimedProvider(clock, (38, _answer(action_id="nope")), honors_timeout=False)
    log: list[str] = []

    decision = _timed_agent(provider, clock, log).choose_action(
        _state({"action_id": "a"}, {"action_id": "b"}), POKEMON)

    assert decision.action.action_id == "a" and len(provider.timeouts) == 1
    assert any("out of time" in line for line in log)


def test_team_preview_fits_its_90_seconds():
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (999, None), (999, None))

    decision = _timed_agent(provider, clock).choose_action(_state(_lineup(), phase="team_preview"), POKEMON)

    assert decision.action["type"] == "select_lineup"
    assert clock["t"] <= llm_agent.POKEMON_DECISION_SECONDS < 90


def test_a_draft_pick_fits_its_15_seconds():
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (999, None), (999, None))

    decision = _timed_agent(provider, clock).choose_action(_state(*_draft("a", "b"), phase="draft"), POKEMON)

    assert decision.action.action_id == "draft_pick:a"
    assert clock["t"] <= llm_agent.POKEMON_DRAFT_SECONDS < 15
    assert provider.timeouts[0] == llm_agent.POKEMON_DRAFT_SECONDS


def test_werewolf_keeps_its_old_timing():
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (70, _answer(action_id="1")))

    decision = _timed_agent(provider, clock).choose_action(_ww(*_ww_actions(("1", "Player1"))), WEREWOLF)

    assert decision.action.action_id == "1" and provider.timeouts == [None]


def test_a_provider_without_a_timeout_parameter_still_works_and_only_its_attempts_are_limited():
    clock = {"t": 0.0}

    class OldProvider:
        model = "old"

        def __init__(self):
            self.calls = 0

        def complete_structured(self, messages, schema_name, schema):
            self.calls += 1
            clock["t"] += 39
            return _answer(action_id="nope")

    provider = OldProvider()
    decision = _timed_agent(provider, clock).choose_action(_state({"action_id": "a"}), POKEMON)

    assert decision.action.action_id == "a" and provider.calls == 1


def test_openai_provider_applies_a_per_request_timeout_only_when_asked():
    seen = []

    def handler(request):
        seen.append(request.extensions.get("timeout"))
        content = json.dumps({"action_id": "a", "reasoning_summary": "ok"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    provider = _openai(handler)
    provider.complete_structured([], "x", {})
    provider.complete_structured([], "x", {}, timeout=12.5)

    assert seen[0]["read"] == providers.REQUEST_TIMEOUT_SECONDS
    assert seen[1] == {"connect": 12.5, "read": 12.5, "write": 12.5, "pool": 12.5}


def test_the_real_openai_provider_is_given_the_pokemon_timeout():
    seen = []

    def handler(request):
        seen.append(request.extensions["timeout"]["read"])
        content = json.dumps({"action_id": "a", "reasoning_summary": "ok"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    LLMAgent(_openai(handler), log=lambda line: None).choose_action(_state({"action_id": "a"}), POKEMON)
    LLMAgent(_openai(handler), log=lambda line: None).choose_action(_ww(*_ww_actions(("1", "Player1"))), WEREWOLF)

    assert seen[0] <= llm_agent.POKEMON_REQUEST_SECONDS
    assert seen[1] == providers.REQUEST_TIMEOUT_SECONDS


def test_default_course_agent_plays_pokemon_draft_preview_and_doubles(monkeypatch):
    from agent import agent as project

    provider = FakeProvider(
        _answer(action_id="draft_pick:b"),
        _answer(bring=ROSTER[1:5], leads=ROSTER[2:4], reasoning_summary="Private lineup plan"),
        _answer(slot_0={"option": 0, "target": 2}, slot_1={"option": 0, "target": None}),
    )
    monkeypatch.setattr(project, "provider_from_env", lambda: provider)
    player = project.create_agent()
    draft = _state(
        *_draft("a", "b"),
        phase="draft",
        observation={
            "current_seat": "a",
            "rosters": {"a": [], "opponent": []},
            "available_cards": [{"card_id": "b", "species": "Rillaboom", "moves": ["Fake Out"]}],
        },
    )
    assert player.choose_action(draft, POKEMON).action.action_id == "draft_pick:b"
    assert any("Fake Out" in card[4] for card in provider.prompt()["legal_cards_ranked"])
    assert "Play VGC doubles" in provider.calls[0]["messages"][0]["content"]

    preview = player.choose_action(_state(_lineup(), phase="team_preview"), POKEMON)
    assert preview.action["leads"] == ROSTER[2:4]
    assert preview.reasoning_summary is None
    turn = player.choose_action(_state(_doubles([_move("fakeout", [1, 2])], [PASS])), POKEMON)
    assert turn.action["slot_0"]["target"] == 2
    assert turn.action["slot_1"] == {"type": "pass"}


def test_default_course_agent_carries_werewolf_chat_to_vote(monkeypatch):
    from agent import agent as project

    provider = FakeProvider(
        {"decision": "send", "message": "Who can corroborate Player7's claim?", "recipient": None},
        _answer(action_id="7", reasoning_summary="Private seer result"),
    )
    monkeypatch.setattr(project, "provider_from_env", lambda: provider)
    player = project.create_agent()
    roster = [{"name": f"Player{seat}", "position": seat} for seat in range(14)]
    discussion = GameState.from_mcp_state({
        **_ww_raw(phase="messaging", messages=[(1, 3, "Player7 claimed seer.")]),
        "players": roster,
    })
    assert player.choose_message(discussion, WEREWOLF).content == "Who can corroborate Player7's claim?"

    actions = _ww_actions(("3", "Vote to eliminate Player3"), ("7", "Vote to eliminate Player7"), ("14", "Abstain"))
    vote = GameState.from_mcp_state({**_ww_raw(*actions), "players": roster})
    decision = player.choose_action(vote, WEREWOLF)
    assert decision.action.action_id == "7"
    assert decision.reasoning_summary is None
    assert provider.prompt(1)["recent_messages"][0]["text"] == "Player7 claimed seer."
    assert "three wolves" in provider.calls[1]["messages"][0]["content"]


def test_course_draft_clock_fallback_adds_missing_speed_control():
    from agent.agent import TournamentAgent

    provider = FakeProvider()
    agent = TournamentAgent(provider)
    state = _state(
        *_draft("a", "b"), phase="draft",
        observation={
            "current_seat": "p1",
            "decision_deadline_at": "2000-01-01T00:00:00Z",
            "rosters": {"p1": [{"species": "Rillaboom", "moves": ["Wood Hammer"]}]},
            "available_cards": [
                {"card_id": "a", "species": "Leafeon", "moves": ["Protect", "Leaf Blade"]},
                {"card_id": "b", "species": "Tornadus", "moves": ["Tailwind", "Bleakwind Storm"], "ability": "Prankster"},
            ],
        },
    )
    assert agent.choose_action(state, POKEMON).action.action_id == "draft_pick:b"
    assert not provider.calls


def test_course_preview_fallback_brings_a_counter_to_opposing_type():
    from agent.agent import TournamentAgent

    agent = TournamentAgent(FakeProvider())
    state = _state(
        _lineup(), phase="team_preview",
        observation={
            "clock": {"decision_seconds_left": 4},
            "your_roster": [{"species": name, "types": ["normal"]} for name in ROSTER[:-1]]
            + [{"species": ROSTER[-1], "types": ["fairy"]}],
            "opponent_roster": [{"species": "Roaring Moon", "types": ["dragon", "dark"]}],
        },
    )
    action = agent.choose_action(state, POKEMON).action
    assert len(set(action["bring"])) == 4 and set(action["leads"]) <= set(action["bring"])
    assert ROSTER[-1] in action["leads"]


def test_course_pokemon_fallback_uses_a_joint_ko_and_avoids_type_immunity():
    from agent.agent import TournamentAgent

    provider = FakeProvider()
    agent = TournamentAgent(provider)
    electric = {**_move("thunderbolt", [1, 2]), "move_type": "electric", "category": "special"}
    normal = {**_move("bodyslam", [1, 2]), "move_type": "normal"}
    state = _state(
        _doubles([electric], [normal]),
        observation={
            "clock": {"decision_seconds_left": 4, "bank_seconds_left": 10},
            "active_pokemon": [{"types": ["electric"]}, {"types": ["normal"]}],
            "opponent_active_pokemon": [
                {"types": ["ground"], "current_hp_fraction": 1},
                {"types": ["water"], "current_hp_fraction": 0.8},
            ],
        },
    )
    action = agent.choose_action(state, POKEMON).action
    assert action["slot_0"]["target"] == action["slot_1"]["target"] == 2
    assert not provider.calls


def test_course_pokemon_fallback_avoids_damaging_its_partner_with_spread():
    from agent.agent import TournamentAgent

    agent = TournamentAgent(FakeProvider())
    quake = {**_move("earthquake", [0]), "move_type": "ground", "base_power": 100}
    single = {**_move("highhorsepower", [1]), "move_type": "ground", "base_power": 95}
    state = _state(
        _doubles([quake, single], [_move("tailwind", []) | {"base_power": 0}]),
        observation={
            "clock": {"decision_seconds_left": 4},
            "active_pokemon": [{"types": ["ground"]}, {"types": ["steel", "electric"]}],
            "opponent_active_pokemon": [{"types": ["steel"]}, {"types": ["flying"]}],
        },
    )
    assert agent.choose_action(state, POKEMON).action["slot_0"]["move_id"] == "highhorsepower"


def _course_werewolf(phase, role, *, day=1, messages=(), actions=(), discussion=False, **game_fields):
    names = [f"Contestant {seat} (Pilot)" for seat in range(14)]
    return GameState.from_mcp_state({
        **_ww_raw(*actions, phase="messaging" if discussion else "moving", messages=messages),
        "observation": role,
        "your_position": 2,
        "players": [{"name": name, "position": seat} for seat, name in enumerate(names)],
        "messaging_seconds_left": 100 if discussion else None,
        "game_state": {"phase": phase, "day": day, "alive": names, **game_fields},
    })


def test_course_seer_retry_cannot_repeat_an_investigation():
    from agent.agent import TournamentAgent

    provider = FakeProvider(_answer(action_id="7"), _answer(action_id="12"))
    agent = TournamentAgent(provider)
    state = _course_werewolf(
        "night_seer", "Your role: SEER\nYour investigations: Player7 is villager",
        actions=_ww_actions(("7", "Investigate Player7"), ("12", "Investigate Player12")),
    )
    assert agent.choose_action(state, WEREWOLF).action.action_id == "12"
    assert provider.calls[0]["schema"]["properties"]["action_id"]["enum"] == ["12"]


def test_course_werewolf_fallback_targets_confirmed_wolf_and_keeps_seat_7_legal():
    from agent.agent import TournamentAgent

    provider = FakeProvider(_answer(action_id="14"), _answer(action_id="3"))
    agent = TournamentAgent(provider)
    state = _course_werewolf(
        "day_vote", "Your role: SEER\nYour investigations: Player3 is villager, Player7 is wolf",
        actions=_ww_actions(("3", "Vote to eliminate Player3"), ("7", "Vote to eliminate Player7"), ("14", "Abstain")),
    )
    assert agent.choose_action(state, WEREWOLF).action.action_id == "7"
    assert provider.calls[0]["schema"]["properties"]["action_id"]["enum"] == ["7"]


def test_course_wolf_coordination_survives_the_transition_from_day_one_to_night_two():
    from agent.agent import TournamentAgent

    provider = FakeProvider({"decision": "end", "message": "", "recipient": None})
    agent = TournamentAgent(provider)
    role = "Your role: WOLF\nYour fellow wolves: Player0, Player5"
    discussion = _course_werewolf(
        "day_vote", role, discussion=True,
        messages=[
            (1, 0, "Night target after Day 1: Player10.", [2]),
            (2, 9, "Night target after Day 1: Player11.", [2]),
            (3, 0, "Night target after Day 1: Player1.", []),
        ],
    )
    assert agent.choose_message(discussion, WEREWOLF) is TERMINATE_MESSAGING
    night = _course_werewolf(
        "night_wolf", role, day=2,
        actions=_ww_actions(("1", "Kill Player1"), ("10", "Kill Player10"), ("11", "Kill Player11")),
    )
    assert agent.choose_action(night, WEREWOLF).action.action_id == "10"
    assert len(provider.calls) == 1


def test_course_wolf_coordinator_contacts_each_living_ally_individually():
    from agent.agent import TournamentAgent

    provider = FakeProvider({"decision": "end", "message": "", "recipient": None})
    agent = TournamentAgent(provider)
    discussion = _course_werewolf(
        "day_vote", "Your role: WOLF\nYour fellow wolves: Player4, Player9", discussion=True,
        messages=[(1, 11, "I am the seer. I checked Player4 and got wolf.")],
    )
    first = agent.choose_message(discussion, WEREWOLF)
    second = agent.choose_message(discussion, WEREWOLF)
    assert (first.recipients, second.recipients) == ([4], [9])
    assert first.content == second.content
    assert first.content.startswith("Night target after Day 1: Player11. Backup: Player")
    assert agent.choose_message(discussion, WEREWOLF) is TERMINATE_MESSAGING


def test_course_villager_counts_each_players_chat_vote_at_most_once():
    from agent.agent import TournamentAgent

    provider = FakeProvider({"decision": "end", "message": "", "recipient": None}, _answer(action_id="7"))
    agent = TournamentAgent(provider)
    discussion = _course_werewolf(
        "day_vote", "Your role: VILLAGER", discussion=True,
        messages=[(1, 8, "I vote Player3."), (2, 8, "I vote Player7."), (3, 8, "Vote Player7.")],
    )
    agent.choose_message(discussion, WEREWOLF)
    vote = _course_werewolf(
        "day_vote", "Your role: VILLAGER",
        actions=_ww_actions(("3", "Vote to eliminate Player3"), ("7", "Vote to eliminate Player7"), ("14", "Abstain")),
        dead=[{"day": 1, "player": "Contestant 9 (Pilot)", "role": "wolf", "cause": "vote"}],
        vote_history=[{"day": 1, "eliminated": "Contestant 9 (Pilot)", "votes": {"Contestant 3 (Pilot)": "Contestant 9 (Pilot)"}}],
    )
    assert agent.choose_action(vote, WEREWOLF).action.action_id == "7"
    evidence = provider.prompt(1)["table_evidence"]
    assert evidence["current_public_vote_hints"] == {"8": 7}
    assert evidence["vote_based_suspicion"]["3"] < evidence["vote_based_suspicion"]["7"]


def test_course_seer_can_reveal_a_confirmed_wolf_when_a_misvote_would_lose():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        {"decision": "end", "message": "", "recipient": None},
        {"decision": "end", "message": "", "recipient": None},
    )
    agent = TournamentAgent(provider)
    state = _course_werewolf(
        "day_vote", "Your role: SEER\nYour investigations: Player7 is wolf, Player8 is villager",
        day=3, discussion=True, alive=[f"Contestant {i} (Pilot)" for i in (0, 2, 3, 4, 5, 6, 7, 8)],
    )
    message = agent.choose_message(state, WEREWOLF)
    assert message.content == "I am the seer. I checked Player7 and got wolf. Vote Player7."
    assert message.recipients == []
    assert agent.choose_message(state, WEREWOLF) is TERMINATE_MESSAGING


def test_course_battle_filters_friendly_taunt_and_constrains_forced_slot():
    from agent.agent import TournamentAgent

    slot0 = {"option": 0, "target": None}
    provider = FakeProvider(
        _answer(slot_0=slot0, slot_1={"option": 0, "target": -1}),
        _answer(slot_0=slot0, slot_1={"option": 0, "target": 2}, reasoning_summary="I taunted an ally."),
    )
    logs = []
    player = TournamentAgent(provider, log=logs.append)
    taunt = {**_named_move("taunt", [
        {"target": -1, "side": "ally", "species": "Iron Hands"},
        {"target": 1, "side": "opponent", "species": "Tornadus"},
        {"target": 2, "side": "opponent", "species": "Great Tusk"},
    ]), "base_power": 0, "category": "status"}
    state = _state(_doubles([PASS], [taunt]), observation={"turn": 5})
    decision = player.choose_action(state, POKEMON)
    assert decision.action["slot_0"] == {"type": "pass"}
    assert decision.action["slot_1"] == {"type": "move", "move_id": "taunt", "target": 2}
    schema = provider.calls[0]["schema"]["properties"]["slot_0"]["properties"]["option"]
    assert schema["enum"] == [0]
    options = provider.prompt()["slots"][1]["options"]
    assert [entry["target"] for entry in options[0]["targets"]] == [1, 2]
    assert decision.reasoning_summary is None
    assert any('turn=5' in line and '"target": 2' in line for line in logs)
    assert all("I taunted an ally" not in line for line in logs)


def test_course_battle_preserves_helpful_ally_target_and_skips_model_for_only_play():
    from agent.agent import TournamentAgent

    provider = FakeProvider()
    player = TournamentAgent(provider)
    helping_hand = {**_move("helpinghand", [-2]), "base_power": 0, "category": "status"}
    fake_out = {**_move("fakeout", [1, 2]), "base_power": 40}
    state = _state(
        _doubles([helping_hand], [fake_out]),
        observation={
            "turn": 1,
            "opponent_active_pokemon": [{"types": ["ghost", "dark"]}, {"types": ["grass"]}],
        },
    )
    decision = player.choose_action(state, POKEMON)
    assert decision.action["slot_0"]["target"] == -2
    assert decision.action["slot_1"]["target"] == 2
    assert provider.calls == []


def test_course_doubles_skips_active_reflect_but_allows_reversing_trick_room():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        _answer(slot_0={"option": 0, "target": 0}, slot_1={"option": 0, "target": 0}),
        _answer(slot_0={"option": 1, "target": 0}, slot_1={"option": 0, "target": 0}),
    )
    player = TournamentAgent(provider)
    state = _state(
        _doubles(
            [_move("reflect", [0]), _move("lightscreen", [0]), _move("dazzlinggleam", [0])],
            [_move("trickroom", [0])],
        ),
        observation={"turn": 4, "side_conditions": {"REFLECT": 3}, "fields": [{"name": "Trick Room"}]},
    )
    decision = player.choose_action(state, POKEMON)
    assert decision.action["slot_0"]["move_id"] == "lightscreen"
    assert decision.action["slot_1"]["move_id"] == "trickroom"
    assert provider.prompt()["current_side_conditions"] == ["reflect"]
    assert provider.prompt()["trick_room_active"] is True
    schema = provider.calls[0]["schema"]["properties"]["slot_0"]["properties"]["option"]
    assert schema["enum"] == [1, 2]


def test_course_lineup_prefers_two_attackers_when_many_sets_are_support():
    from agent.agent import TournamentAgent

    agent = TournamentAgent(FakeProvider())
    supports = [
        {"species": name, "moves": ["Reflect", "Light Screen", "Taunt", "Protect"]}
        for name in ROSTER[:4]
    ]
    attackers = [
        {"species": ROSTER[4], "moves": ["Extreme Speed", "Dragon Claw"]},
        {"species": ROSTER[5], "moves": ["Headlong Rush", "Heavy Slam"]},
    ]
    state = _state(
        _lineup(), phase="team_preview",
        observation={"clock": {"decision_seconds_left": 4}, "your_roster": supports + attackers},
    )
    lineup = agent.choose_action(state, POKEMON).action
    assert set(ROSTER[4:]) <= set(lineup["bring"])
    assert set(ROSTER[4:]) & set(lineup["leads"])


def test_course_preview_falls_back_on_nested_species_and_nonobject_model_answers():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        _answer(bring=[{}, *ROSTER[1:4]], leads=ROSTER[1:3]),
        ["not an object"],
    )
    player = TournamentAgent(provider)
    result = player.choose_action(_state(_lineup(), phase="team_preview"), POKEMON)
    assert result.action == {"type": "select_lineup", "bring": ROSTER[:4], "leads": ROSTER[:2]}
    assert len(provider.calls) == 2


def test_course_doubles_avoids_already_fainted_targets_and_rejects_float_positions():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        _answer(slot_0={"option": 0, "target": 2.0}, slot_1={"option": 0, "target": None}),
        _answer(slot_0={"option": 0, "target": 2}, slot_1={"option": 0, "target": None}),
    )
    player = TournamentAgent(provider)
    state = _state(
        _doubles([_move("moonblast", [1, 2]), _move("shadowball", [1, 2])], [PASS]),
        observation={"opponent_active_pokemon": [{"fainted": True}, {"fainted": False}]},
    )
    result = player.choose_action(state, POKEMON)
    assert result.action["slot_0"]["target"] == 2
    assert len(provider.calls) == 2
    assert provider.prompt()["slots"][0]["options"][0]["targets"] == [2]


def test_course_village_chat_retries_private_and_keeps_chat_through_terminate_events():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        {"decision": "send", "message": "Please explain.", "recipient": 7},
        {"decision": "send", "message": "Please explain.", "recipient": None},
        _answer(action_id=["7"]),
        _answer(action_id="7"),
    )
    player = TournamentAgent(provider)
    discussion = _course_werewolf(
        "day_vote", "Your role: VILLAGER", discussion=True, messages=[(1, 7, "I vote Player3.")],
    )
    for seq in range(2, 42):
        discussion.new_messages.append(type(discussion.new_messages[0]).from_dict(
            {"seq": seq, "sender": seq % 14, "type": "terminate"}
        ))
    assert player.choose_message(discussion, WEREWOLF).recipients == []
    recipient = provider.calls[0]["schema"]["properties"]["recipient"]
    assert recipient["enum"] == [None]
    vote = _course_werewolf(
        "day_vote", "Your role: VILLAGER",
        actions=_ww_actions(("7", "Vote to eliminate Player7"), ("14", "Abstain")),
    )
    assert player.choose_action(vote, WEREWOLF).action.action_id == "7"
    assert provider.prompt(2)["recent_messages"] == [
        {"from": "Player7", "to": "everyone", "text": "I vote Player3."},
    ]


def test_course_werewolf_first_discussion_retries_invented_voting_record():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        {"decision": "send", "message": "I suspect Player4 based on past votes.", "recipient": None},
        {"decision": "send", "message": "Player4, what would change your mind about Player3?", "recipient": None},
        _answer(action_id="4"),
    )
    logs = []
    player = TournamentAgent(provider, log=logs.append)
    discussion = _course_werewolf("day_vote", "Your role: VILLAGER", discussion=True)
    assert player.choose_message(discussion, WEREWOLF).content.startswith("Player4,")
    vote = _course_werewolf("day_vote", "Your role: VILLAGER",
                            actions=_ww_actions(("4", "Vote to eliminate Player4")))
    assert player.choose_action(vote, WEREWOLF).action.action_id == "4"
    assert provider.prompt()["table_evidence"]["resolved_vote_rounds"] == 0
    assert any("[werewolf seat=" in line and "discussion match=s] to everyone" in line for line in logs)
    assert any("phase=day_vote match=s] selected 4" in line for line in logs)


def test_course_werewolf_discussion_rejects_vote_for_eliminated_player():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        {"decision": "send", "message": "Should we focus our vote on Player0?", "recipient": None},
        {"decision": "send", "message": "Player0 was eliminated yesterday. I plan to vote Player7.", "recipient": None},
    )
    player = TournamentAgent(provider)
    state = _course_werewolf(
        "day_vote", "Your role: VILLAGER", day=2, discussion=True,
        alive=[f"Contestant {i} (Pilot)" for i in range(1, 14)],
        vote_history=[{"day": 1, "eliminated": "Contestant 0 (Pilot)", "votes": {}}],
    )
    assert player.choose_message(state, WEREWOLF).content.endswith("vote Player7.")
    assert len(provider.calls) == 2


def test_course_seer_keeps_an_unneeded_clean_day_one_check_private():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        {"decision": "send", "message": "I've checked Player3 and they are a villager.", "recipient": None},
        {"decision": "send", "message": "Player4, what has changed your mind so far?", "recipient": None},
    )
    player = TournamentAgent(provider)
    state = _course_werewolf(
        "day_vote", "Your role: SEER\nYour investigations: Player3 is villager",
        discussion=True, messages=[(1, 5, "I plan to vote Player0.")],
    )
    assert player.choose_message(state, WEREWOLF).content.startswith("Player4,")
    assert len(provider.calls) == 2


def test_course_public_vote_targets_are_validated_and_rendered_by_agent():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        {"decision": "send", "message": "Their claim is inconsistent.", "vote_target": 0, "recipient": None},
        {"decision": "send", "message": "Their account changed after the tally.", "vote_target": 7, "recipient": None},
    )
    player = TournamentAgent(provider)
    state = _course_werewolf(
        "day_vote", "Your role: SEER\nYour investigations: Player8 is villager",
        day=2, discussion=True, alive=[f"Contestant {i} (Pilot)" for i in range(1, 14)],
    )
    message = player.choose_message(state, WEREWOLF)
    assert message.content == "I plan to vote Player7. Their account changed after the tally."
    options = provider.calls[0]["schema"]["properties"]["vote_target"]["enum"]
    assert None in options and 7 in options
    assert not {0, 2, 8}.intersection(options)


def test_course_wolves_agree_on_backup_after_daytime_elimination():
    from agent.agent import TournamentAgent

    provider = FakeProvider({"decision": "end", "message": "", "recipient": None})
    player = TournamentAgent(provider)
    role = "Your role: WOLF\nYour fellow wolves: Player0, Player5"
    discussion = _course_werewolf("day_vote", role, discussion=True, messages=[
        (1, 0, "Night target after Day 1: Player10. Backup: Player11.", [2]),
        (2, 0, "Night target after Day 1: Player12. Backup: Player13.", []),
    ])
    assert player.choose_message(discussion, WEREWOLF) is TERMINATE_MESSAGING
    night = _course_werewolf(
        "night_wolf", role, day=2, alive=[f"Contestant {i} (Pilot)" for i in range(14) if i != 10],
        actions=_ww_actions(("1", "Kill Player1"), ("11", "Kill Player11"), ("13", "Kill Player13")),
    )
    assert player.choose_action(night, WEREWOLF).action.action_id == "11"
    assert len(provider.calls) == 1


def test_course_werewolf_keeps_valid_vote_when_chat_draft_mentions_a_conflicting_vote():
    from agent.agent import TournamentAgent

    provider = FakeProvider({
        "decision": "send", "vote_target": 7, "recipient": None,
        "message": "I plan to vote Player8. Player7 changed their account after the tally.",
    })
    player = TournamentAgent(provider)
    state = _course_werewolf(
        "day_vote", "Your role: VILLAGER", day=2, discussion=True,
        messages=[(1, 1, "I checked Player7 and confirmed they are a wolf.")],
    )
    assert player.choose_message(state, WEREWOLF).content == (
        "I plan to vote Player7. Player7 changed their account after the tally."
    )
    assert provider.prompt()["table_evidence"]["unverified_public_check_reports"] == {"1": {"7": "wolf"}}
    assert len(provider.calls) == 1


def test_course_endgame_remembers_revealed_seer_report_and_prioritizes_its_living_target():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        {"decision": "end", "message": "", "recipient": None},
        _answer(action_id="14"),
        _answer(action_id="14"),
    )
    player = TournamentAgent(provider)
    discussion = _course_werewolf(
        "day_vote", "Your role: VILLAGER", day=2, discussion=True,
        messages=[(1, 3, "I checked Player5: villager."), (2, 6, "I checked Player5: wolf.")],
    )
    player.choose_message(discussion, WEREWOLF)
    vote = _course_werewolf(
        "day_vote", "Your role: VILLAGER", day=3,
        alive=[f"Contestant {i} (Pilot)" for i in (2, 5, 6)], wolf_count=2,
        dead=[
            {"day": 2, "player": "Contestant 1 (Pilot)", "role": "wolf", "cause": "vote"},
            {"day": 3, "player": "Contestant 3 (Pilot)", "role": "seer", "cause": "night_kill"},
        ],
        vote_history=[{"day": 2, "eliminated": "Contestant 1 (Pilot)", "votes": {
            "Contestant 5 (Pilot)": "Contestant 1 (Pilot)",
            "Contestant 6 (Pilot)": "Contestant 3 (Pilot)",
        }}],
        actions=_ww_actions(("5", "Vote to eliminate Player5"), ("6", "Vote to eliminate Player6"), ("14", "Abstain")),
    )
    assert player.choose_action(vote, WEREWOLF).action.action_id == "6"
    evidence = provider.prompt(1)["table_evidence"]
    assert evidence["earlier_reports_from_revealed_seers"] == {"3": {"5": "villager"}}
    assert evidence["suggested_action_ids"][0] == "6"


def test_course_endgame_announces_and_votes_against_player_who_backed_revealed_wolf():
    from agent.agent import TournamentAgent

    provider = FakeProvider({"decision": "end", "message": "", "recipient": None})
    player = TournamentAgent(provider)
    previous = _course_werewolf(
        "day_vote", "Your role: VILLAGER", day=2, discussion=True,
        messages=[(1, 3, "I checked Player1: wolf.")],
    )
    player.choose_message(previous, WEREWOLF)

    record = {
        "alive": [f"Contestant {i} (Pilot)" for i in (2, 5, 6)],
        "wolf_count": 2,
        "dead": [
            {"day": 2, "player": "Contestant 1 (Pilot)", "role": "wolf", "cause": "vote"},
            {"day": 3, "player": "Contestant 3 (Pilot)", "role": "seer", "cause": "night_kill"},
        ],
        "vote_history": [{
            "day": 2, "eliminated": "Contestant 1 (Pilot)", "votes": {
                f"Contestant {voter} (Pilot)": f"Contestant {target} (Pilot)"
                for voter, target in ((2, 1), (3, 1), (5, 1), (6, 3), (1, 3))
            },
        }],
    }
    day_three = _course_werewolf("day_vote", "Your role: VILLAGER", day=3, discussion=True, **record)
    day_three.state_version += 1
    assert player.choose_message(day_three, WEREWOLF).content.startswith("I plan to vote Player6.")
    vote = _course_werewolf(
        "day_vote", "Your role: VILLAGER", day=3,
        actions=_ww_actions(("5", "Vote to eliminate Player5"), ("6", "Vote to eliminate Player6")),
        **record,
    )
    assert player.choose_action(vote, WEREWOLF).action.action_id == "6"
    assert len(provider.calls) == 1


def test_course_endgame_does_not_use_report_made_after_the_wolf_was_voted_out():
    from agent.werewolf import contested_wolf_votes

    names = {"wolf": 1, "seer": 3, "town": 5, "other": 6}
    history = [{"day": 2, "eliminated": "wolf", "votes": {
        "seer": "wolf", "town": "wolf", "other": "seer",
    }}]
    assert contested_wolf_votes(history, names, {1: "wolf"}, {3: {1: "wolf"}}, {(3, 1, "wolf"): 3}) == []


def test_course_village_parity_fallback_prefers_specific_wolf_report_over_chat_pile_on():
    from agent.agent import TournamentAgent

    provider = FakeProvider(
        {"decision": "end", "message": "", "recipient": None},
        _answer(action_id="14"),
        _answer(action_id="14"),
    )
    player = TournamentAgent(provider)
    record = {"alive": [f"Contestant {i} (Pilot)" for i in (1, 2, 4, 5, 6)], "wolf_count": 2}
    discussion = _course_werewolf(
        "day_vote", "Your role: VILLAGER", day=2, discussion=True,
        messages=[
            (1, 5, "I checked Player1: wolf."),
            (2, 1, "I plan to vote Player5."),
            (3, 4, "I plan to vote Player5."),
        ], **record,
    )
    player.choose_message(discussion, WEREWOLF)
    state = _course_werewolf(
        "day_vote", "Your role: VILLAGER", day=2,
        actions=_ww_actions(("1", "Vote to eliminate Player1"), ("5", "Vote to eliminate Player5"), ("14", "Abstain")),
        **record,
    )
    assert player.choose_action(state, WEREWOLF).action.action_id == "1"
    evidence = provider.prompt(1)["table_evidence"]
    assert evidence["lone_wolf_report_at_parity_risk"] == {"speaker": 5, "target": 1}
