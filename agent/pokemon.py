"""Fast VGC estimates for model context and clock-safe fallback decisions."""

from dataclasses import dataclass, replace
from itertools import combinations, product
from math import prod

from examples.llm.base import InvalidChoice, object_schema


# Attacking type -> weaknesses, resistances, immunities on the defending side.
TYPE_CHART = {
    "normal": ("", "rock steel", "ghost"),
    "fire": ("grass ice bug steel", "fire water rock dragon", ""),
    "water": ("fire ground rock", "water grass dragon", ""),
    "electric": ("water flying", "electric grass dragon", "ground"),
    "grass": ("water ground rock", "fire grass poison flying bug dragon steel", ""),
    "ice": ("grass ground flying dragon", "fire water ice steel", ""),
    "fighting": ("normal ice rock dark steel", "poison flying psychic bug fairy", "ghost"),
    "poison": ("grass fairy", "poison ground rock ghost", "steel"),
    "ground": ("fire electric poison rock steel", "grass bug", "flying"),
    "flying": ("grass fighting bug", "electric rock steel", ""),
    "psychic": ("fighting poison", "psychic steel", "dark"),
    "bug": ("grass psychic dark", "fire fighting poison flying ghost steel fairy", ""),
    "rock": ("fire ice flying bug", "fighting ground steel", ""),
    "ghost": ("psychic ghost", "dark", "normal"),
    "dragon": ("dragon", "steel", "fairy"),
    "dark": ("psychic ghost", "fighting dark fairy", ""),
    "steel": ("ice rock fairy", "fire water electric steel", ""),
    "fairy": ("fighting dragon dark", "fire poison steel", ""),
}
ABSORB = {
    "ground": {"levitate", "eartheater"},
    "water": {"waterabsorb", "stormdrain", "dryskin"},
    "fire": {"flashfire", "wellbakedbody"},
    "electric": {"voltabsorb", "motordrive", "lightningrod"},
    "grass": {"sapsipper"},
}
SUPPORT = {
    "fakeout": 2.0, "tailwind": 2.1, "trickroom": 1.7, "icywind": 1.1,
    "electroweb": 1.1, "ragepowder": 1.6, "followme": 1.6, "spore": 1.7,
    "wideguard": 1.3, "taunt": 0.9, "uturn": 0.7, "partingshot": 1.1,
    "voltswitch": 0.7, "snarl": 0.8, "willowisp": 1.0, "protect": 0.4,
}
# Common attack and ability signals for drafts whose cards omit base stats.
PHYSICAL_ATTACKS = set("""surgingstrikes wickedblow closecombat flareblitz sacredfire
    highhorsepower earthquake grassyglide woodhammer collisioncourse glaciallance
    playrough ironhead behemothblade wildcharge wavecrash uturn crunch dragonclaw
    rockslide kowtowcleave bravebird stompingtantrum lastrespects icepunch populationbomb
    drainpunch suckerpunch icespinner sacredsword iciclecrash extremespeed
    supercellslam knockoff lowkick highjumpkick heavyslam stoneedge bodypress lashout headlongrush""".split())
SPECIAL_ATTACKS = set("""astralbarrage electrodrift expandingforce psyshock psychic
    moonblast dazzlinggleam shadowball dracometeor heatwave eruption waterspout
    originpulse earthpower makeitrain thunderbolt hurricane hydrosteam blizzard
    icebeam flamethrower torchsong armorcannon energyball grassknot darkpulse
    bloodmoon hypervoice bleakwindstorm sludgebomb flashcannon triattack discharge""".split())
POWERFUL_ABILITIES = {"asone", "asoneglastrier", "asonespectrier", "hadronengine", "orichalcumpulse",
                     "intrepidsword", "dauntlessshield", "primordialsea", "desolateland"}
SPEED_CONTROL = {"tailwind", "trickroom", "icywind", "electroweb", "thunderwave"}
WEATHER_PARTNERS = {
    "drizzle": {"swiftswim", "raindish"},
    "drought": {"chlorophyll", "solarpower", "protosynthesis"},
    "orichalcumpulse": {"chlorophyll", "solarpower", "protosynthesis"},
    "snowwarning": {"slushrush"},
    "sandstream": {"sandrush", "sandforce"},
}
# Used only when a move option omits its target category.
SPREAD_FOES = {"rockslide", "heatwave", "dazzlinggleam", "makeitrain", "waterspout",
               "eruption", "icywind", "electroweb", "snarl", "hypervoice", "astralbarrage",
               "glaciallance", "originpulse", "precipiceblades"}
SPREAD_ALL = {"earthquake", "surf", "discharge", "bulldoze", "sludgewave", "boomburst"}


def pokemon_id(value):
    return "".join(char for char in str(value or "").lower() if char.isalnum())


def _types(mon):
    return [pokemon_id(kind) for kind in mon.get("types") or [] if isinstance(kind, str)]


def _moves(mon):
    names = mon.get("moves") or []
    return {pokemon_id(move.get("id") or move.get("name") if isinstance(move, dict) else move)
            for move in names}


def _number(value, default):
    return value if type(value) in (int, float) else default


def _stat(mon, name, default=90):
    return _number((mon.get("base_stats") or {}).get(name), default)


def _matchup(attack_type, target):
    weak, resist, immune = TYPE_CHART.get(attack_type, ("", "", ""))
    types = _types(target)
    if any(kind in immune.split() for kind in types) or pokemon_id(target.get("ability")) in ABSORB.get(attack_type, ()):
        return 0.0
    return prod(2 if kind in weak.split() else 0.5 if kind in resist.split() else 1 for kind in types)


def _utility(mon):
    ability = pokemon_id(mon.get("ability"))
    return sum(SUPPORT.get(move, 0) for move in _moves(mon)) + {
        "intimidate": 1.8, "unseenfist": 1.4, "prankster": 1.0, "regenerator": 0.9,
        "friendguard": 1.4, "goodasgold": 1.2, "drought": 0.8, "drizzle": 0.8,
    }.get(ability, 0)


def _pair_synergy(first, second):
    synergy = sum(
        pokemon_id(ally.get("ability")) in WEATHER_PARTNERS.get(pokemon_id(setter.get("ability")), ())
        for setter, ally in ((first, second), (second, first))
    ) * 2
    for setter, ally in ((first, second), (second, first)):
        moves = _moves(setter)
        if "trickroom" in moves and "base_stats" in ally:
            synergy += (75 - _stat(ally, "spe")) / 35
        if moves & {"fakeout", "followme", "ragepowder"} and _moves(ally) & SPEED_CONTROL:
            synergy += 0.6
    return synergy


def draft_choices(observation, actions):
    """Rank only legal cards against the rosters currently visible."""
    rosters = observation.get("rosters") or {}
    seat = observation.get("current_seat")
    own = rosters.get(seat) or []
    opponents = [card for key, roster in rosters.items() if key != seat for card in roster]
    own_moves = set().union(*map(_moves, own))
    cards = {card.get("card_id"): card for card in observation.get("available_cards") or []}
    ranked = []
    for action in actions:
        card = cards.get(action.action_id.removeprefix("draft_pick:"))
        if card is None:
            continue
        moves = _moves(card)
        score = 0.8 * _utility(card)
        score += 1.8 * bool(moves & SPEED_CONTROL and not own_moves & SPEED_CONTROL)
        offense = moves & (PHYSICAL_ATTACKS | SPECIAL_ATTACKS)
        score += 0.6 * min(2, len(offense))
        score += 0.75 * bool(moves & SPECIAL_ATTACKS and not own_moves & SPECIAL_ATTACKS and own)
        score += 0.75 * bool(moves & PHYSICAL_ATTACKS and not own_moves & PHYSICAL_ATTACKS and own)
        score += 1.45 * (pokemon_id(card.get("ability")) in POWERFUL_ABILITIES)
        score += max((_pair_synergy(card, ally) for ally in own), default=0)
        score += max(0, max(_stat(card, "atk"), _stat(card, "spa")) - 90) / 25
        score -= sum(0.35 * len((moves & _moves(ally)) - {"protect"}) for ally in own)
        if _types(card):
            score += sum(_duel(card, foe) for foe in opponents if _types(foe)) / max(1, len(opponents))
        ranked.append((score, action, card))
    return sorted(ranked, key=lambda row: -row[0])


def _duel(mon, foe):
    attack = max((_matchup(kind, foe) for kind in _types(mon)), default=1)
    exposure = max((_matchup(kind, mon) for kind in _types(foe)), default=1)
    return attack - 0.75 * exposure


def offensive_role(mon):
    """Estimate sustained pressure from the observed set, with unknown data left neutral."""
    moves = _moves(mon)
    if not moves:
        return None
    damaging = moves & (PHYSICAL_ATTACKS | SPECIAL_ATTACKS)
    for move in mon.get("moves") or []:
        if isinstance(move, dict) and _number(move.get("base_power"), 0) >= 55:
            damaging.add(pokemon_id(move.get("id") or move.get("name")))
    return len(damaging) >= 2 or (
        bool(damaging) and max(_stat(mon, "atk"), _stat(mon, "spa")) >= 110
    )


def lineup_choices(observation, roster):
    """Rank four-mon lineups and their leads against the opposing preview."""
    mons = {pokemon_id(mon.get("species")): mon for mon in observation.get("your_roster") or []}
    foes = observation.get("opponent_roster") or []
    if not mons:
        return []
    matchups = {species: [_duel(mons.get(pokemon_id(species), {}), foe) for foe in foes] for species in roster}
    pressure = {species: offensive_role(mons.get(pokemon_id(species), {})) for species in roster}
    feasible_pressure = min(2, sum(role is True for role in pressure.values()))
    plans = []
    for bring in combinations(roster, 4):
        coverage = sum(max(values) for values in zip(*(matchups[species] for species in bring)))
        for leads in combinations(bring, 2):
            first, second = (mons.get(pokemon_id(species), {}) for species in leads)
            pairs = list(zip(*(matchups[species] for species in leads)))
            lead_pressure = sum(max(values) + 0.30 * min(values) for values in pairs)
            overlap = sum(max(0, -max(values)) for values in pairs)
            score = (coverage + lead_pressure - overlap) / max(1, len(foes))
            score += 0.35 * (_utility(first) + _utility(second)) + _pair_synergy(first, second)
            score += 0.13 * sum(_utility(mons.get(pokemon_id(species), {})) for species in bring)
            reliable = sum(pressure[species] is True for species in bring)
            missing = sum(pressure[species] is None for species in bring)
            score -= 1.35 * max(0, feasible_pressure - reliable - 0.5 * missing)
            score += 0.75 * any(pressure[species] is True for species in leads)
            plans.append((score, {"bring": list(bring), "leads": list(leads)}))
    return [plan for _, plan in sorted(plans, key=lambda row: -row[0])]


def _hp(mon):
    fraction = mon.get("current_hp_fraction")
    if type(fraction) in (float, int):
        return max(0, min(1, fraction))
    return min(1, max(0, _number(mon.get("current_hp"), 100) / max(1, _number(mon.get("max_hp"), 100))))


def _estimated_stat(mon, name, investment):
    base = _stat(mon, name)
    boost = _number((mon.get("boosts") or {}).get(name), 0)
    return (base + 20 + investment) * (2 + max(0, boost)) / (2 - min(0, boost))


def _damage(move, source, target, observation, spread):
    if not target or target.get("fainted"):
        return 0.0
    kind = pokemon_id(move.get("move_type"))
    effectiveness = _matchup(kind, target)
    if move["move_id"] == "freezedry" and "water" in _types(target):
        effectiveness *= 4
    ability = pokemon_id(target.get("ability"))
    if ability == "wonderguard" and effectiveness <= 1:
        return 0.0
    physical = pokemon_id(move.get("category")) == "physical"
    attack, defense = ("atk", "def") if physical else ("spa", "spd")
    level = _number(source.get("level"), 50)
    ratio = _estimated_stat(source, attack, 20) / max(1, _estimated_stat(target, defense, 11))
    power = _number(move.get("base_power"), 0)
    damage = ((2 * level / 5 + 2) * power * ratio / 50 + 2) * 0.90
    damage *= effectiveness * (1.5 if kind in _types(source) else 1)
    weather = pokemon_id(observation.get("weather"))
    if kind in {"water", "fire"} and weather in {"rain", "raindance", "sun", "sunnyday"}:
        damage *= 1.5 if (kind == "water") == (weather in {"rain", "raindance"}) else 0.5
    if physical and pokemon_id(source.get("status")) in {"brn", "burn"} and pokemon_id(source.get("ability")) != "guts":
        damage *= 0.5
    if spread:
        damage *= 0.75
    estimated_hp = _stat(target, "hp") + 90
    # Opponent HP can be displayed on a 100-point scale. Use base HP for estimates.
    return damage / max(1, estimated_hp)


@dataclass
class SlotPlay:
    answer: dict
    damage: tuple[float, float] = (0.0, 0.0)
    accuracy: float = 1.0
    utility: float = 0.0
    acts_first: tuple[bool, bool] = (False, False)
    partner_damage: float = 0.0
    protects: bool = False


SIDE_SETUP = {"reflect", "lightscreen", "auroraveil", "tailwind", "safeguard", "mist"}


def conditions_present(raw):
    """Read named conditions from the server's object or list representation."""
    if isinstance(raw, dict):
        return {pokemon_id(name) for name, value in raw.items() if value is not False and value is not None}
    if isinstance(raw, list):
        return {pokemon_id(entry.get("id") or entry.get("name") or entry.get("condition")
                           if isinstance(entry, dict) else entry) for entry in raw}
    return {pokemon_id(raw)} if isinstance(raw, str) else set()


def _speed(mon, conditions):
    speed = _estimated_stat(mon, "spe", 11)
    if "tailwind" in conditions_present(conditions):
        speed *= 2
    if pokemon_id(mon.get("status")) in {"par", "paralysis"}:
        speed *= 0.5
    return speed


def _board_slots(observation, key):
    slots = observation.get(key) or []
    if not isinstance(slots, list):
        return [{}, {}]
    return [(slots[i] or {}) if i < len(slots) else {} for i in range(2)]


def _slot_plays(slots, own, foes, observation, stayed):
    team = observation.get("team") or {}
    bench = {pokemon_id(mon.get("species")): mon for mon in team.values()} if isinstance(team, dict) else {}
    available = _board_slots(observation, "available_moves")
    for slot, entry in enumerate(slots):
        source = own[slot] or entry.get("active") or {}
        own_speed = _speed(source, observation.get("side_conditions"))
        opposing_speeds = [_speed(foe, observation.get("opponent_side_conditions")) for foe in foes]
        reverse_speed = "trickroom" in conditions_present(observation.get("fields"))
        move_data = {pokemon_id(move.get("id") or move.get("move_id")): move for move in available[slot]}
        plays = []
        for index, option in enumerate(entry["options"]):
            kind = option["type"]
            if kind != "move":
                score = -0.2
                if kind == "switch":
                    incoming = bench.get(pokemon_id(option["species"]), {})
                    matchup = sum(_duel(incoming, foe) - _duel(source, foe) for foe in foes if foe and not foe.get("fainted"))
                    score = (-0.24 if not entry.get("force_switch") else 0.35) + 0.09 * matchup
                    score += 0.10 * _hp(incoming) + 0.10 * (pokemon_id(incoming.get("ability")) == "intimidate")
                plays.append(SlotPlay({"option": index, "target": None}, utility=score))
                continue
            move_id = pokemon_id(option["move_id"])
            move = {**move_data.get(move_id, {}), **option, "move_id": move_id}
            move["move_type"] = move.get("move_type") or move_data.get(move_id, {}).get("type")
            target_kind = pokemon_id(move.get("target"))
            for target in option.get("targets") or [None]:
                hits = [target - 1] if target in (1, 2) else []
                hits_ally = target in (-1, -2)
                if target in (None, 0) and (
                    target_kind in {"alladjacent", "alladjacentfoes"}
                    or move_id in SPREAD_ALL | SPREAD_FOES
                ):
                    hits = [i for i, foe in enumerate(foes) if foe and not foe.get("fainted")]
                    hits_ally = target_kind == "alladjacent" or move_id in SPREAD_ALL
                accuracy = _number(move.get("accuracy"), 1)
                accuracy = max(0, min(1, accuracy / 100 if accuracy > 1 else accuracy))
                utility = 0.0
                partner_damage = 0.0
                damage = [0.0, 0.0]
                if _number(move.get("base_power"), 0) > 0:
                    spread = len(hits) + hits_ally > 1
                    for foe in hits:
                        damage[foe] = _damage(move, source, foes[foe], observation, spread)
                    if hits_ally:
                        friend = own[-target - 1] if target in (-1, -2) else own[1 - slot]
                        harm = 1.8 * _damage(move, source, friend, observation, spread) + (0.25 if target else 0)
                        if target == -(slot + 1):
                            utility -= harm
                        else:
                            partner_damage = harm
                    if move_id == "fakeout":
                        if stayed[slot]:
                            damage = [0.0, 0.0]
                            utility -= 0.4
                        elif any(damage):
                            utility += 0.14
                    if move_id in {"icywind", "electroweb", "snarl"} and any(damage):
                        utility += 0.09
                else:
                    utility = min(0.18, SUPPORT.get(move_id, 0.3) / 12)
                    if move_id in SIDE_SETUP & conditions_present(observation.get("side_conditions")):
                        utility = -0.3
                    if move_id == "trickroom" and "trickroom" in conditions_present(observation.get("fields")):
                        utility = -0.25
                priority = _number(move.get("priority"), 0)
                first = tuple(
                    priority > 0 or (priority == 0 and (own_speed < speed if reverse_speed else own_speed > speed))
                    for speed in opposing_speeds
                )
                plays.append(SlotPlay(
                    {"option": index, "target": target}, tuple(damage), accuracy, utility, first,
                    partner_damage, move_id in {"protect", "detect", "spikyshield", "kingsshield", "obstruct"},
                ))
        yield plays


def battle_choices(choice, template, observation, stayed=(False, False)):
    """Enumerate joint legal actions and estimate HP gain and knockout payoff."""
    own = _board_slots(observation, "active_pokemon")
    foes = _board_slots(observation, "opponent_active_pokemon")
    slots = sorted(template["slots"], key=lambda slot: slot.get("slot", 0))
    hp = [_hp(foe) if foe and not foe.get("fainted") else 0 for foe in foes]
    candidates = []
    for first, second in product(*_slot_plays(slots, own, foes, observation, stayed)):
        answer = {"slot_0": first.answer, "slot_1": second.answer}
        try:
            value = choice.build(answer)
        except InvalidChoice:
            continue
        score = first.utility + second.utility
        if not second.protects:
            score -= first.partner_damage
        if not first.protects:
            score -= second.partner_damage
        for hit_first, hit_second in product((False, True), repeat=2):
            probability = (first.accuracy if hit_first else 1 - first.accuracy)
            probability *= second.accuracy if hit_second else 1 - second.accuracy
            for index, remaining in enumerate(hp):
                if remaining:
                    damage = first.damage[index] * hit_first + second.damage[index] * hit_second
                    early = (first.damage[index] * hit_first * first.acts_first[index]
                             + second.damage[index] * hit_second * second.acts_first[index])
                    score += probability * (min(damage, remaining) + 0.65 * (damage >= remaining)
                                            + 0.24 * (early >= remaining))
        candidates.append((score, answer, value))
    return sorted(candidates, key=lambda candidate: -candidate[0])


# These effects actively disrupt the user's own side. Beneficial ally targeting,
# such as Pollen Puff healing or Helping Hand, is still available.
ALLY_DISRUPTION = {
    "taunt", "torment", "encore", "disable", "spore", "sleeppowder", "hypnosis",
    "thunderwave", "confuseray",
}


def _avoidable_misplay(action, observation):
    own = _board_slots(observation, "active_pokemon")
    foes = _board_slots(observation, "opponent_active_pokemon")
    active_setup = SIDE_SETUP & conditions_present(observation.get("side_conditions"))
    for slot in range(2):
        play = action[f"slot_{slot}"]
        target = play.get("target")
        move = pokemon_id(play.get("move_id"))
        if move in active_setup or (target in (-1, -2) and move in ALLY_DISRUPTION):
            return True
        if target in (1, 2) and foes[target - 1].get("fainted") is True:
            return True
        if move == "fakeout" and target in (1, 2):
            foe = foes[target - 1]
            ability = pokemon_id(own[slot].get("ability"))
            if "ghost" in _types(foe) and ability not in {"scrappy", "mindseye"}:
                return True
    return False


def guarded_battle_choice(choice, template, observation, stayed):
    ranked = battle_choices(choice, template, observation, stayed)
    if not ranked:
        return choice

    safe = [row for row in ranked if not _avoidable_misplay(row[2], observation)] or ranked
    allowed = {
        tuple((answer[key]["option"], answer[key]["target"]) for key in ("slot_0", "slot_1"))
        for _, answer, _ in safe
    }
    slots, schemas = [], {}
    for index, slot in enumerate(choice.prompt["slots"]):
        menu = {}
        for pair in allowed:
            option, target = pair[index]
            menu.setdefault(option, set()).add(target)
        options = []
        for option in slot["options"]:
            if option["option"] in menu:
                targets = menu[option["option"]]
                filtered = [target for target in option.get("targets") or []
                            if (target["target"] if isinstance(target, dict) else target) in targets]
                options.append({**option, "targets": filtered} if "targets" in option else option)
        slots.append({**slot, "options": options})
        schemas[f"slot_{index}"] = object_schema({
            "option": {"type": "integer", "enum": sorted(menu)},
            "target": {"type": ["integer", "null"]},
        }, reasoning=False)

    def build(answer):
        action = choice.build(answer)
        if _avoidable_misplay(action, observation) and len(safe) != len(ranked):
            raise InvalidChoice("Choose a useful target from the filtered slot menu.")
        return action

    return replace(
        choice,
        prompt={**choice.prompt, "slots": slots, "suggested_joint_actions": [answer for _, answer, _ in safe[:5]]},
        schema=object_schema(schemas, reasoning=False),
        build=build,
        fallback=lambda: safe[0][2],
    )
