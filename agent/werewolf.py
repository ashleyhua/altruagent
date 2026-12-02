"""Match-local Werewolf evidence from the public record and authorized observations."""

from collections import Counter
from dataclasses import dataclass
from hashlib import blake2s
import re

from altruagent import SendMessage


ROLE = re.compile(r"\byour role:\s*(wolf|seer|villager)\b", re.I)
SEAT = re.compile(r"\bPlayer(\d+)\b", re.I)
CHECK = re.compile(r"\bPlayer(\d+) is (wolf|villager)\b", re.I)
PLAN = re.compile(r"Night target after Day (\d+): Player(\d+)\.(?: Backup: Player(\d+)\.)?")
VOTE_CLAIM = re.compile(
    r"(?:^|[.!?]\s+)(?:I (?:will |would |plan to )?|I(?:'m| am) )?"
    r"(?:(?:support |suggest |favor )?(?:vot(?:e|ing)(?: for)?|eliminate|suspect)"
    r"|(?:think we should |suggest we |want to )?focus on)\s+Player(\d+)\b", re.I,
)
PROPOSED_TARGET = re.compile(
    r"\b(?:agree (?:on|with (?:the )?focus on)|support focusing on|"
    r"(?:continue |maintain (?:our )?)focus(?:ing)? on|"
    r"(?:consolidate|focus|pivot) (?:our )?votes? (?:against|on|toward)|"
    r"agree to vote(?: for| on)?|support (?:the )?(?:case against|focus on))\s+(?:voting for\s+)?Player(\d+)\b",
    re.I,
)
PAST_VOTE = re.compile(
    r"\b(?:past|earlier|previous|yesterday(?:'s)?)\s+votes?\b"
    r"|\bvot(?:ed|es?)\b.{0,45}\b(?:yesterday|last round|last day)\b", re.I,
)
SEER_CLAIM = re.compile(r"\b(?:i(?:'m| am) (?:the )?seer|i(?:'ve| have)? (?:checked|investigated))\b", re.I)
CHECK_REPORT = re.compile(
    r"\bI(?:'ve| have)? (?:checked|investigated) Player(\d+)(?:\s|[:,;])"
    r"[^.!?]{0,44}?\b(wolf|villager)\b", re.I,
)
AMBIGUOUS_VOTE = re.compile(
    r"\b(?:vote|consolidate (?:our )?votes?) (?:for |against |on )?(?:them|him|her)\b",
    re.I,
)
SILENCE = re.compile(r"\b(?:silence|silent|lack of (?:engagement|participation|contribution))\b", re.I)


def stated_vote_targets(content):
    return {int(seat) for pattern in (VOTE_CLAIM, PROPOSED_TARGET) for seat in pattern.findall(content)}


def vote_explanation(content, target):
    """Remove sentences that contradict the validated vote or repeat its announcement."""
    return " ".join(
        sentence for sentence in re.split(r"(?<=[.!?])\s+", content)
        if not stated_vote_targets(sentence) - {target}
        and not re.match(r"^I plan to vote Player\d+[.!?]?$", sentence, re.I)
    )


@dataclass
class Table:
    day: int
    phase: str
    me: int | None
    role: str
    allies: set[int]
    alive: set[int]
    checks: dict[int, str]
    revealed_roles: dict[int, str]
    wolves_remaining: int | None
    stalls: int
    resolved_vote_rounds: int
    actual_votes: dict[int, Counter]
    suspicion: Counter
    public_votes: dict[int, int]
    seer_claimants: set[int]
    public_check_reports: dict[int, dict[int, str]]
    revealed_seer_reports: dict[int, dict[int, str]]
    match_id: str
    contested_wolf_votes: list[tuple[int, int, set[int], set[int]]]

    @property
    def margin(self):
        if self.wolves_remaining is not None:
            return len(self.alive) - 2 * self.wolves_remaining
        return None

    @property
    def living_wolves(self):
        return self.alive & (self.allies | ({self.me} if self.role == "wolf" else set()))

    def endgame_vote(self):
        """Resolve only a three-seat village vote backed by a concrete record."""
        if self.phase != "day_vote" or self.role not in {"villager", "seer"} or len(self.alive) != 3:
            return None
        opponents = self.alive - {self.me}
        if len(opponents) != 2:
            return None

        for seat in sorted(opponents):
            if self.checks.get(seat) == "wolf":
                return seat, f"I'm the seer and checked Player{seat}: wolf."
            if self.checks.get(seat) == "villager":
                target = next(iter(opponents - {seat}))
                return target, f"I'm the seer and checked Player{seat}: villager. Only one wolf can remain."
        candidates = set()
        reason = {}
        for wolf, seer, wolf_voters, seer_voters in self.contested_wolf_votes:
            for suspect in opponents & seer_voters:
                other = next(iter(opponents - {suspect}))
                if other in wolf_voters:
                    candidates.add(suspect)
                    reason[suspect] = (f"Player{other} helped eliminate revealed wolf Player{wolf} in a close vote. "
                                       f"Player{suspect} voted for Player{seer}, the revealed seer who named that wolf.")
        if len(candidates) == 1:
            target = next(iter(candidates))
            # A conflicting report from a revealed seer warrants a model decision.
            other = next(iter(opponents - {target}))
            if not any(reports.get(target) == "villager" or reports.get(other) == "wolf"
                       for reports in self.revealed_seer_reports.values()):
                return target, reason[target]
        return None

    def urgent_seer_report(self):
        if self.phase != "day_vote" or self.margin not in (1, 2) or self.role not in {"villager", "seer"}:
            return None
        claimants = self.seer_claimants & self.alive
        if len(claimants) != 1:
            return None
        claimant = next(iter(claimants))
        wolves = {
            target for target, result in self.public_check_reports.get(claimant, {}).items()
            if result == "wolf" and target in self.alive - {claimant, self.me}
            and self.checks.get(target) != "villager"
        }
        if len(wolves) == 1:
            return claimant, next(iter(wolves))
        return None

    def chat_issue(self, content, vote_target=None):
        targets = stated_vote_targets(content)
        if vote_target is not None:
            if targets - {vote_target}:
                return "State one vote target and keep the explanation focused on that choice."
            targets.add(vote_target)
        elif AMBIGUOUS_VOTE.search(content):
            return "Set vote_target to a living seat for a proposed vote."
        if targets:
            if self.alive and targets - self.alive:
                return "Your proposed target is eliminated. Choose a living seat. You may discuss past votes."
            if self.role in {"villager", "seer"} and self.resolved_vote_rounds == 0 and SILENCE.search(content):
                return "Turn order can explain silence on Day 1. Ask a concrete question or cite a real claim."
        if self.resolved_vote_rounds == 0 and PAST_VOTE.search(content):
            return "No vote has resolved. Use actual discussion or ask a specific question."
        if self.role == "seer" and self.day == 1 and self.checks and "wolf" not in self.checks.values():
            seats_at_risk = {self.me, *self.checks}
            if SEER_CLAIM.search(content) and not seats_at_risk.intersection(self.public_votes.values()):
                return "Keep your clean check private while neither you nor the checked player is under a vote push."
        return None

    def wolf_night_rank(self, targets):
        def score(seat):
            vote = self.public_votes.get(seat)
            confirmed_pressure = sum(self.actual_votes.get(seat, {}).get(wolf, 0) for wolf in self.living_wolves)
            return (
                3.0 * (seat in self.seer_claimants)
                + 1.6 * (vote in self.living_wolves)
                + 1.1 * confirmed_pressure
                - 0.30 * self.suspicion[seat],
                -seat,  # A consistent choice gives uncoordinated wolves a useful default.
            )

        return sorted(targets, key=score, reverse=True)

    def rank_actions(self, actions, agreed_night_target):
        seats = {
            int(action.action_id): action for action in actions
            if action.action_id.isdecimal() and (action.label or "").casefold() != "abstain"
        }
        if self.phase == "night_wolf":
            order = self.wolf_night_rank(seats)
            if agreed_night_target in seats:
                order.remove(agreed_night_target)
                order.insert(0, agreed_night_target)
            return [seats[seat] for seat in order]

        pressure = Counter(self.public_votes.values())
        urgent = self.urgent_seer_report()
        backed_reports = Counter()
        for reports in self.revealed_seer_reports.values():
            for target, result in reports.items():
                backed_reports[target] += 1 if result == "wolf" else -1

        def score(seat):
            if self.phase == "night_seer":
                return 0.65 * abs(self.suspicion[seat]) + 0.8 * (seat in self.seer_claimants) - 0.32 * pressure[seat]
            if self.role == "wolf":
                return pressure[seat] + 0.55 * self.suspicion[seat] + 0.5 * (seat in self.seer_claimants)
            return (
                20.0 * (self.checks.get(seat) == "wolf")
                + self.suspicion[seat]
                + (2.2 * (seat == urgent[1]) - 1.1 * (seat == urgent[0]) if urgent else 0)
                + 1.7 * max(-1, min(1, backed_reports[seat]))
                + min(pressure[seat], 3) * (0.25 if self.margin in (1, 2) else 0.32)
            )

        # Equal evidence should not mechanically eliminate the lowest seat.
        def tie(seat):
            return blake2s(f"{self.match_id}:{self.day}:{self.me}:{seat}".encode(), digest_size=4).digest()

        return [seats[seat] for seat in sorted(seats, key=lambda seat: (-score(seat), tie(seat)))]

    def evidence(self):
        urgent = self.urgent_seer_report()
        return {
            "role": self.role,
            "phase": self.phase,
            "day": self.day,
            "living_seats": sorted(self.alive),
            "known_wolf_allies": sorted(self.allies),
            "your_checks": self.checks,
            "eliminated_seats_and_revealed_roles": self.revealed_roles,
            "wolves_left_estimate": self.wolves_remaining,
            "village_minus_wolves_estimate": self.margin,
            "consecutive_stalled_days": self.stalls,
            "resolved_vote_rounds": self.resolved_vote_rounds,
            "vote_based_suspicion": {seat: round(self.suspicion[seat], 2) for seat in sorted(self.alive)},
            "current_public_vote_hints": self.public_votes,
            "current_possible_seer_claims": sorted(self.seer_claimants),
            "unverified_public_check_reports": self.public_check_reports,
            "earlier_reports_from_revealed_seers": self.revealed_seer_reports,
            "lone_wolf_report_at_parity_risk": {"speaker": urgent[0], "target": urgent[1]} if urgent else None,
        }


class WerewolfMemory:
    """Track one table, including discussion that disappears from move states."""

    def __init__(self):
        self._discussion_day = None
        self._check_reports = {}
        self._first_report_day = {}
        self._discussion = {}
        self._sent_to = set()
        self._own_plan = ()

    def read(self, state, context):
        raw = state.raw
        game = raw.get("game_state") or {}
        by_name = {player["name"]: player["position"] for player in raw.get("players") or []}
        me = raw.get("your_position", context.seat_position)
        day = game.get("day") or 1
        phase = game.get("phase") or ""
        # Night N follows Day N-1. Preserve that discussion for the night vote.
        discussion_day = day - 1 if phase in {"night_wolf", "night_seer"} else day
        if self._discussion_day != discussion_day:
            self._discussion_day, self._discussion, self._sent_to, self._own_plan = discussion_day, {}, set(), ()
        for message in state.new_messages:
            if message.type == "chat":
                self._discussion[message.index] = message
                if not message.recipients and message.sender != me:
                    for seat, result in CHECK_REPORT.findall(message.content):
                        target, result = int(seat), result.lower()
                        self._check_reports.setdefault(message.sender, {}).setdefault(target, set()).add(result)
                        self._first_report_day.setdefault((message.sender, target, result), discussion_day)

        obs = raw.get("observation") or ""
        role = ROLE.search(obs) if isinstance(obs, str) else None
        role = role.group(1).lower() if role else "unknown"
        lines = obs.splitlines() if isinstance(obs, str) else []
        ally_text = next((line.partition(":")[2] for line in lines if line.lower().startswith("your fellow wolves:")), "")
        check_text = next((line.partition(":")[2] for line in lines if line.lower().startswith("your investigations:")), "")
        allies = {int(seat) for seat in SEAT.findall(ally_text)} if role == "wolf" else set()
        checks = {int(seat): result.lower() for seat, result in CHECK.findall(check_text)} if role == "seer" else {}
        alive = {by_name[name] for name in game["alive"] if name in by_name} if "alive" in game else set(by_name.values())
        revealed = {entry.get("player"): entry.get("role") for entry in game.get("dead") or []}

        history = game.get("vote_history") or []
        actual_votes = {}
        suspicion = Counter()
        stalls = 0
        for round_info in history:
            round_day = round_info.get("day") or day
            # Resignation timing within a day is absent from the public record.
            resigned = any(entry.get("day") == round_day and entry.get("cause") == "resigned"
                           for entry in game.get("dead") or [])
            stalls = 0 if round_info.get("eliminated") or resigned else stalls + 1
            decay = 0.88 ** max(0, day - round_day - 1)
            for voter, target in (round_info.get("votes") or {}).items():
                if voter not in by_name or voter == target:
                    continue
                seat = by_name[voter]
                target_seat = by_name.get(target)
                if target_seat is not None:
                    actual_votes.setdefault(seat, Counter())[target_seat] += decay
                target_role = revealed.get(target)
                if target_role == "wolf":
                    suspicion[seat] -= decay * (1.0 if round_info.get("eliminated") == target else 0.45)
                elif target_role in {"villager", "seer"} and round_info.get("eliminated") == target:
                    suspicion[seat] += decay * 0.48
                elif str(target).lower() == "abstain":
                    suspicion[seat] += decay * 0.22
                if revealed.get(voter) == "wolf" and target_seat in alive:
                    suspicion[target_seat] -= decay * 0.18

        public_votes, claims, public_checks = {}, set(), {}
        for _, message in sorted(self._discussion.items()):
            if message.recipients or message.sender not in alive or message.sender == me:
                continue
            if SEER_CLAIM.search(message.content):
                claims.add(message.sender)
            for seat, result in CHECK_REPORT.findall(message.content):
                public_checks.setdefault(message.sender, {})[int(seat)] = result.lower()
            # At most the latest recognizable statement from each sender contributes.
            vote = VOTE_CLAIM.search(message.content)
            if vote:
                target = int(vote.group(1))
                if target in alive:
                    public_votes[message.sender] = target
                else:
                    public_votes.pop(message.sender, None)

        count = game.get("wolf_count", raw.get("wolf_count"))
        if type(count) is not int and 7 <= len(by_name) <= 16:
            count = 2 if len(by_name) <= 11 else 3 if len(by_name) <= 15 else 4
        remaining = None
        if role == "wolf" and me is not None:
            remaining = len(alive & (allies | {me}))
        elif type(count) is int:
            remaining = max(0, count - sum(result == "wolf" for result in revealed.values()))

        revealed_roles = {by_name[name]: role for name, role in revealed.items() if name in by_name}
        revealed_seer_reports = {
            seat: {target: next(iter(results)) for target, results in self._check_reports[seat].items()
                   if len(results) == 1}
            for seat, shown_role in revealed_roles.items()
            if shown_role == "seer" and seat in self._check_reports
        }
        contested = contested_wolf_votes(history, by_name, revealed_roles, revealed_seer_reports, self._first_report_day)
        return Table(day, phase, me, role, allies, alive, checks, revealed_roles,
                     remaining, stalls, len(history), actual_votes, suspicion, public_votes, claims,
                     public_checks, revealed_seer_reports, state.session_id, contested)

    def agreed_target(self, table, legal_targets):
        wolves = table.living_wolves
        if not wolves:
            return None
        leader = min(wolves)
        eligible = legal_targets & (table.alive - wolves)
        if leader == table.me:
            return next((target for target in self._own_plan if target in eligible), None)
        for _, message in sorted(self._discussion.items(), reverse=True):
            plan = PLAN.fullmatch(message.content)
            if message.sender == leader and message.recipients == [table.me] and plan:
                day, primary, backup = plan.groups()
                if int(day) == self._discussion_day:
                    return next((int(target) for target in (primary, backup)
                                 if target is not None and int(target) in eligible), None)
        return None

    def coordinate(self, table):
        wolves = table.living_wolves
        if table.role != "wolf" or not wolves or table.me != min(wolves):
            return None
        recipients = sorted((wolves - {table.me}) - self._sent_to)
        targets = table.wolf_night_rank(table.alive - wolves)
        if not recipients or not targets:
            return None
        if not self._own_plan:
            self._own_plan = tuple(targets[:2])
        target = recipients[0]
        self._sent_to.add(target)
        primary, *backups = self._own_plan
        content = f"Night target after Day {table.day}: Player{primary}."
        if backups:
            content += f" Backup: Player{backups[0]}."
        return SendMessage(content, [target])


def contested_wolf_votes(history, by_name, revealed_roles, seer_reports, first_report_day):
    """Find one-vote margins where a later-revealed seer correctly named the wolf."""
    contests = []
    for round_info in history:
        wolf = by_name.get(round_info.get("eliminated"))
        if revealed_roles.get(wolf) != "wolf":
            continue
        voters = {}
        for voter, target in (round_info.get("votes") or {}).items():
            if voter in by_name and target in by_name:
                voters.setdefault(by_name[target], set()).add(by_name[voter])
        wolf_votes = voters.get(wolf, set())
        for seer, reports in seer_reports.items():
            seer_votes = voters.get(seer, set())
            if reports.get(wolf) != "wolf" or not seer_votes:
                continue
            if first_report_day[seer, wolf, "wolf"] <= (round_info.get("day") or 0) and len(wolf_votes) == len(seer_votes) + 1:
                contests.append((wolf, seer, wolf_votes, seer_votes))
    return contests
