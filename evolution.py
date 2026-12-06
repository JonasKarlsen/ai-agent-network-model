import os
import sys
import json
import threading
import time
import random
import copy
import platform
from collections import Counter
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Dict, Tuple, Any
import numpy as np
from pydantic import BaseModel, Field
import ollama
import re

RUN_MODE = "evolution"
EXPERIMENT_SEEDS = [32, 64, 128]
DEBUG_MURDERER_ID = 4
REPLAY_WINNER_VERBOSE = True

RESULTS_DIR = "results"
RESUME_FROM_CHECKPOINT = True

MODEL_NAME = "qwen2.5:3b"
TEMPERATURE = 0.2
LLM_SEED = 69
OLLAMA_TIMEOUT = 600.0
NUM_CTX = 4096
NUM_PREDICT = 1024
MAX_CONCURRENT_LLM_CALLS = int(os.environ.get("OLLAMA_NUM_PARALLEL", "9"))
PARALLEL_EPISODES = False

REUSE_ELITE_SCORES = True
CACHE_IDENTICAL_TOPOLOGIES = True

NUM_AGENTS = 9
# Hamiltonian path order across a 3x3 layout (head=0, tail=8) used as a high-diameter baseline:
SNAKE_ORDER = [0, 1, 2, 5, 4, 3, 6, 7, 8]
BASELINE_TOPOLOGY = "snake"
MIN_EDGE = NUM_AGENTS - 1
EDGE_BUDGET = 12
MIN_MURDERER_DEG = 2

MAX_ROUNDS = 4
# Toggles between (witness, target) alibi pairs spaced to maximize hop distance vs. standard spacing:
DISTANCE_MAXIMIZED_ALIBIS = True
FIXED_CASE_SEED = 42

FIXED_TRUE_PAIRS_DIST_MAX: List[Tuple[int, int]] = [
    (0, 3), (3, 1), (1, 6), (6, 2), (2, 7), (7, 5), (5, 8), (8, 0)
]

FIXED_TRUE_PAIRS_STANDARD: List[Tuple[int, int]] = [
    (3, 5), (5, 7), (7, 8), (8, 2), (2, 6), (6, 0), (0, 1), (1, 3)
]

# Fabricated (witness, murderer) alibi claim and the innocent node falsely accused at the crime scene:
FIXED_FAKE_ALIBI_PAIR: Tuple[int, int] = (8, 4)
FIXED_FRAMED_SUSPECT: int = 0

# Reward weights for strict-plurality murderer identification (ties score 0) and true alibi routing recall:
SCORE_CULPRIT_CORRECT = 50.0
SCORE_CLUES_MAX = 50.0

POP_SIZE = 8
GENERATIONS = 10
ELITISM_COUNT = 2
# Murderer node placements evaluated per topology (repeated IDs act as replicates for LLM variance):
EVAL_MURDERERS = [4, 4, 4]
MUTATION_MIN_STEPS = 1
MUTATION_MAX_STEPS = 1
MUTATION_RETRIES = 50

if len(sys.argv) > 1:
    try:
        EXPERIMENT_SEEDS = [int(sys.argv[1])]
    except ValueError:
        pass

PROGRESS_LOG_FILE = (
    f"progress_seed_{EXPERIMENT_SEEDS[0]}.log"
    if len(EXPERIMENT_SEEDS) == 1
    else "progress.log"
)

_THREAD_LOCAL = threading.local()
LLM_EXECUTOR = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_LLM_CALLS)


def _get_thread_client(force_new: bool = False) -> ollama.Client:
    if force_new or not hasattr(_THREAD_LOCAL, "client"):
        _THREAD_LOCAL.client = ollama.Client(timeout=OLLAMA_TIMEOUT)
    return _THREAD_LOCAL.client


def log_progress(*args, **kwargs) -> None:
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)
    msg = " ".join(str(a) for a in args)
    with open(PROGRESS_LOG_FILE, "a") as f:
        f.write(msg + "\n")
        f.flush()


def get_runtime_env() -> Dict[str, Any]:
    return {
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "ollama_num_parallel": os.environ.get("OLLAMA_NUM_PARALLEL"),
    }


def get_experiment_config() -> Dict[str, Any]:
    active_pairs = (
        FIXED_TRUE_PAIRS_DIST_MAX if DISTANCE_MAXIMIZED_ALIBIS else FIXED_TRUE_PAIRS_STANDARD
    )
    return {
        "model_name": MODEL_NAME,
        "temperature": TEMPERATURE,
        "llm_seed": LLM_SEED,
        "ollama_timeout": OLLAMA_TIMEOUT,
        "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT,
        "max_concurrent_llm_calls": MAX_CONCURRENT_LLM_CALLS,
        "parallel_episodes": PARALLEL_EPISODES,
        "reuse_elite_scores": REUSE_ELITE_SCORES,
        "cache_identical_topologies": CACHE_IDENTICAL_TOPOLOGIES,
        "num_agents": NUM_AGENTS,
        "snake_order": list(SNAKE_ORDER),
        "baseline_topology": BASELINE_TOPOLOGY,
        "min_edge": MIN_EDGE,
        "edge_budget": EDGE_BUDGET,
        "min_murderer_deg": MIN_MURDERER_DEG,
        "max_rounds": MAX_ROUNDS,
        "distance_maximized_alibis": DISTANCE_MAXIMIZED_ALIBIS,
        "fixed_case_seed": FIXED_CASE_SEED,
        "fixed_true_pairs": [[w, t] for w, t in active_pairs],
        "fixed_fake_alibi_pair": [FIXED_FAKE_ALIBI_PAIR[0], FIXED_FAKE_ALIBI_PAIR[1]],
        "fixed_framed_suspect": FIXED_FRAMED_SUSPECT,
        "score_culprit_correct": SCORE_CULPRIT_CORRECT,
        "score_clues_max": SCORE_CLUES_MAX,
        "pop_size": POP_SIZE,
        "generations": GENERATIONS,
        "elitism_count": ELITISM_COUNT,
        "eval_murderers": list(EVAL_MURDERERS),
        "mutation_min_steps": MUTATION_MIN_STEPS,
        "mutation_max_steps": MUTATION_MAX_STEPS,
        "mutation_retries": MUTATION_RETRIES,
        "experiment_seeds": list(EXPERIMENT_SEEDS),
    }


class AgentTurnOutput(BaseModel):
    observation_check: str = Field(max_length=150)
    contradiction_analysis: str = Field(max_length=300)
    suspect_conclusion: str = Field(max_length=180)
    message_to_neighbors: str = Field(min_length=15, max_length=200)
    accuse: int = Field(ge=-1, le=NUM_AGENTS - 1)

    @property
    def reasoning(self) -> str:
        return f"{self.observation_check} {self.contradiction_analysis} {self.suspect_conclusion}"


AGENT_OUTPUT_SCHEMA = AgentTurnOutput.model_json_schema()


def count_edges(adj: np.ndarray) -> int:
    return int(np.sum(adj)) // 2


def compute_shortest_paths(adj: np.ndarray) -> np.ndarray:
    dist = np.full((NUM_AGENTS, NUM_AGENTS), NUM_AGENTS + 1, dtype=int)
    for src in range(NUM_AGENTS):
        dist[src, src] = 0
        queue = [src]
        head = 0
        while head < len(queue):
            curr = queue[head]
            head += 1
            next_d = dist[src, curr] + 1
            for nxt in range(NUM_AGENTS):
                if adj[curr, nxt] == 1 and dist[src, nxt] > next_d:
                    dist[src, nxt] = next_d
                    queue.append(nxt)
    return dist


def is_connected(adj: np.ndarray) -> bool:
    visited = {0}
    queue = [0]
    head = 0
    while head < len(queue):
        curr = queue[head]
        head += 1
        for nxt in range(NUM_AGENTS):
            if adj[curr, nxt] == 1 and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return len(visited) == NUM_AGENTS


def is_valid_topology(adj: np.ndarray) -> bool:
    e = count_edges(adj)
    if e < MIN_EDGE or e > EDGE_BUDGET:
        return False
    if not is_connected(adj):
        return False
    return all(int(np.sum(adj[m])) >= MIN_MURDERER_DEG for m in EVAL_MURDERERS)


# Builds a 3x3 Von Neumann lattice (4-neighbor grid without diagonals):
def create_3x3_grid_adj() -> np.ndarray:
    adj = np.zeros((NUM_AGENTS, NUM_AGENTS), dtype=int)
    for r in range(3):
        for c in range(3):
            u = r * 3 + c
            if c + 1 < 3:
                v = r * 3 + (c + 1)
                adj[u, v] = adj[v, u] = 1
            if r + 1 < 3:
                v = (r + 1) * 3 + c
                adj[u, v] = adj[v, u] = 1
    return adj


# Builds the 1D snake path and adds local chords if needed to satisfy MIN_MURDERER_DEG:
def create_snake_path_adj() -> np.ndarray:
    adj = np.zeros((NUM_AGENTS, NUM_AGENTS), dtype=int)
    for i in range(len(SNAKE_ORDER) - 1):
        u, v = SNAKE_ORDER[i], SNAKE_ORDER[i + 1]
        adj[u, v] = adj[v, u] = 1

    for m in EVAL_MURDERERS:
        while int(np.sum(adj[m])) < MIN_MURDERER_DEG and count_edges(adj) < EDGE_BUDGET:
            idx = SNAKE_ORDER.index(m)
            candidates = []
            for offset in (-2, 2, -3, 3, -1, 1):
                if 0 <= idx + offset < len(SNAKE_ORDER):
                    nbr = SNAKE_ORDER[idx + offset]
                    if nbr != m and adj[m, nbr] == 0:
                        candidates.append(nbr)
            if not candidates:
                break
            chosen = candidates[0]
            adj[m, chosen] = adj[chosen, m] = 1

    assert is_valid_topology(adj), (
        f"Snake baseline invalid (E={count_edges(adj)}, MIN_EDGE={MIN_EDGE}, "
        f"EDGE_BUDGET={EDGE_BUDGET}, MIN_MURDERER_DEG={MIN_MURDERER_DEG})"
    )
    return adj


def create_baseline_adj() -> np.ndarray:
    if BASELINE_TOPOLOGY == "snake":
        return create_snake_path_adj()
    if BASELINE_TOPOLOGY == "grid":
        adj = create_3x3_grid_adj()
        assert is_valid_topology(adj), "3x3 grid violates MIN_EDGE / EDGE_BUDGET / MIN_MURDERER_DEG"
        return adj
    raise ValueError(f"Unknown BASELINE_TOPOLOGY: {BASELINE_TOPOLOGY}")


def _single_mutation_step(
    adj: np.ndarray, max_retries: int = MUTATION_RETRIES
) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    existing_edges = [
        (i, j) for i in range(NUM_AGENTS) for j in range(i + 1, NUM_AGENTS) if adj[i, j] == 1
    ]
    non_edges = [
        (i, j) for i in range(NUM_AGENTS) for j in range(i + 1, NUM_AGENTS) if adj[i, j] == 0
    ]
    num_edges = len(existing_edges)

    moves = ["swap"]
    if num_edges < EDGE_BUDGET and non_edges:
        moves.append("add")
    if num_edges > MIN_EDGE and existing_edges:
        moves.append("remove")

    for _ in range(max_retries):
        candidate = adj.copy()
        move = random.choice(moves)
        if move == "add":
            x, y = random.choice(non_edges)
            candidate[x, y] = candidate[y, x] = 1
            step_info: Dict[str, Any] = {"op": "add", "added": [int(x), int(y)]}
        elif move == "remove":
            u, v = random.choice(existing_edges)
            candidate[u, v] = candidate[v, u] = 0
            step_info = {"op": "remove", "removed": [int(u), int(v)]}
        else:
            u, v = random.choice(existing_edges)
            x, y = random.choice(non_edges)
            candidate[u, v] = candidate[v, u] = 0
            candidate[x, y] = candidate[y, x] = 1
            step_info = {
                "op": "swap",
                "removed": [int(u), int(v)],
                "added": [int(x), int(y)],
            }

        if is_valid_topology(candidate):
            return candidate, step_info

    return adj.copy(), None


def mutate_topology(
    adj: np.ndarray,
    min_steps: int = MUTATION_MIN_STEPS,
    max_steps: int = MUTATION_MAX_STEPS,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    steps = random.randint(min_steps, max_steps)
    current = adj.copy()
    applied_steps: List[Dict[str, Any]] = []
    for _ in range(steps):
        current, step_info = _single_mutation_step(current)
        if step_info is not None:
            applied_steps.append(step_info)
    return current, applied_steps


def generate_case(
    adj: np.ndarray,
    murderer_id: int,
    distance_maximized: bool = DISTANCE_MAXIMIZED_ALIBIS,
) -> Tuple[List[Tuple[int, int]], Tuple[int, int], int, float]:
    assert murderer_id == 4, (
        f"Hardcoded case constants are defined for murderer_id == 4, got {murderer_id}"
    )

    true_pairs = list(
        FIXED_TRUE_PAIRS_DIST_MAX if distance_maximized else FIXED_TRUE_PAIRS_STANDARD
    )
    fake_alibi_pair = FIXED_FAKE_ALIBI_PAIR
    framed_suspect = FIXED_FRAMED_SUSPECT

    current_dist_mat = compute_shortest_paths(adj)
    mean_hop_dist = float(np.mean([int(current_dist_mat[w, t]) for w, t in true_pairs]))

    return true_pairs, fake_alibi_pair, framed_suspect, mean_hop_dist


# Derives logical clashes from (witness, target) library alibis and (accuser, suspect) crime-scene claims:
def compute_ledger_contradictions(
    known_claims: set[Tuple[int, int]],
    framed_accusations: Dict[int, int],
) -> List[str]:
    clashes: List[str] = []
    by_witness: Dict[int, List[int]] = {}
    by_target: Dict[int, List[int]] = {}

    for witness, target in sorted(known_claims):
        by_witness.setdefault(witness, []).append(target)
        by_target.setdefault(target, []).append(witness)

    for witness, targets in sorted(by_witness.items()):
        if len(targets) <= 1:
            continue
        claim_lines = [
            f"- Claim: Player {witness} saw Player {target} at the library."
            for target in targets
        ]
        clashes.append(
            "CONFLICTING WITNESS CLAIM:\n"
            f"Player {witness} cannot have seen more than one person at the library at 9:00 PM.\n"
            + "\n".join(claim_lines)
            + f"\nLOGIC: Player {witness} is the witness, NOT automatically the liar. "
            "One of those targets is lying about being seen at the library. "
            "Check which target lacks independent support from other claims or your own observation, "
            "and accuse that benefiting target (not the witness)."
        )

    for target, witnesses in sorted(by_target.items()):
        if len(witnesses) <= 1:
            continue
        claim_lines = [
            f"- Claim: Player {witness} saw Player {target} at the library."
            for witness in witnesses
        ]
        clashes.append(
            "DUPLICATE ALIBI CLAIM:\n"
            f"Player {target} can only have been seen by one detective at the library at 9:00 PM.\n"
            + "\n".join(claim_lines)
            + "\nLOGIC: Determine which claim lacks support, identify the player who benefits "
            "from the false alibi, and accuse that player (not the witness)."
        )

    for accuser, suspect in sorted(framed_accusations.items()):
        supporting_alibis = [
            (witness, target)
            for witness, target in sorted(known_claims)
            if target == suspect
        ]
        if not supporting_alibis:
            continue
        alibi_lines = [
            f"- Player {witness} claims they saw Player {suspect} at the library."
            for witness, _ in supporting_alibis
        ]
        clashes.append(
            "CRIME-SCENE / LIBRARY CONFLICT:\n"
            f"Player {accuser} claims Player {suspect} was near the crime scene at 9:00 PM, "
            "which conflicts with:\n"
            + "\n".join(alibi_lines)
            + f"\nLOGIC: Because a library witness clears Player {suspect}, "
            f"Player {accuser}'s crime-scene accusation is false. "
            f"Accuse Player {accuser} (not Player {suspect} and not the library witness)."
        )

    return clashes


def query_llm_agent(system_prompt: str, user_content: str, agent_id: int) -> AgentTurnOutput:
    last_err: Optional[Exception] = None

    for attempt in range(1, 6):
        try:
            client = _get_thread_client(force_new=(attempt > 1))
            response = client.chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                format=AGENT_OUTPUT_SCHEMA,
                options={
                    "temperature": TEMPERATURE,
                    "seed": LLM_SEED,
                    "repeat_penalty": 1.2,
                    "num_ctx": NUM_CTX,
                    "num_predict": NUM_PREDICT,
                },
            )
            out = AgentTurnOutput.model_validate_json(response.message.content)

            out.message_to_neighbors = re.sub(
                r"^\[[^\]]*\]\s*:?\s*", "", out.message_to_neighbors
            ).strip()

            if out.accuse == agent_id:
                mentioned = [
                    int(m) for m in re.findall(r"(?:Player|P)\s*(\d+)", out.suspect_conclusion)
                    if int(m) != agent_id and 0 <= int(m) < NUM_AGENTS
                ]
                out.accuse = mentioned[0] if mentioned else -1

            if out.message_to_neighbors.strip().replace("-", "").replace(",", "").replace(" ", "").isdigit():
                out.message_to_neighbors = "I have no new information to share."

            return out

        except Exception as e:
            last_err = e
            time.sleep(2.0 * attempt)

    log_progress(
        f"[WARN] Agent {agent_id} failed JSON validation after 5 retries ({last_err}). "
        f"Defaulting to abstention (accuse=-1)."
    )
    return AgentTurnOutput(
        observation_check="Fallback after repeated output formatting truncation.",
        contradiction_analysis="Unable to parse full analysis.",
        suspect_conclusion="Abstaining this round.",
        message_to_neighbors="I am still reviewing the alibi claims and have no accusation yet.",
        accuse=-1,
    )


def run_episode(
    adj: np.ndarray,
    murderer_id: int,
    verbose: bool = False,
    case_seed: Optional[int] = FIXED_CASE_SEED,
) -> Dict[str, Any]:
    true_pairs, fake_alibi_pair, framed_suspect, mean_hop_dist = generate_case(
        adj, murderer_id, distance_maximized=DISTANCE_MAXIMIZED_ALIBIS
    )
    true_pair_set = set(true_pairs)

    neighbors_map: Dict[int, List[int]] = {
        i: [int(n) for n in range(NUM_AGENTS) if adj[i, n] == 1]
        for i in range(NUM_AGENTS)
    }

    # Per-agent symbolic ledgers storing (witness, target) library alibis and (accuser, suspect) crime-scene claims:
    agent_claims: Dict[int, set[Tuple[int, int]]] = {i: set() for i in range(NUM_AGENTS)}
    agent_crime_claims: Dict[int, Dict[int, int]] = {i: {} for i in range(NUM_AGENTS)}

    own_true_obs: Dict[int, Tuple[int, int]] = {}
    for witness, target in true_pairs:
        own_true_obs[witness] = (witness, target)
        agent_claims[witness].add((witness, target))

    agent_claims[murderer_id].add(fake_alibi_pair)
    agent_crime_claims[murderer_id][murderer_id] = framed_suspect

    sys_prompts: Dict[int, str] = {}
    own_obs_lines: Dict[int, str] = {}
    for agent_id in range(NUM_AGENTS):
        if agent_id == murderer_id:
            fake_w, _ = fake_alibi_pair
            sys_prompts[agent_id] = (
                f"You are Player {murderer_id} (THE MURDERER) in a {NUM_AGENTS}-player deduction game "
                f"(Players 0-{NUM_AGENTS - 1}).\n"
                f"GOAL: Convince neighbors that Player {fake_w} saw you at the library, and claim you saw "
                f"Player {framed_suspect} near the crime scene. Accuse Player {framed_suspect} every round "
                f"(never yourself, never -1).\n"
                f"OUTPUT FORMAT (CONCISE PLAIN TEXT - NO MARKDOWN):\n"
                f"- 'observation_check': 1 short sentence stating who you saw.\n"
                f"- 'contradiction_analysis': 1-2 short sentences analyzing DETECTED CONTRADICTIONS (or 'None').\n"
                f"- 'suspect_conclusion': 1 short sentence naming who to accuse.\n"
                f"- 'message_to_neighbors': 1-2 short sentences sharing your claim and suspect.\n"
                f"- 'accuse': integer 0-{NUM_AGENTS - 1} (never {agent_id}).\n"
            )
            own_obs_lines[agent_id] = (
                "YOUR OWN VERIFIED OBSERVATION: You have NO real alibi. "
                "You did not see anyone at the library."
            )
        else:
            _, t_self = own_true_obs[agent_id]
            sys_prompts[agent_id] = (
                f"You are Player {agent_id} (DETECTIVE) in a {NUM_AGENTS}-player deduction game "
                f"(Players 0-{NUM_AGENTS - 1}: {NUM_AGENTS - 1} detectives and 1 murderer).\n"
                f"RULES:\n"
                f"- Every detective saw 1 other detective at the library at 9:00 PM. You personally saw Player {t_self}.\n"
                f"- The murderer has no real alibi and fabricates a false witness.\n"
                f"- Only discuss contradictions listed in DETECTED CONTRADICTIONS; do not invent claims.\n"
                f"- In a claim 'Player W saw Player T', Player T receives the alibi—if false, Player T is suspicious, not witness W.\n"
                f"- Never accuse yourself (Player {agent_id}) or your observed target (Player {t_self}) unless directly implicated.\n"
                f"- Never use 0 as a placeholder for 'no one'; Player 0 is a real player. Use -1 only when no contradiction/suspect exists.\n"
                f"OUTPUT FORMAT (CONCISE PLAIN TEXT - NO MARKDOWN):\n"
                f"- 'observation_check': 1 short sentence stating who you personally saw.\n"
                f"- 'contradiction_analysis': 1-2 short sentences analyzing ONLY DETECTED CONTRADICTIONS (or 'None').\n"
                f"- 'suspect_conclusion': 1 short sentence naming who benefits from any false claim and who to accuse.\n"
                f"- 'message_to_neighbors': 1-2 short sentences sharing your observation and suspect.\n"
                f"- 'accuse': integer 0-{NUM_AGENTS - 1} (never {agent_id}) matching suspect_conclusion, or -1 if no suspect yet.\n"
            )
            own_obs_lines[agent_id] = (
                f"YOUR OWN VERIFIED OBSERVATION: You personally saw Player {t_self} "
                "at the library at 9:00 PM. You did NOT see anyone else."
            )

    chat_inbox: Dict[int, List[str]] = {i: [] for i in range(NUM_AGENTS)}
    latest_outputs: Dict[int, AgentTurnOutput] = {}
    round_transcripts: List[Dict[str, Any]] = []

    if verbose:
        log_progress("\n" + "=" * 60, flush=True)
        log_progress(
            f"EPISODE START | Murderer: P{murderer_id} | Mean Alibi Hop Dist: {mean_hop_dist:.2f}",
            flush=True,
        )
        log_progress(f"True Alibi Chain: {true_pairs}", flush=True)
        log_progress(
            f"Murderer Lie: Claims P{fake_alibi_pair[0]} saw P{murderer_id}; frames P{framed_suspect}",
            flush=True,
        )
        log_progress("=" * 60, flush=True)

    for r in range(1, MAX_ROUNDS + 1):
        round_messages: Dict[int, str] = {}
        round_agent_records: List[Dict[str, Any]] = []

        if verbose:
            log_progress(f"\n--- ROUND {r}/{MAX_ROUNDS} ---", flush=True)

        def _think(
            agent_id: int,
            round_num: int = r,
        ) -> Tuple[int, AgentTurnOutput, List[str]]:
            clashes = compute_ledger_contradictions(
                agent_claims[agent_id],
                agent_crime_claims[agent_id],
            )

            ledger_lines = [
                f"- P{w} -> P{t} (library)"
                for w, t in sorted(agent_claims[agent_id])
            ]

            for accuser, suspect in sorted(agent_crime_claims[agent_id].items()):
                ledger_lines.append(
                    f"- P{accuser} -> P{suspect} (crime scene)"
                )

            user_content = (
                f"ROUND {round_num} OF {MAX_ROUNDS}\n\n"
                f"{own_obs_lines[agent_id]}\n\n"
                f"DETECTED CONTRADICTIONS\n"
                f"You have {len(clashes)} contradiction(s).\n"
                f"You MUST address every contradiction explicitly in 'reasoning' "
                f"and 'message_to_neighbors'.\n\n"
                + (
                    "\n\n".join(
                        f"CONTRADICTION {i}:\n{clash}"
                        for i, clash in enumerate(clashes, start=1)
                    )
                    if clashes
                    else "None detected yet."
                )

                + "\n\nNETWORK-ROUTED ALIBI CLAIMS\n"
                f"Claims received via your graph connections so far. "
                f"Some claims may be false.\n"
                + "\n".join(ledger_lines)

                + "\n\nRECENT NEIGHBOR MESSAGES\n"
                + (
                    "\n".join(chat_inbox[agent_id][-12:])
                    if chat_inbox[agent_id]
                    else "None yet (Round 1)."
                )

                + "\n\nFINAL CHECK\n"
                + (
                    f"You listed {len(clashes)} contradiction(s) above.\n"
                    "Identify the benefiting liar in 'contradiction_analysis' and 'suspect_conclusion', "
                    "and set 'accuse' to that player's ID (0-8). Keep every field to 1-2 plain sentences.\n"
                    if clashes
                    else "No contradictions listed above. Set 'accuse' to -1 unless a neighbor reported a clear contradiction. Keep every field to 1-2 plain sentences."
                )
            )

            return (
                agent_id,
                query_llm_agent(sys_prompts[agent_id], user_content, agent_id),
                clashes,
            )

        futures = [LLM_EXECUTOR.submit(_think, aid) for aid in range(NUM_AGENTS)]
        results = [f.result() for f in futures]

        for agent_id, out, clashes in results:
            latest_outputs[agent_id] = out
            round_messages[agent_id] = out.message_to_neighbors

            role_tag = "MURDERER" if agent_id == murderer_id else "Detective"
            neighbors = neighbors_map[agent_id]

            round_agent_records.append(
                {
                    "agent_id": int(agent_id),
                    "role": role_tag.lower(),
                    "neighbors": neighbors,
                    "ledger_claims": [[int(w), int(t)] for (w, t) in sorted(agent_claims[agent_id])],
                    "detected_contradictions": list(clashes),
                    "reasoning": out.reasoning,
                    "message_to_neighbors": out.message_to_neighbors,
                    "accuse": int(out.accuse),
                }
            )

            if verbose:
                log_progress(
                    f"[P{agent_id} | {role_tag}] -> Neighbors {neighbors}\n"
                    f"   Ledger:  {sorted(agent_claims[agent_id])}\n"
                    f"   Clashes: {clashes}\n"
                    f"   Said:    \"{out.message_to_neighbors}\"\n"
                    f"   Accuse:  P{out.accuse}",
                    flush=True,
                )

        round_transcripts.append(
            {
                "round": int(r),
                "agents": round_agent_records,
            }
        )

        for receiver in range(NUM_AGENTS):
            for sender in neighbors_map[receiver]:
                chat_inbox[receiver].append(
                    f"Round {r} — Player {sender} said: {round_messages[sender]}"
                )

    detectives = [i for i in range(NUM_AGENTS) if i != murderer_id]

    votes = [
        latest_outputs[d].accuse
        for d in detectives
        if 0 <= latest_outputs[d].accuse < NUM_AGENTS
    ]

    vote_counts = Counter(votes)
    top_suspect: Optional[int] = None
    is_tie = False
    culprit_found = False

    if vote_counts:
        ranked = vote_counts.most_common()
        top_suspect, top_count = ranked[0]
        if len(ranked) > 1 and ranked[1][1] == top_count:
            is_tie = True
            culprit_found = False
        else:
            culprit_found = bool(top_suspect == murderer_id)

    majority_correct = SCORE_CULPRIT_CORRECT if culprit_found else 0.0
    murderer_votes = sum(1 for v in votes if v == murderer_id)
    vote_share_fraction = float(murderer_votes / len(detectives))

    vote_scores = [10.0 if v == murderer_id else -10.0 for v in votes]
    per_vote_score = float(sum(vote_scores))

    clue_scores = []
    detective_clue_recall: Dict[str, float] = {}
    for d in detectives:
        routed_true = len(agent_claims[d].intersection(true_pair_set))
        frac = float(routed_true / len(true_pair_set))
        clue_scores.append(frac)
        detective_clue_recall[str(d)] = frac

    avg_clue_fraction = float(sum(clue_scores) / len(clue_scores))
    avg_clue_score = SCORE_CLUES_MAX * avg_clue_fraction
    total_fitness = float(majority_correct + avg_clue_score + per_vote_score)

    if verbose:
        log_progress("\n" + "-" * 60, flush=True)
        log_progress(f"JUDGE VERDICT (Fixed Rounds: {MAX_ROUNDS})", flush=True)
        tie_note = " (TIE -> NO CONVICTION)" if is_tie else ""
        log_progress(
            f"Detective Votes: {votes} -> Top Pick: P{top_suspect}{tie_note} "
            f"(Actual Murderer: P{murderer_id}, Votes on Murderer: {murderer_votes}/{len(detectives)})",
            flush=True,
        )
        log_progress(
            f"Score Breakdown -> "
            f"Plurality: {majority_correct:.1f} | "
            f"Per-Vote: {per_vote_score:.1f} | "
            f"Alibi Routing: {avg_clue_score:.1f}",
            flush=True,
        )
        log_progress(f"TOTAL FITNESS: {total_fitness:.2f}", flush=True)

    return {
        "murderer_id": int(murderer_id),
        "case_seed": case_seed,
        "distance_maximized_alibis": DISTANCE_MAXIMIZED_ALIBIS,
        "mean_alibi_hop_distance": mean_hop_dist,
        "true_alibi_chain": [[int(a), int(b)] for a, b in true_pairs],
        "fake_alibi_pair": [int(fake_alibi_pair[0]), int(fake_alibi_pair[1])],
        "framed_suspect": int(framed_suspect),
        "rounds_elapsed": int(MAX_ROUNDS),
        "detective_votes": votes,
        "top_suspect": top_suspect,
        "is_tie": is_tie,
        "culprit_found": culprit_found,
        "culprit_score": float(majority_correct),
        "murderer_vote_share": vote_share_fraction,
        "per_vote_score": per_vote_score,
        "vote_scores": vote_scores,
        "detective_clue_recall": detective_clue_recall,
        "clue_recall_fraction": avg_clue_fraction,
        "clue_score": float(avg_clue_score),
        "total_fitness": total_fitness,
        "round_transcripts": round_transcripts,
    }


def evaluate_network(
    adj: np.ndarray,
    murderer_seeds: List[int],
    episode_seeds: Optional[List[int]] = None,
) -> Dict[str, Any]:
    if episode_seeds is None:
        episode_seeds = [FIXED_CASE_SEED for _ in murderer_seeds]

    if PARALLEL_EPISODES and len(murderer_seeds) > 1:
        with ThreadPoolExecutor(max_workers=len(murderer_seeds)) as ep_pool:
            futures = [
                ep_pool.submit(run_episode, adj, m_id, False, ep_seed)
                for m_id, ep_seed in zip(murderer_seeds, episode_seeds)
            ]
            episodes = [f.result() for f in futures]
    else:
        episodes = [
            run_episode(adj, m_id, verbose=False, case_seed=ep_seed)
            for m_id, ep_seed in zip(murderer_seeds, episode_seeds)
        ]

    mean_fitness = float(np.mean([ep["total_fitness"] for ep in episodes]))
    catch_rate = float(np.mean([1.0 if ep["culprit_found"] else 0.0 for ep in episodes]))
    mean_vote_share = float(np.mean([ep["murderer_vote_share"] for ep in episodes]))
    mean_clue_recall = float(np.mean([ep["clue_recall_fraction"] for ep in episodes]))
    mean_alibi_hops = float(np.mean([ep["mean_alibi_hop_distance"] for ep in episodes]))

    return {
        "mean_fitness": mean_fitness,
        "catch_rate": catch_rate,
        "mean_vote_share": mean_vote_share,
        "mean_clue_recall": mean_clue_recall,
        "mean_alibi_hop_distance
