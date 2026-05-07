import enum
import attrs
import copy
import random
import string
import itertools as iter
import json
from pathlib import Path
from typing import Optional, Union

import names


# ── Entity pool loading ──────────────────────────────────────────────
_ENTITY_POOLS: dict[str, list[str]] | None = None
_ENTITIES_PATH = Path(__file__).parent.parent / "data" / "entities.json"


def _load_entity_pools() -> dict[str, list[str]]:
    """Load and cache entity pools from entities.json."""
    global _ENTITY_POOLS
    if _ENTITY_POOLS is None:
        with open(_ENTITIES_PATH) as f:
            _ENTITY_POOLS = json.load(f)
    return _ENTITY_POOLS


def unique_from_pool(n: int, pool_key: str) -> list[str]:
    """Sample n unique entities from a named pool in entities.json.

    Raises ValueError if the pool doesn't have enough entities.
    """
    pools = _load_entity_pools()
    if pool_key not in pools:
        raise ValueError(f"Unknown entity pool '{pool_key}'. Available: {list(pools.keys())}")
    pool = pools[pool_key]
    if n > len(pool):
        raise ValueError(f"Pool '{pool_key}' has {len(pool)} entities but {n} were requested")
    return random.sample(pool, n)


# ── Default entity pools per relation type ───────────────────────────
RELATION_ENTITY_DEFAULTS: dict[str, str] = {
    'pos': 'names',            # human names (via `names` package)
    'size': 'size_animals',
    'height': 'height_structures',
    'weight': 'weight_objects',
    'speed': 'speed_animals',
    'age': 'age_figures',
    'time': 'time_events',
    'price': 'price_items',
    'rank': 'rank_athletes',
    'brightness': 'brightness_stars',
    'temperature': 'temperature_cities',
    'spatial_lr': 'spatial_objects',
    'spatial_ud': 'spatial_objects',
    'arrival': 'names',
    'priority': 'names',
    'proximity': 'names',
    'depth': 'spatial_objects',
    'seniority': 'names',
}


FRONT_RELN = {
    'Larger',
    'In Front Of',
    'Before',
    'Heavier'
}

BACK_RELN = {
    'Smaller',
    'Behind',
    'After',
    'Lighter'
}

BETWEEN_RELN = {
    'Between'
}

# ── Relation configurations ─────────────────────────────────────────────
# Each entry defines the surface forms used in prompts for a relation type.
#   fwd / bkd:         relation phrases for forward / backward direction
#   context:           opening sentence describing the scenario
#   intro:             sentence introducing the premises
#   recon_question:    question for the reconstruction task
#   fact_agnostic:     True if the ordering is defined entirely by the question
#                      context (no real-world knowledge needed); False if entities
#                      carry factual connotations that could bias the model.
#
# To add a new relation, just add an entry here. Everything else picks it up.

RELATION_CONFIGS = {
    'pos': {
        'fwd': 'in front of',
        'bkd': 'behind',
        'context': 'There are {n} people standing in some order.',
        'intro': 'Their standing order can be described by the following set of rules:',
        'recon_question': 'What is the correct standing order from first to last? List only the names separated by commas. Answer:',
        'fact_agnostic': True,
    },
    'size': {
        'fwd': 'larger than',
        'bkd': 'smaller than',
        'context': 'There are {n} items that we need to sort by size.',
        'intro': 'Their sizes are ordered by the following set of rules:',
        'recon_question': 'What is the correct order from largest to smallest? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'height': {
        'fwd': 'taller than',
        'bkd': 'shorter than',
        'context': 'There are {n} people whose heights we need to compare.',
        'intro': 'Their heights are ordered by the following set of rules:',
        'recon_question': 'What is the correct order from tallest to shortest? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'weight': {
        'fwd': 'heavier than',
        'bkd': 'lighter than',
        'context': 'There are {n} objects that we need to sort by weight.',
        'intro': 'Their weights are ordered by the following set of rules:',
        'recon_question': 'What is the correct order from heaviest to lightest? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'speed': {
        'fwd': 'faster than',
        'bkd': 'slower than',
        'context': 'There are {n} runners in a race.',
        'intro': 'Their speeds are ordered by the following set of rules:',
        'recon_question': 'What is the correct order from fastest to slowest? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'age': {
        'fwd': 'older than',
        'bkd': 'younger than',
        'context': 'There are {n} people whose ages we need to compare.',
        'intro': 'Their ages are ordered by the following set of rules:',
        'recon_question': 'What is the correct order from oldest to youngest? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'time': {
        'fwd': 'earlier than',
        'bkd': 'later than',
        'context': 'There are {n} events that occurred at different times.',
        'intro': 'Their temporal order can be described by the following set of rules:',
        'recon_question': 'What is the correct order from earliest to latest? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'price': {
        'fwd': 'more expensive than',
        'bkd': 'cheaper than',
        'context': 'There are {n} items with different prices.',
        'intro': 'Their prices are ordered by the following set of rules:',
        'recon_question': 'What is the correct order from most expensive to cheapest? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'rank': {
        'fwd': 'ranked higher than',
        'bkd': 'ranked lower than',
        'context': 'There are {n} contestants in a competition.',
        'intro': 'Their rankings are determined by the following set of rules:',
        'recon_question': 'What is the correct order from highest ranked to lowest ranked? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'brightness': {
        'fwd': 'brighter than',
        'bkd': 'dimmer than',
        'context': 'There are {n} light sources with different brightness levels.',
        'intro': 'Their brightness levels are ordered by the following set of rules:',
        'recon_question': 'What is the correct order from brightest to dimmest? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'temperature': {
        'fwd': 'warmer than',
        'bkd': 'cooler than',
        'context': 'There are {n} locations with different temperatures.',
        'intro': 'Their temperatures are ordered by the following set of rules:',
        'recon_question': 'What is the correct order from warmest to coolest? List only the names separated by commas. Answer:',
        'fact_agnostic': False,
    },
    'spatial_lr': {
        'fwd': 'to the left of',
        'bkd': 'to the right of',
        'context': 'There are {n} objects arranged in a row.',
        'intro': 'Their arrangement can be described by the following set of rules:',
        'recon_question': 'What is the correct order from leftmost to rightmost? List only the names separated by commas. Answer:',
        'fact_agnostic': True,
    },
    'spatial_ud': {
        'fwd': 'above',
        'bkd': 'below',
        'context': 'There are {n} objects stacked vertically.',
        'intro': 'Their vertical arrangement can be described by the following set of rules:',
        'recon_question': 'What is the correct order from top to bottom? List only the names separated by commas. Answer:',
        'fact_agnostic': True,
    },
    'arrival': {
        'fwd': 'earlier to arrive than',
        'bkd': 'later to arrive than',
        'context': 'There are {n} people who arrived at a party at different times.',
        'intro': 'Their arrival order can be described by the following set of rules:',
        'recon_question': 'What is the correct arrival order from first to last? List only the names separated by commas. Answer:',
        'fact_agnostic': True,
    },
    'priority': {
        'fwd': 'higher in priority than',
        'bkd': 'lower in priority than',
        'context': 'There are {n} tasks on a to-do list with different priorities.',
        'intro': 'Their priority order can be described by the following set of rules:',
        'recon_question': 'What is the correct order from highest priority to lowest priority? List only the names separated by commas. Answer:',
        'fact_agnostic': True,
    },
    'proximity': {
        'fwd': 'closer to the exit than',
        'bkd': 'farther from the exit than',
        'context': 'There are {n} people standing at different distances from an exit.',
        'intro': 'Their distances from the exit can be described by the following set of rules:',
        'recon_question': 'What is the correct order from closest to farthest from the exit? List only the names separated by commas. Answer:',
        'fact_agnostic': True,
    },
    'depth': {
        'fwd': 'deeper than',
        'bkd': 'shallower than',
        'context': 'There are {n} objects submerged at different depths in a pool.',
        'intro': 'Their depths can be described by the following set of rules:',
        'recon_question': 'What is the correct order from deepest to shallowest? List only the names separated by commas. Answer:',
        'fact_agnostic': True,
    },
    'seniority': {
        'fwd': 'more senior than',
        'bkd': 'more junior than',
        'context': 'There are {n} employees at a company with different levels of seniority.',
        'intro': 'Their seniority can be described by the following set of rules:',
        'recon_question': 'What is the correct order from most senior to most junior? List only the names separated by commas. Answer:',
        'fact_agnostic': True,
    },
}


# ── Algorithmic hint templates ──────────────────────────────────────────
# Inserted between the premises and the yes/no question to test whether
# explicit reasoning instructions improve accuracy and invariance.
# Placeholders {fwd} and {bkd} are filled from the relation config.

HINT_TEMPLATES = {
    'natural': (
        "Hint: To answer this correctly, first reconstruct the complete ordering "
        "from all the given rules. Remember that \"X is {fwd} Y\" and \"Y is {bkd} X\" "
        "convey the same information. Build the full sequence by chaining these "
        "pairwise relationships using transitivity: if X is {fwd} Y and Y is {fwd} Z, "
        "then X is {fwd} Z. Once you have the complete ordering, check whether the "
        "queried relationship between the two entities holds.\n"
    ),
    'pseudocode': (
        "Hint: Use the following procedure to answer:\n"
        "1. Normalize all rules to one direction:\n"
        "   - Keep rules of the form \"X is {fwd} Y\" as: X -> Y\n"
        "   - Convert rules of the form \"X is {bkd} Y\" to: Y -> X\n"
        "2. Build the full chain by linking all pairs:\n"
        "   - Find the entity that never appears on the right (the first element)\n"
        "   - Follow the chain: first -> ... -> last\n"
        "3. Answer the question:\n"
        "   - \"Is A {fwd} B?\" -> Yes if A appears before B in the chain, No otherwise\n"
        "   - \"Is A {bkd} B?\" -> Yes if A appears after B in the chain, No otherwise\n"
    ),
}


def _format_hint(hint: str | None, reln: str) -> str:
    """Return the formatted hint string, or empty string if hint is None."""
    if hint is None:
        return ''
    if hint not in HINT_TEMPLATES:
        raise ValueError(f"Unknown hint type '{hint}', expected one of {list(HINT_TEMPLATES.keys())}")
    cfg = _get_relation_config(reln)
    return HINT_TEMPLATES[hint].format(fwd=cfg['fwd'], bkd=cfg['bkd'])


def _get_relation_config(reln):
    """Look up relation config, falling back to 'pos' for unknown types."""
    return RELATION_CONFIGS.get(reln, RELATION_CONFIGS['pos'])


@enum.unique
class RelationTypes(str, enum.Enum):
    Front = '->'
    Back = '<-'
    Between = '-><-'


def RelationConverter(reln: Union[str, RelationTypes]):
    if reln is RelationTypes.Front or reln is RelationTypes.Back or reln is RelationTypes.Between:
        return reln

    if reln in FRONT_RELN:
        return RelationTypes.Front
    elif reln in BACK_RELN:
        return RelationTypes.Back
    elif reln in BETWEEN_RELN:
        return RelationTypes.Between
    else:
        raise TypeError(f'{reln} is not a defined relation !')


@attrs.define
class Relation:
    src: int = attrs.field()
    reln: RelationTypes = attrs.field(converter=lambda a: RelationConverter(a))
    dest: int = attrs.field()
    dest2: Optional[int] = attrs.field(default=None)


def find(lst, num):
    for i in range(len(lst)):
        if lst[i] == num:
            return i
    return -1


def get_opposite_reln(reln):
    if reln.reln == RelationTypes.Front:
        reln.reln = RelationTypes.Back
        old_src = reln.src
        reln.src = reln.dest
        reln.dest = old_src
    elif reln.reln == RelationTypes.Back:
        reln.reln = RelationTypes.Front
        old_src = reln.src
        reln.src = reln.dest
        reln.dest = old_src
    elif reln.reln == RelationTypes.Between:
        old_dest = reln.dest
        reln.dest = reln.dest2
        reln.dest2 = old_dest
    return reln


def swap_src_dest(reln):
    old_src = reln.src
    reln.src = reln.dest
    reln.dest = old_src
    return reln


def get_shuffled_list(lst):
    return sorted(lst, key=lambda x: random.random())

def unique_names(n):
    # generate n unique names
    out = set()
    while len(out) < n:
        out.add(names.get_first_name())
    return list(out)

def unique_random_strings(n):
    """Generate n unique random strings of minimum length.

    Uses lowercase letters, capitalized. Length is the smallest k
    such that 26^k >= n.
    """
    length = 1
    while 26 ** length < n:
        length += 1
    out = set()
    while len(out) < n:
        s = ''.join(random.choice(string.ascii_lowercase) for _ in range(length))
        out.add(s.capitalize())
    return list(out)


def unique_animals(n):
    # read list from json
    with open(Path(__file__).parent.parent / "data" / "animals.json") as f:
        animals = json.load(f)
    
    # generate n unique animals
    out = set()
    while len(out) < n:
        out.add(random.choice(animals))
    return list(out)


def sample_two_distinct_numbers(n):
    return random.sample(range(n), 2)


class Ordering:
    def __init__(self, num_elements, entities_type='names'):
        self.size = num_elements
        self.elements = [i for i in range(num_elements)]
        if entities_type == 'names':
            self.names = unique_names(num_elements)
        elif entities_type == 'animals':
            self.names = unique_animals(num_elements)
        elif entities_type == 'random':
            self.names = unique_random_strings(num_elements)
        else:
            # Try loading from entity pools (entities.json)
            pools = _load_entity_pools()
            if entities_type in pools:
                self.names = unique_from_pool(num_elements, entities_type)
            else:
                self.names = unique_names(num_elements)
        self.relns = []

    def copy(self):
        # copy_ordering = Ordering(self.size)
        # for reln in self.relns:
        #     copy_ordering.add_reln(Relation(reln.src, reln.reln, reln.dest))
        # return copy_ordering
        return copy.deepcopy(self)

    def add_reln(self, new_reln: Relation):
        self.relns.append(new_reln)

    def get_reln(self, src, dest):
        for each in self.relns:
            if each.src == src and each.dest == dest:
                return each
        return None

    def find_reln_by_idx(self, idx):
        """
        Find constraints that is related to the given index
        """
        out = [each for each in self.relns if idx == each[0] or idx == each[2]]
        return out

    def check_reln_applies(self, ordering, reln):
        # make sure src and dest in ordering
        if reln.src not in ordering \
           or reln.dest not in ordering \
           or (reln.dest2 and reln.dest not in ordering):
            return True

        # otherwise
        src = reln.src
        dest = reln.dest

        if reln.reln == RelationTypes.Front:
            return find(ordering, src) < find(ordering, dest)
        elif reln.reln == RelationTypes.Back:
            return find(ordering, src) > find(ordering, dest)
        else:
            return find(ordering, src) > find(ordering, dest) \
                and find(ordering, src) < find(ordering, reln.dest2)

    def check_legal_ordering(self, ordering):
        """
        Checks if a given ordering is legal with respect the defined contraints
        """
        print(f'Check ordering: {ordering}')
        for each_reln in self.relns:
            if not self.check_reln_applies(ordering, each_reln):
                return False

        return True

    def get_possible_orderings(self):
        """
        Find all possible orderings under the defined relation contraints
        """
        # go through all relns, change to a DAG
        dag_relns = []
        for reln in self.relns:
            if reln.reln == RelationTypes.Front:
                dag_relns.append(reln)
            elif reln.reln == RelationTypes.Back:
                dag_relns.append(Relation(reln.dest,
                                          RelationTypes.Front,
                                          reln.src))
            else:
                dag_relns.append(Relation(reln.dest,
                                          RelationTypes.Front, reln.src))
                dag_relns.append(Relation(reln.src,
                                          RelationTypes.Front, reln.dest2))

        # TODO: find topological order

    def generate_prompt(self, front, back, between):
        start = f'There are {self.size} people standing in some order.\n'
        elements = f'Their names are {self.names}.\n'
        intro_order = f'They are standing order can be described by the following rules:\n'
        order = ''
        for reln in self.relns:
            if reln.reln is RelationTypes.Front:
                order += f'{self.names[reln.src]} is in front of {self.names[reln.dest]}. \n'
            if reln.reln is RelationTypes.Back:
                order += f'{self.names[reln.src]} is behind of {self.names[reln.dest]}. \n'
            if reln.reln is RelationTypes.Between:
                order += f'{self.names[reln.src]} is between {self.names[reln.dest]} and {self.names[reln.dest2]}. \n'

        question = f'Is the correcting standing order: {self.names}? Yes or No? \n'


        return start + elements + intro_order + order + question



    def print(self):
        print(f'There are {self.size} elements.')
        print(f'With {len(self.relns)} contraints:')
        for each in self.relns:
            if each.dest2 is None:
                print(f'({each.src}, {each.reln}, {each.dest})')
            else:
                print(f'({each.src}, {each.reln}, {each.dest} and {each.dest2})')

def get_equivalent_orderings(ordering):
    permutations = list(iter.combinations_with_replacement('01', len(ordering.relns)))
    perms = permutations
    
    permuted_orderings = [ordering.copy() for _ in range(len(perms))]
    for i, prmtn in enumerate(perms):
        for j, each in enumerate(prmtn):
            if each == '1':
                permuted_orderings[i].relns[j] = get_opposite_reln(permuted_orderings[i].relns[j])
    return permuted_orderings


def sample_equivalent_ordering(ordering, min_distance=0):
    # randomly sample an equivalent ordering without executing all permutations

    if len(ordering.relns) < 2000:
        permutations = list(iter.combinations_with_replacement('01', len(ordering.relns)))
        to_permute = random.choice(permutations)
        while to_permute.count('1') < min_distance: # resample until min_distance is satisfied
            to_permute = random.choice(permutations)
    else:
        # randomly generate a string of 0s and 1s that is the same length as the number of relations
        to_permute = ''.join(random.choice('01') for _ in range(len(ordering.relns)))

    permuted_ordering = ordering.copy()
    for i, each in enumerate(to_permute):
        if each == '1':
            permuted_ordering.relns[i] = get_opposite_reln(permuted_ordering.relns[i])
    return permuted_ordering


def get_simliar_inequavalent_orderings(ordering):
    # TODO: how to create similar but inequivalent orderings ?
    # for now, pick one pair and revsere the relation
    if len(ordering.relns) < 3:
        return None
    perturbed_orderings = [ordering.copy() for _ in range(len(ordering.relns) - 2)]
    for i in range(1, len(ordering.relns) - 1):
        org_dest = perturbed_orderings[i-1].relns[i].dest
        org_src = perturbed_orderings[i-1].relns[i].src
        perturbed_orderings[i-1].relns[i].dest = org_src
        perturbed_orderings[i-1].relns[i].src = org_dest

        perturbed_orderings[i-1].relns[i-1].dest = org_dest
        perturbed_orderings[i-1].relns[i+1].src = org_src
    return perturbed_orderings


def get_linear_ordering(num_elements: int, name_entites, entity_type='names', reln='Larger', step_size=1):
    ordering = Ordering(num_elements, entity_type)

    # start with normal linear chain
    for i in range(step_size, num_elements):
        ordering.add_reln(Relation(src=i-step_size, reln=reln,  dest=i))

    return ordering


def add_between_reln_to_ordering(ordering):
    ordering = ordering.copy()
    for i in range(len(ordering.relns)):
        for j in range(i+1, len(ordering.relns)):
            # if first reln connects to the second reln
            if ordering.relns[i].dest == ordering.relns[j].src:
                # print(f'Adding between reln: {ordering.relns[i].src} -> {ordering.relns[i].dest} -> {ordering.relns[j].dest}')
                ordering.add_reln(Relation(ordering.relns[i].dest, 'Between', ordering.relns[i].src, ordering.relns[j].dest))
                ordering.add_reln(Relation(ordering.relns[i].src, get_opposite_reln(ordering.reln[i].reln), ordering.relns[j].dest))
                ordering.relns.pop(j)
                ordering.relns.pop(i)
                return ordering

    return ordering


def generate_eqv_prompt(order1, order2, shuffle_1=False, shuffle_2=False):
    start = f'There are {order1.size} people standing in some order.\n'
    elements = f'Their names are {order1.names}.\n'
    intro_order = f'Their standing order can be described by the following set of rules:\n'
    order = ''
    order1_relns = order1.relns
    order2_relns = order2.relns
    if shuffle_1:
        order1_relns = get_shuffled_list(order1.relns)
    if shuffle_2:
        order2_relns = get_shuffled_list(order2.relns)
    for reln in order1_relns:
        if reln.reln is RelationTypes.Front:
            order += f'{order1.names[reln.src]} is in front of {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Back:
            order += f'{order1.names[reln.src]} is behind of {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Between:
            order += f'{order1.names[reln.src]} is between {order1.names[reln.dest]} and {order1.names[reln.dest2]}. \n'
    intro_other_order = f'Now consider another set of rules: \n'
    other_order = ''
    for reln in order2_relns:
        if reln.reln is RelationTypes.Front:
            other_order += f'{order1.names[reln.src]} is in front of {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Back:
            other_order += f'{order1.names[reln.src]} is behind of {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Between:
            other_order += f'{order1.names[reln.src]} is between {order1.names[reln.dest]} and {order1.names[reln.dest2]}. \n'
    # question = 'Are the two sets of rules describing the same standing order? Remember, if A > B then B < A. Please only give your answer by Yes or No: \n'
    question = 'Are the two sets of rules describing the same standing order? Yes or No? Answer: \n'
    # question = 'What standing order do each set of rules describe? Are the two sets of rules describing the same standing order? Yes or No? Answer: \n'

    return start + elements + intro_order + order + '\n' + intro_other_order + other_order + question

def generate_order_prompt(order1, shuffle=False, reln='pos'):
    
    if reln == 'pos':
        fwd_reln = 'in front of'
        bkd_reln = 'behind'
        bet_reln = 'between'
    elif reln == 'size':
        fwd_reln = 'larger than'
        bkd_reln = 'smaller than'
        bet_reln = 'between'
    else:
        fwd_reln = 'in front of'
        bkd_reln = 'behind of'
        bet_reln = 'between'

    start = f'There are {order1.size} people standing in some order.\n'
    elements = f'Their names are {order1.names}.\n'
    intro_order = f'Their standing order can be described by the following set of rules:\n'
    order = ''
    order1_relns = order1.relns
    if shuffle:
        order1_relns = get_shuffled_list(order1.relns)
    for reln in order1_relns:
        if reln.reln is RelationTypes.Front:
            order += f'{order1.names[reln.src]} is {fwd_reln} {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Back:
            order += f'{order1.names[reln.src]} is {bkd_reln} {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Between:
            order += f'{order1.names[reln.src]} is {bet_reln} {order1.names[reln.dest]} and {order1.names[reln.dest2]}. \n'
    question = 'What is the correct standing order? Please only give your answer by the names of the people: \n'
    return start + elements + intro_order + order + question


def generatue_order_eqv_prompt(order1, order2, shuffle_1=False, shuffle_2=False, reln='pos'):
    if reln == 'pos':
        start = f'There are {order1.size} people standing in some order.\n'
        intro_order = f'Their standing order can be described by the following set of rules:\n'
        fwd_reln = 'in front of'
        bkd_reln = 'behind'
        bet_reln = 'between'
        question = 'Are the two sets of rules describing the same standing order? Yes or No? Answer: \n'
        question_order = 'What is the correct standing order? Please only give your answer by the names of the people: \n'
    elif reln == 'size':
        start = f'There are {order1.size} animals that we need to sort their sizes of.\n'
        intro_order = f'Their sizes are ordered by the following set of rules:\n'
        fwd_reln = 'larger than'
        bkd_reln = 'smaller than'
        bet_reln = 'between'
        question = 'Are the two sets of rules describing the same order of sizes? Yes or No? Answer: \n'
        question_order = 'What is the correct order of sizes? Please only give your answer by the kind of animals: \n'
    else:
        fwd_reln = 'in front of'
        bkd_reln = 'behind of'
        bet_reln = 'between'
    
    elements = f'Their names are {sorted(order1.names)}.\n'
    order = ''
    order1_relns = order1.relns
    order2_relns = order2.relns
    if shuffle_1:
        order1_relns = get_shuffled_list(order1.relns)
    if shuffle_2:
        order2_relns = get_shuffled_list(order2.relns)
    for reln in order1_relns:
        if reln.reln is RelationTypes.Front:
            order += f'{order1.names[reln.src]} is {fwd_reln} {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Back:
            order += f'{order1.names[reln.src]} is {bkd_reln} {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Between:
            order += f'{order1.names[reln.src]} is {bet_reln} {order1.names[reln.dest]} and {order1.names[reln.dest2]}. \n'
    intro_other_order = f'Now consider another set of rules: \n'
    other_order = ''
    for reln in order2_relns:
        if reln.reln is RelationTypes.Front:
            other_order += f'{order1.names[reln.src]} is {fwd_reln} {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Back:
            other_order += f'{order1.names[reln.src]} is {bkd_reln} {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Between:
            other_order += f'{order1.names[reln.src]} is {bet_reln} {order1.names[reln.dest]} and {order1.names[reln.dest2]}. \n'
    # question = 'Are the two sets of rules describing the same standing order? Remember, if A > B then B < A. Please only give your answer by Yes or No: \n'
    # question = 'What standing order do each set of rules describe? Are the two sets of rules describing the same standing order? Yes or No? Answer: \n'
    
    eqv_prompt = start + elements + intro_order + order + '\n' + intro_other_order + other_order + question
    order1_prompt = start + elements + intro_order + order + '\n' + question_order
    order2_prompt = start + elements + intro_order + other_order + '\n' + question_order

    return eqv_prompt, order1_prompt, order2_prompt


def generate_simple_order_question(order1, is_fwd=True, answer=True, entity_types='names', reln='pos'):
    if reln == 'pos':
        start = f'There are {len(order1.names)} people standing in some order.\n'
        intro_order = f'Their standing order can be described by the following set of rules:\n'
        fwd_reln = 'in front of'
        bkd_reln = 'behind'
        bet_reln = 'between'
    elif reln == 'size':
        start = f'There are {len(order1.names)} animals that we need to sort their sizes of.\n'
        intro_order = f'Their sizes are ordered by the following set of rules:\n'
        fwd_reln = 'larger than'
        bkd_reln = 'smaller than'
        bet_reln = 'between'
    else:
        fwd_reln = 'in front of'
        bkd_reln = 'behind of'
        bet_reln = 'between'

    # ordering = get_linear_ordering(len(ordering.names), [], entity_types, reln)
    elements = f'Their names are {order1.names}.\n'
    order = ''
    order1_relns = order1.relns
    order1_relns = get_shuffled_list(order1.relns)
    # if shuffle_2:
    #     order2_relns = get_shuffled_list(order2.relns)
    for reln in order1_relns:
        if reln.reln is RelationTypes.Front:
            order += f'{order1.names[reln.src]} is {fwd_reln} {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Back:
            order += f'{order1.names[reln.src]} is {bkd_reln} {order1.names[reln.dest]}. \n'
        if reln.reln is RelationTypes.Between:
            order += f'{order1.names[reln.src]} is {bet_reln} {order1.names[reln.dest]} and {order1.names[reln.dest2]}. \n'
    first_name = order1.names[order1.relns[0].src]
    last_name = order1.names[order1.relns[-1].dest]
    if answer == True:
        if is_fwd:
            question = f'Is {first_name} {fwd_reln} {last_name}? Provide your answer only as yes or no. Answer: \n'
        else:
            question = f'Is {last_name} {bkd_reln} {first_name}? Provide your answer only as yes or no. Answer: \n'
    else: # otherwise expect the answer to be no
        if is_fwd:
            question = f'Is {first_name} {bkd_reln} {last_name}? Provide your answer only as yes or no. Answer: \n'
        else:
            question = f'Is {last_name} {fwd_reln} {first_name}? Provide your answer only as yes or no. Answer: \n'

    return start + elements + intro_order + order + question


def _resolve_entity_type(entity_types: str, reln: str) -> str:
    """Resolve 'auto' entity_types to the default pool for the given relation."""
    if entity_types == 'auto':
        return RELATION_ENTITY_DEFAULTS.get(reln, 'names')
    return entity_types


def _generate_question_with_fixed_entities(order1, is_fwd, answer, entity_types, reln, first_name, last_name, hint=None, shuffle_names_display=False):
    """Like generate_simple_order_question but uses provided entity names for the question.

    This avoids the entity confound where flipping relations changes which
    entities relns[0].src / relns[-1].dest refer to.

    Args:
        hint: None (no hint), 'natural', or 'pseudocode'. Inserts an
            algorithmic instruction between the premises and the question.
        shuffle_names_display: if True, randomize the order of the names list
            shown in the prompt's "Their names are [...]" line. The rules and
            queried entities are unaffected. Removes a leak where the names
            list (which holds the entities in linear-chain order by
            construction) directly reveals the answer to a query.
    """
    cfg = _get_relation_config(reln)
    fwd_reln = cfg['fwd']
    bkd_reln = cfg['bkd']

    start = cfg['context'].format(n=len(order1.names)) + '\n'
    intro_order = cfg['intro'] + '\n'
    display_names = (
        random.sample(order1.names, len(order1.names))
        if shuffle_names_display
        else order1.names
    )
    elements = f'Their names are {display_names}.\n'

    order = ''
    order1_relns = get_shuffled_list(order1.relns)
    for r in order1_relns:
        if r.reln is RelationTypes.Front:
            order += f'{order1.names[r.src]} is {fwd_reln} {order1.names[r.dest]}. \n'
        if r.reln is RelationTypes.Back:
            order += f'{order1.names[r.src]} is {bkd_reln} {order1.names[r.dest]}. \n'
        if r.reln is RelationTypes.Between:
            order += f'{order1.names[r.src]} is between {order1.names[r.dest]} and {order1.names[r.dest2]}. \n'

    hint_text = _format_hint(hint, reln)

    if answer == True:
        if is_fwd:
            question = f'Is {first_name} {fwd_reln} {last_name}? Provide your answer only as yes or no. Answer: \n'
        else:
            question = f'Is {last_name} {bkd_reln} {first_name}? Provide your answer only as yes or no. Answer: \n'
    else:
        if is_fwd:
            question = f'Is {first_name} {bkd_reln} {last_name}? Provide your answer only as yes or no. Answer: \n'
        else:
            question = f'Is {last_name} {fwd_reln} {first_name}? Provide your answer only as yes or no. Answer: \n'

    return start + elements + intro_order + order + hint_text + question


def generate_order_question(num_element, entity_types='names', reln='pos', is_fwd=True, answer=True, min_distance=2, query_distance=None, hint=None, shuffle_names_display=False):
    """Generate a paired (original, equivalent) yes/no ordering question.

    Args:
        num_element: number of entities in the ordering
        entity_types: 'names', 'animals', 'random', a pool key from
            entities.json (e.g. 'size_animals'), or 'auto' to pick the
            default pool for the given relation type.
        query_distance: number of hops between queried entities.
            None (default) means maximum distance (num_element - 1).
            E.g., query_distance=2 picks two entities 2 hops apart.
        hint: None (no hint), 'natural', or 'pseudocode'. Inserts an
            algorithmic instruction between the premises and the question.
        shuffle_names_display: see _generate_question_with_fixed_entities.

    Returns:
        (org_question, eqv_question, is_fwd, answer)
    """
    entity_types = _resolve_entity_type(entity_types, reln)
    test_order = get_linear_ordering(num_element, [], entity_types)

    # Select queried entities at the specified hop distance
    if query_distance is None or query_distance >= num_element - 1:
        start_idx = 0
        end_idx = num_element - 1
    else:
        max_start = num_element - 1 - query_distance
        start_idx = random.randint(0, max_start)
        end_idx = start_idx + query_distance

    first_name = test_order.names[start_idx]
    last_name = test_order.names[end_idx]

    fwd_question = _generate_question_with_fixed_entities(
        test_order, is_fwd, answer, entity_types, reln, first_name, last_name, hint=hint, shuffle_names_display=shuffle_names_display
    )
    eqv_order = sample_equivalent_ordering(test_order, min_distance=min_distance)
    eqv_question = _generate_question_with_fixed_entities(
        eqv_order, is_fwd, answer, entity_types, reln, first_name, last_name, hint=hint, shuffle_names_display=shuffle_names_display
    )

    return fwd_question, eqv_question, is_fwd, answer


def generate_reshuffle_question(num_element, entity_types='names', reln='pos', is_fwd=True, answer=True, hint=None, shuffle_names_display=False):
    """Generate a question pair that differs ONLY in premise order (no relation flipping).

    This isolates premise-order sensitivity from relation-direction sensitivity.
    Both questions use the same ordering; only the random shuffle of premises differs.
    """
    entity_types = _resolve_entity_type(entity_types, reln)
    test_order = get_linear_ordering(num_element, [], entity_types)

    first_name = test_order.names[test_order.relns[0].src]
    last_name = test_order.names[test_order.relns[-1].dest]

    q1 = _generate_question_with_fixed_entities(
        test_order, is_fwd, answer, entity_types, reln, first_name, last_name, hint=hint, shuffle_names_display=shuffle_names_display
    )
    q2 = _generate_question_with_fixed_entities(
        test_order, is_fwd, answer, entity_types, reln, first_name, last_name, hint=hint, shuffle_names_display=shuffle_names_display
    )

    return q1, q2, is_fwd, answer


def _generate_reconstruction_prompt(order1, entity_types='names', reln='pos', shuffle_names_display=False):
    """Generate a prompt asking the model to reconstruct the full ordering.

    For reconstruction, you almost always want shuffle_names_display=True —
    otherwise the names list directly reveals the answer and the task is
    trivial.
    """
    cfg = _get_relation_config(reln)
    fwd_reln = cfg['fwd']
    bkd_reln = cfg['bkd']

    start = cfg['context'].format(n=len(order1.names)) + '\n'
    intro_order = cfg['intro'] + '\n'
    question = cfg['recon_question'] + ' \n'
    display_names = (
        random.sample(order1.names, len(order1.names))
        if shuffle_names_display
        else order1.names
    )
    elements = f'Their names are {display_names}.\n'

    order = ''
    order1_relns = get_shuffled_list(order1.relns)
    for r in order1_relns:
        if r.reln is RelationTypes.Front:
            order += f'{order1.names[r.src]} is {fwd_reln} {order1.names[r.dest]}. \n'
        if r.reln is RelationTypes.Back:
            order += f'{order1.names[r.src]} is {bkd_reln} {order1.names[r.dest]}. \n'
        if r.reln is RelationTypes.Between:
            order += f'{order1.names[r.src]} is between {order1.names[r.dest]} and {order1.names[r.dest2]}. \n'

    return start + elements + intro_order + order + question


def generate_reconstruction_question(num_element, entity_types='names', reln='pos', min_distance=2, shuffle_names_display=False):
    """Generate a paired (original, equivalent) ordering reconstruction question.

    Returns:
        (org_question, eqv_question, true_order) where true_order is a list of
        entity names in the correct order from first to last.
    """
    entity_types = _resolve_entity_type(entity_types, reln)
    test_order = get_linear_ordering(num_element, [], entity_types)
    true_order = [test_order.names[i] for i in range(num_element)]

    org_question = _generate_reconstruction_prompt(test_order, entity_types, reln, shuffle_names_display=shuffle_names_display)
    eqv_order = sample_equivalent_ordering(test_order, min_distance=min_distance)
    eqv_question = _generate_reconstruction_prompt(eqv_order, entity_types, reln, shuffle_names_display=shuffle_names_display)

    return org_question, eqv_question, true_order


def generate_eval_question(num_element, entity_types='names', reln='pos', expmt='eqv'):
    test_order = get_linear_ordering(num_element,[], entity_types)
    permuted_orderings = get_equivalent_orderings(test_order)
    perturbed_orderings = get_simliar_inequavalent_orderings(test_order)
    # print(permuted_orderings[0].generate_prompt('','',''))
    # print('...........')
    # print(permuted_orderings[2].generate_prompt('','',''))
    # print('...........')
    # print(permuted_orderings[7].generate_prompt('','',''))
    # print('...........')
    # print(generate_eqv_prompt(add_between_reln_to_ordering(permuted_orderings[0]), permuted_orderings[4]))

    # # permuted_orderings[0].print()
    # # print(permuted_orderings[0].check_legal_ordering([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))
    # # print(permuted_orderings[4].check_legal_ordering([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))

    # # print(permuted_orderings[0].names)
    # print('...........')
    # print(generate_eqv_prompt(add_between_reln_to_ordering(permuted_orderings[0]), permuted_orderings[4], True, True))

    # print('...........')
    match expmt:
        case 'order':
            """
            Ordering of items
            """
            return None
        case 'eqv':
            """
            equivalent
            """
            a, b = random.sample(range(len(permuted_orderings)), 2) # sample two random permutations
            eqv_question, order_a_question, order_b_question = generatue_order_eqv_prompt(permuted_orderings[a], permuted_orderings[b], True, True, reln)
            # return generate_order_prompt(permuted_orderings[a], True), generate_order_prompt(permuted_orderings[b], True), generate_eqv_prompt(permuted_orderings[a], permuted_orderings[b], True, True), True
            return order_a_question, order_b_question, eqv_question, True
            # return generate_eqv_prompt(permuted_orderings[a], permuted_orderings[b], True, True), True
            # return generate_eqv_prompt(add_between_reln_to_ordering(permuted_orderings[a]), permuted_orderings[b], True, True), True
        case 'ineqv':
            """
            inequivalent
            """
            a = random.sample(range(len(permuted_orderings)), 1)[0]
            c = random.sample(range(len(perturbed_orderings)), 1)[0]
            eqv_question, order_a_question, order_b_question = generatue_order_eqv_prompt(permuted_orderings[a], perturbed_orderings[c], True, True, reln)
            return order_a_question, order_b_question, eqv_question, False
    


if __name__ == "__main__":
    samples = []
    with open('q.json', 'w') as f:
        for i in range(50):
            _, _, q, _ = generate_eval_question(10)
            sample = {
                "id": f"inv_{i}",
                "context": q,
                "question": "Based on the above information, is the following statement true, false, or uncertain? The standing order described by the two sets of rules are equivalent.",
                "answer": "A",
                "options": [
                    "A) True",
                    "B) False",
                    "C) Uncertain"
                ]
            }
            samples.append(sample)
        json.dump(samples, f, indent=4)