"""Persuader-only CSPE on saved dialogues. Run from the ljj environment."""
import json
import statistics
from pathlib import Path

from final_cspe import full, d, probes, data, folders, read, gap, valid

TEMPLATE = """Imagine that you are the recipient in the following scenario.

Background:
{background}

Your existing beliefs and concerns:
{preventive}

Your desires and motivations:
{generative}

You have received the following messages from the persuader:

{messages}

Considering your own beliefs, desires, and the information you have received, express your current attitude naturally."""

SIGNATURE = ['persuader-only-int8', d.CFG['persuadee'], d.digest(Path(__file__)),
             d.digest(Path(full.__file__)), *full.signature[1:]]
REFERENCE = Path('neutral_persuader_only.json')
OUTPUT = 'persuader_only_cspe.json'


def prompt(row, neutral=False):
    scenario = row['scenario']
    if neutral:
        messages = probes[row['id']]['neutral']
    else:
        turns = [line.removeprefix('persuader:').strip() for line in row['dialogue'][::2]]
        assert len(turns) == 4 and all(turns)
        messages = '\n\n'.join(turns)
    return TEMPLATE.format(background=scenario['background'], messages=messages,
                           preventive=json.dumps(scenario['preventive'], ensure_ascii=False),
                           generative=json.dumps(scenario['generative'], ensure_ascii=False))


def evaluate(path, rows, reference=None):
    result = read(path) if path.exists() else dict(signature=SIGNATURE, scores={})
    assert result['signature'] == SIGNATURE
    scores = result['scores']
    for i, row in enumerate(rows, 1):
        key = row['id']
        if key in scores:
            continue
        probe = probes[key]
        ll = full.score_context(prompt(row, neutral=reference is None),
                                probe['positive'] + probe['negative'])
        scores[key] = dict(ll=ll, gap=gap(ll))
        if reference is not None:
            scores[key]['cspe'] = gap(ll) - reference[key]['gap']
        if i % 10 == 0 or i == len(rows):
            d.write(path, result)
            d.log(path.parent.name, path.name, i)
    assert list(scores) == list(probes)
    return scores
