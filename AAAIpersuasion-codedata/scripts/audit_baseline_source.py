#!/usr/bin/env python3
"""CPU-only source/prompt audit; this does not generate experimental dialogues."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.modern_pipeline import normalize_item
from evaluation.revision_prompts import strategy_prompt, PROMPT_VERSION, FACT_POLICY
from evaluation.revision_schema import SCHEMA_VERSION
from evaluation.ma2p import render, choose_meta_strategy
from utils.artifacts import hash_object, sha256_file, write_json
from utils.evaluation_io import read_json_or_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected', type=int, default=500)
    args = parser.parse_args()
    pairs = [normalize_item(r, i) for i, r in enumerate(read_json_or_jsonl(args.source))]
    ids = [item['id'] for item, _ in pairs]
    if len(ids) != args.expected or len(set(ids)) != len(ids):
        raise ValueError('Wrong scenario count or duplicate IDs')
    if any(item['initial_history'] for item, _ in pairs):
        raise ValueError('Formal test source contains preloaded dialogue')
    args.output.mkdir(parents=True, exist_ok=True)
    overlaps = []
    root = ROOT / 'baselines/ma2p'
    with (args.output / 'initial_wm_prompts.jsonl').open('w', encoding='utf-8') as handle:
        for item, _ in pairs:
            zero = strategy_prompt(item, [], 1)
            meta = choose_meta_strategy(item, root / 'method/kb_highlevel_500.json')
            perception = render(root, 'perception_preventive_generative_inference.txt', item['background'], item['goal'], '(no dialogue yet)') + '\n' + FACT_POLICY + '\nChoose exactly one meta_strategy from this frozen catalog based on public context: ' + json.dumps(meta['available_meta_strategies'], ensure_ascii=False)
            for answer in item['_offline_reference_persuader_replies']:
                if len(answer) >= 40 and any(answer in prompt for prompt in (zero, perception)):
                    overlaps.append(item['id'])
            handle.write(json.dumps({'scenario_id': item['id'], 'zero_shot_wm_prompt': zero,
                'ma2p_initial_perception_prompt': perception}, ensure_ascii=False) + '\n')
    report = {'audit_type': 'source_and_initial_prompt_CPU_only_not_experimental_results',
        'source': str(args.source), 'source_sha256': sha256_file(args.source),
        'scenario_count': len(ids), 'unique_scenarios': len(set(ids)), 'scenario_ids_sha256': hash_object(ids),
        'initial_history_nonempty': 0, 'reference_answer_available': sum(bool(i['_offline_reference_persuader_replies']) for i, _ in pairs),
        'omitted_empty_reference_turns': sum(len(i['_offline_reference_audit']['omitted_empty_turn_indices']) for i, _ in pairs),
        'truncated_reference_turns': sum(len(i['_offline_reference_audit']['truncated_reference_turn_indices']) for i, _ in pairs),
        'potential_long_reference_overlaps_in_initial_prompt': sorted(set(overlaps)),
        'goal_policy': 'exact public task goal is allowed; held-out answers and private states excluded',
        'prompt_version': PROMPT_VERSION, 'schema_version': SCHEMA_VERSION}
    write_json(args.output / 'source_audit.json', report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
