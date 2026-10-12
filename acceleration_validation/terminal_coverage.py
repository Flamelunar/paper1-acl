import json
from pathlib import Path

def terminal_coverage(report, output, cells, expected):
    rows=report['main_table']
    assert len(rows)==len(cells)
    for row in rows:
        assert row['unknown_episodes']==0
        assert row['metric_complete'] or (row['valid_denominator']==0 and row['excluded_parse_failures']==expected and row['success_percent'] is None)
    for cell in cells:
        ledger_sets=[]
        for parent in ('generation','judges/qwen3_14b'):
            p=Path(output)/parent/cell['backbone']/cell['method']/f"repeat-{cell['repeat_id']}"/'results.jsonl'
            data=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            assert len(data)==expected
            assert all(r['status'] in ('completed','excluded') for r in data)
            ids={r['scenario_id'] for r in data}
            assert len(ids)==expected
            ledger_sets.append(ids)
        assert ledger_sets[0]==ledger_sets[1]
    return True
