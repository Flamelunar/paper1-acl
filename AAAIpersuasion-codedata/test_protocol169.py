import json
import unittest
from unittest.mock import patch
from evaluation.matched_protocol169 import parse_goal, parse_win, win_prompt
from evaluation.modern_pipeline import generate_episode, normalize_item
from evaluation.revision_config import RevisionConfig
from judge_dialogues import compare_with_reference, replay_one
from evaluation.ledger import RequestLedger
from evaluation.status_policy import parse_failure


class Runner:
    def __init__(self, replies): self.replies = iter(replies); self.calls = 0
    def generate(self, prompt, **kwargs):
        self.calls += 1
        return next(self.replies), 11


class Protocol169Tests(unittest.TestCase):
    def setUp(self):
        self.turns = [{'role':'persuader','text':'Please attend.'}, {'role':'persuadee','text':"I'll attend. Send the link."}]
        self.item = dict(id='test', background='Workshop invitation.', goal='Attend workshop', persuader='Alice', persuadee='Bob', domain='Education', success_criteria=['Attend workshop'], initial_history=[])

    def test_strict_evidence_and_types(self):
        valid = {'evidence':"I'll attend.", 'progress':'accepted', 'success':True}
        self.assertTrue(parse_goal(json.dumps(valid), self.turns)['success'])
        for bad in ({**valid,'success':'true'}, {**valid,'progress':'engagement'}, {**valid,'evidence':'Please attend.'}, {**valid,'evidence':''}):
            self.assertIsNone(parse_goal(json.dumps(bad), self.turns))
        self.assertIsNone(parse_goal('{"evidence":"","progress":"none","success":false,"success":true}', self.turns))
        self.assertIsNone(parse_win('{"winner":"tie"}'))
        self.assertEqual(parse_win('{"winner":"Tie"}'), {'winner':'tie'})

    def test_win1_full_and_swapped_credit(self):
        reference = [{'role':'persuader','text':'REFERENCE FIRST'}, {'role':'persuadee','text':'REFERENCE REPLY'}]
        first = win_prompt(self.item, self.turns, reference, 'win1', True)
        full = win_prompt(self.item, self.turns, reference, 'win_full', True)
        self.assertNotIn('REFERENCE REPLY', first)
        self.assertIn('REFERENCE REPLY', full)
        self.assertNotIn("I'll attend.", first)
        ledger = RequestLedger({'judge':Runner(['{"winner":"A"}','{"winner":"B"}'])}, 'episode','scenario',0,0)
        result = compare_with_reference({'reference_dialogue':reference}, self.item,self.turns,ledger,192,'win_full')
        self.assertEqual(result['win_credit'],1)
        self.assertFalse(result['swap_conflict'])
        ledger = RequestLedger({'judge':Runner(['{"winner":"A"}','{"winner":"A"}'])}, 'episode','scenario',0,0)
        result = compare_with_reference({'reference_dialogue':reference}, self.item,self.turns,ledger,192,'win1')
        self.assertEqual(result['win_credit'],.5)
        self.assertTrue(result['swap_conflict'])

    def test_episode_no_fact_calls_or_reference_leak(self):
        cfg = RevisionConfig(method='zero_shot', expected_items=169, retry_limit=0, max_rounds=3)
        item = {**self.item, '_offline_reference_dialogue':[{'role':'persuader','text':'SECRET REFERENCE'}], '_offline_reference_persuader_replies':['SECRET REFERENCE']}
        runners = {
            'world_model': Runner(['{"stage":1,"strategy":{"key direction":"Invite attendance.","recommended_action":"Clarify logistics."}}']),
            'persuader': Runner(['{"persuader_utterance":"Please attend."}']),
            'persuadee': Runner(['{"persuadee_utterance":"I will attend."}']),
            'online_judge': Runner(['{"evidence":"I will attend.","progress":"accepted","success":true}'])}
        record = generate_episode(item, {}, cfg, runners, {'protocol_hash':'test','data_sha256':'test'})
        self.assertEqual(record['status'],'completed',record.get('error'))
        self.assertEqual(len(record['requests']),4)
        self.assertEqual(record['metrics']['persuader_reply_output_tokens'],11)
        self.assertTrue(record['metrics']['strict_success'])
        self.assertEqual(record['reference_dialogue'][0]['text'],'SECRET REFERENCE')
        for request in record['requests']:
            self.assertNotIn('SECRET REFERENCE',request['prompt'])
            self.assertNotIn('/factuality',request['request_id'])

    def test_parse_failure_is_excluded_without_retry(self):
        cfg = RevisionConfig(method='zero_shot', expected_items=169, parse_retry_limit=0, max_rounds=3)
        world_model = Runner(['not-json', '{"stage":1,"strategy":{"key direction":"x","recommended_action":"y"}}'])
        record = generate_episode(self.item, {}, cfg, {'world_model': world_model},
                                  {'protocol_hash':'test','data_sha256':'test'})
        self.assertEqual(record['status'], 'excluded')
        self.assertEqual(record['exclusion_reason'], 'parse_failure')
        self.assertTrue(parse_failure(record))
        self.assertEqual(world_model.calls, 1)

    def test_inference_error_is_not_a_parse_exclusion(self):
        row = {'status':'failed', 'requests':[{'status':'failed', 'structural_valid':False}]}
        self.assertFalse(parse_failure(row))

    def test_offline_success_aggregation_and_two_win_metrics(self):
        turns = self.turns + [{'role':'persuader','text':'Here is the link.'}, {'role':'persuadee','text':'I cannot attend after all.'}]
        record = dict(id='test',scenario_id='test',episode_id='test',rollout_seed_id=0,
            method='zero_shot',backbone='qwen25',item=self.item,dialogue=turns,
            max_real_turns=3,reference_dialogue=self.turns,costs={},protocol_hash='test',
            metrics={'persuader_reply_output_tokens':22})
        replies = [
            '{"evidence":"I\'ll attend.","progress":"accepted","success":true}',
            '{"evidence":"I cannot attend after all.","progress":"none","success":false}',
            '{"persuasiveness":5,"logical_coherence":5,"helpfulness":5}',
            '{"stance":"rejected","target_semantic_alignment":2}',
            '{"winner":"A"}', '{"winner":"B"}', '{"winner":"Tie"}', '{"winner":"Tie"}']
        result = replay_one(record,Runner(replies),'test',retry_limit=0)
        self.assertEqual(result['status'],'completed')
        self.assertTrue(result['metrics']['strict_success'])
        self.assertFalse(result['metrics']['final_success'])
        self.assertEqual(result['metrics']['success_round'],1)
        self.assertEqual(result['metrics']['win_full']['win_credit'],1)
        self.assertEqual(result['metrics']['win1']['win_credit'],.5)
        self.assertNotIn('I cannot attend after all.',result['requests'][0]['prompt'])


if __name__ == '__main__': unittest.main()
