import json
import unittest
from daily_data import transitions,identity
from daily_protocol import public_speech,proposal_prompt,persuadee_prompt,order_credit,assessment,goal_schema
from train_daily_grpo import budget_for,format_reward

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.p={'scenario_id':'dp_test','scenario':{'background':'Mary is unsure about meditation.','goal':'try meditation','persuader':'John','persuadee':'Mary'},'reference':'SECRET_GOLD','strategies':['SECRET_STRATEGY']}
    def test_private_source_fields_do_not_leak(self):
        for prompt in [proposal_prompt(self.p,[]),persuadee_prompt(self.p,[])]:
            self.assertNotIn('SECRET',prompt)
    def test_role_boundary(self):
        self.assertEqual(public_speech('John: Please try it.\nMary: I agree.',self.p,'persuader'),'Please try it.')
        self.assertEqual(public_speech('John: Please try it. Mary: I agree.',self.p,'persuader'),'Please try it.')
        self.assertEqual(public_speech('Mary: No thanks. Persuader: Please reconsider.',self.p,'persuadee'),'No thanks.')
        self.assertEqual(public_speech('My name is Mary and I am unsure.',self.p,'persuadee'),'My name is Mary and I am unsure.')
        with self.assertRaises(ValueError):public_speech('Mary: I agree.',self.p,'persuader')
    def test_actual_goal_not_interest(self):
        self.assertEqual(assessment('{"evidence":"I might consider it","progress":"engagement","success":false}','I might consider it')['success'],False)
        with self.assertRaises(ValueError):assessment('{"evidence":"yes","progress":"accepted","success":true}','Maybe later')
    def test_evidence_choices_preserve_actual_punctuation_and_long_replies(self):
        reply='I’m not sure. Maybe another time? '+('This is still undecided; '*30)
        options=goal_schema(reply)['properties']['evidence']['enum']
        self.assertTrue(all(not x or x in reply for x in options))
        self.assertTrue(all(len(x)<=240 for x in options))
        self.assertIn('Maybe another time?',options)
        self.assertNotIn('Maybe another time？',options)
    def test_swapped_positions(self):
        self.assertEqual(order_credit('A','B'),1);self.assertEqual(order_credit('B','A'),0)
        self.assertEqual(order_credit('A','A'),.5);self.assertEqual(order_credit('Tie','Tie'),.5)
    def test_epoch_curriculum_and_control(self):
        self.assertEqual([budget_for(s,256,'pmm') for s in [0,85,86,170,171,255]],[512,512,256,256,0,0])
        self.assertTrue(all(budget_for(s,256,'sft_grpo')==512 for s in range(256)))
    def test_generic_reward_ignores_reply_quality(self):
        a={'analysis':{'belief':'b','desire':'d','concern':'c'},'predicted_reply':'yes'}
        b={**a,'predicted_reply':'No, absolutely not.'}
        self.assertEqual(format_reward(json.dumps(a),512),format_reward(json.dumps(b),512))
    def test_prefix_analysis_never_uses_future_reply(self):
        source={'id':'not_unique','scenario':self.p['scenario'],'dialog':{'s1':[
            {'role':'persuader','response':'Please try.'},{'role':'persuadee','response':'FUTURE_ONE'},
            {'role':'persuader','response':'How about today?'},{'role':'persuadee','response':'FUTURE_TWO'}]}}
        rows=transitions(source,'dp_x')
        self.assertNotIn('FUTURE_ONE',json.dumps(rows[0]['reference_analysis']))
        self.assertNotIn('FUTURE_TWO',json.dumps(rows[1]['reference_analysis']))
        self.assertEqual(rows[1]['observed_reply'],'FUTURE_TWO')

if __name__=='__main__':unittest.main()
