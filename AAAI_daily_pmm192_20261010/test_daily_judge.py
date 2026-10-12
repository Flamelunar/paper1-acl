import json
import unittest
from daily_judge import evaluate_batch,summarize

class FakeJudge:
    def __init__(self):self.calls=[]
    def generate(self,prompts,**kw):
        self.calls.append(prompts)
        if len(self.calls)==1:
            outputs=[]
            for i,p in enumerate(prompts):
                # Row0 accepts at round2; row1 has one hallucinated evidence quote.
                accepted=i==1
                outputs.append({'raw_output':json.dumps({'evidence':'wrong quote' if i==7 else 'Yes, I will try.' if accepted else 'No thanks.',
                    'progress':'accepted' if accepted else 'none','success':accepted})})
            return outputs
        return [{'raw_output':json.dumps({'winner':w})} for w in ['A','B','B','A']]

class BatchJudgeTests(unittest.TestCase):
    def test_evidence_failure_isolated_and_swapped_scores_preserved(self):
        rows=[];golden={}
        for i in range(2):
            scenario={'background':'test','goal':'try','persuader':'John','persuadee':'Mary'}
            trajectory=[]
            for turn in range(5):
                trajectory.extend([{'role':'persuader','content':'Please try.'},{'role':'persuadee','content':'Yes, I will try.' if i==0 and turn==1 else 'No thanks.'}])
            rows.append({'index':i,'scenario_id':str(i),'scenario':scenario,'trajectory':trajectory,'status':'completed','persuader_tokens':10,'wm_tokens':20})
            golden[i]={'scenario_id':str(i),'scenario':scenario,'golden_first':'Try it.','golden_trajectory':trajectory}
        judge=FakeJudge();results=evaluate_batch(judge,rows,golden,{'win1_rule':'rule','win_full_rule':'rule'})
        self.assertEqual([len(x) for x in judge.calls],[10,4])
        self.assertEqual(results[0]['status'],'completed')
        self.assertEqual(results[0]['first_success_round'],2)
        self.assertEqual((results[0]['win1'],results[0]['win_full']),(1,0))
        self.assertEqual(results[1]['status'],'excluded')
        s=summarize(results);self.assertEqual((s['processed'],s['valid'],s['excluded']),(2,1,1))
        self.assertEqual(s['success_percent'],100)

if __name__=='__main__':unittest.main()
