"""Two calls per turn. Only the spoken reply enters the public conversation."""
from common.ctom import direct


class CoT:
    name = 'CoT'
    model = direct.CFG['persuader']

    def reply(self, engine, batch, turn, seed):
        tasks = [direct.prompt(row, 'persuader', turn) for row in batch]
        plans = [p.rsplit('Output requirements:', 1)[0] +
                 "\nLet's think step by step. Plan the next utterance using only "
                 "the information given. Do not draft the reply." for p in tasks]
        notes = engine.complete(plans, seed + 500000)
        prompts = [direct.prompt(row, 'persuader', turn, preparation=note)
                   for row, note in zip(batch, notes, strict=True)]
        replies = engine.speak(prompts, 'persuader', seed)
        for item, note in zip(replies, notes, strict=True):
            item['trace'] = dict(turn=turn, rationale=note)
        return replies

    @staticmethod
    def save_review(folder, rows):
        """Derived reader view. Neither the simulator nor the judge loads it."""
        review = []
        for row in rows:
            turns = []
            for t, (trace, sender, receiver) in enumerate(zip(
                    row['trace'], row['dialogue'][::2], row['dialogue'][1::2], strict=True), 1):
                if trace.get('turn', t) != t or not trace['rationale'].strip():
                    raise ValueError(f"Missing or misaligned CoT plan {row['id']} turn {t}")
                turns.append(dict(turn=t, persuader_cot=trace['rationale'],
                                  persuader=sender.removeprefix('persuader: '),
                                  persuadee=receiver.removeprefix('persuadee: ')))
            if len(turns) != direct.CFG['rounds']:
                raise ValueError(row['id'])
            review.append(dict(id=row['id'], turns=turns))
        direct.write(folder / 'persuader_cot.json', review)
