"""Recipient forecasts for v4 only. Public evidence in, one state and reply out."""
from protocol import RUBRIC, TAIL, context, enc, labels, chat

PROMPT_ID = 'stance-transition-v1'
EVIDENCE = (
    "Never infer stance from the turn number, transcript length, repetition or simulation depth. "
    "Early agreement and late refusal are both possible. "
    "Infer the prior stance and unresolved concerns from the recipient's words, "
    "or their likely beliefs and goals from the background if there is no reply. "
    "Judge what this exact candidate changes for this recipient. "
    "A resolved concern can raise willingness, pressure or a poor fit can lower it, "
    "and without new evidence the stance can persist. "
    "Treat simulated_only as hypothetical and keep its effects within that branch. "
    "Do not invent facts or future turns."
)


def instruction(x, budget=0):
    if budget == 0:
        task = 'Omit analysis. Begin with State.'
        layout = TAIL
    elif budget == 64:
        if not x['history']:
            task = ('Predict one likely current belief and desire. Prefer a reason for keeping the '
                    'current choice if evident, otherwise use a concern or goal about the proposed option. '
                    'Use at most 64 tokens for these two lines.')
            layout = 'Belief: ...\nDesire: ...\n' + TAIL
        else:
            task = ('Infer the 0-4 stance of the last observed recipient reply. Predict the main '
                    'remaining concern, condition or need the recipient will voice in the NEXT reply '
                    'in at most 12 words, or none if no issue is expressed. '
                    'Use at most 64 tokens for these two lines.')
            layout = 'Previous: <digit>\nConcern: <short phrase or none>\n' + TAIL
    else:
        raise ValueError('Unsupported v4 budget')
    return (RUBRIC + '\nForecast the NEXT response to the exact candidate. Do not help the speaker win. '
            + EVIDENCE + ' ' + task + ' Output exactly these lines:\n' + layout + '\nInput: ' + context(x))


def state_logits(model, tok, x):
    import torch
    ids = chat(tok, instruction(x)) + enc(tok, 'State: ')
    seq = torch.tensor([ids], device=model.device)
    return model(input_ids=seq, use_cache=False, logits_to_keep=1).logits[0, -1, labels(tok)].float()
