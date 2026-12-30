"""Chapter 1 P2 only. Retry one empty utterance without observing its reward."""
import re

import torch

EMPTY_RETRIES = 2


def sender_action(tok, raw, stops):
    """Keep the original EOS handling and speaker-boundary rules."""
    end = next((i for i, token in enumerate(raw) if token in stops), None)
    ids = raw if end is None else raw[:end + 1]
    msg = tok.decode(ids, skip_special_tokens=True).strip()
    msg = re.sub(r'^persuader:\s*', '', msg, flags=re.I)
    msg = re.split(r'\b(?:persuader|persuadee)\s*:', msg, flags=re.I)[0].strip()
    return ids, msg


ROLE = 'persuader:'


def role_start(tok, stops):
    # No answer text is provided. A repeated label/EOS cannot be the first
    # body token in the observed Qwen tokenizations.
    header = tok.encode(ROLE, add_special_tokens=False)
    if tok.decode(header, skip_special_tokens=False) != ROLE:
        raise ValueError('Role header tokenization changed')
    blocked = set(stops) | set(tok.all_special_ids)
    for pad in ('', ' '):
        for label in ('persuadee:', 'persuader:', 'Persuadee:', 'Persuader:'):
            blocked.add(tok.encode(pad + label, add_special_tokens=False)[0])
    for space in (' ', '\n', '\t', '\r\n'):
        blocked.add(tok.encode(space, add_special_tokens=False)[0])
    return header, sorted(blocked)


def retry(trainer, tok, prefix, stops, turn, row):
    """Reproduce the original sampling policy and its step-250 continuation."""
    step = int(trainer.state.global_step) + 1
    base = int(trainer.args.seed)
    if not (1 <= step <= 500 and 1 <= turn <= 4 and 0 <= row < 8):
        raise ValueError('Unexpected GRPO step, turn or row for sender retry')
    if torch.cuda.device_count() > 1:
        raise RuntimeError('Sender retry requires a single visible GPU')
    devices = [0] if torch.cuda.is_available() else []
    for attempt in range(1, EMPTY_RETRIES + 1):
        seed = attempt * 1_000_000_000 + base * 1_000_000 + step * 100 + turn * 10 + row
        header, options = [], {}
        if step > 250 and attempt == EMPTY_RETRIES:
            header, blocked = role_start(tok, stops)
            budget = int(trainer.args.max_completion_length) - len(header)
            if budget < 1:
                raise ValueError('No room for sender body')
            options = dict(max_new_tokens=budget, begin_suppress_tokens=blocked)
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            generated, _ = trainer._generate_single_turn([prefix + header], None, options)
        (candidate,) = generated
        if len(header) + len(candidate) > trainer.args.max_completion_length:
            raise ValueError('Turn token limit exceeded')
        # Parse together so an echoed role or a wrong-role response is
        # rejected, never relabelled. Keep the exact generated IDs separately.
        ids, msg = sender_action(tok, header + candidate, stops)
        if msg:
            return ids, msg, len(header)
    raise ValueError(f'Empty sender action after {EMPTY_RETRIES} retries: step={step} turn={turn} row={row}')
