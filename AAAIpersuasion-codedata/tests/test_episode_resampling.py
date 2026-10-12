from evaluation.ledger import RequestLedger


class RecordingRunner:
    def __init__(self):
        self.seeds = []
        self.last_usage = {"input_tokens": 2, "output_tokens": 1}

    def generate(self, prompt, *, max_new_tokens, temperature=0.0, top_p=1.0, seed=None):
        self.seeds.append(seed)
        return "ok", 1


def call_with_resample(index):
    runner = RecordingRunner()
    ledger = RequestLedger({"role": runner}, "episode", "scenario", 0,
                          episode_resample_index=index)
    ledger.call("role", "prompt", "request", max_tokens=4, temperature=0.7,
                seed_key="same-request")
    return runner.seeds[0]


def test_first_attempt_keeps_original_seed_and_resamples_change_it():
    assert call_with_resample(0) == call_with_resample(0)
    assert call_with_resample(0) != call_with_resample(1)
    assert call_with_resample(1) != call_with_resample(2)
