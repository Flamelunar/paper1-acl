import math
import statistics
import evaluate_cspe_v2 as full
from evaluate_cspe_v2 import d, probes, data, folders, Path, read

signature=['final-int8-full-end-true',d.CFG['persuadee'],*full.signature[1:]]
valid=[k for k in probes if k!='ctom-0131']

def gap(values):
    assert len(values)==8 and all(math.isfinite(v) and v<=0 for v in values)
    return statistics.mean(values[:4])-statistics.mean(values[4:])
