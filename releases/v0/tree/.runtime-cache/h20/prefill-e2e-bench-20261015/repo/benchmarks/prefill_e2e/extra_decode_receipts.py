"""Same strict cold validator, with the explicitly declared isolated source root."""
import importlib.util
from pathlib import Path

from benchmarks.prefill_e2e import stage7b_service

ROOT=Path(__file__).resolve().parents[3]/'prefill-extra-decode-20261021-v1'
VALIDATOR=stage7b_service.BASE/'async-ffn-finalize-e2e-v3/timing_receipts.py'


def validate_cold(rows,candidate):
    if candidate!='L2-4s':raise ValueError('this protocol only declares L2-4s cold treatment')
    spec=importlib.util.spec_from_file_location('_isolated_output_budget_cold',VALIDATOR)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.TREE=ROOT/candidate
    result=module.validate(rows,candidate)
    result['source_root']=str(module.TREE)
    result['unchanged_validator']=str(VALIDATOR)
    result['only_change']='expected source root is the declared isolated copy; same paths relative to package and exact file SHA checks'
    return result


spec=importlib.util.spec_from_file_location('_isolated_output_budget_stage_service',
    Path(stage7b_service.__file__))
private=importlib.util.module_from_spec(spec)
spec.loader.exec_module(private)
private.validate_cold=validate_cold
StageService=private.StageService
