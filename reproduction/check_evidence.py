"""Recompute the row-to-cell evidence supporting the repair study."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'paper/data'
EVIDENCE = ROOT / 'evidence'

def table(name):
    with (DATA / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))

def records(name):
    with (EVIDENCE / name).open() as f:
        return [json.loads(line) for line in f]

def require(ok, label):
    if not ok:
        raise ValueError(label)

def keyed(rows, key):
    d = {r[key]:r for r in rows}
    require(len(d)==len(rows), 'Duplicate key ' + key)
    return d

def main():
    master = keyed(table('row_level_master_original'),'row_id')
    claims = keyed(table('row_level_claim_view'),'canonical_row_id')
    executions = keyed(records('executions.jsonl'),'row_id')
    require(len(master)==2400 and set(master)==set(claims)==set(executions),'Execution correspondence')
    cells = defaultdict(list)
    coverage = defaultdict(Counter)
    xlabels = Counter()
    history = Counter()
    contradictions = set()
    for key, record in executions.items():
        row, claim = master[key], claims[key]
        digest = record.pop('distributed_row_sha256')
        encoded = json.dumps(record,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
        require(hashlib.sha256(encoded).hexdigest()==digest, 'Evidence checksum ' + key)
        history[row['pool']] += int(record['historical_ledger_sha256'] != record['historically_referenced_ledger_sha256'])
        observed = record['observed']
        for field,value in observed.items():
            if field in row and row[field] in ('0','1') and value is not None:
                require(int(value)==int(row[field]),'Raw endpoint '+key+' '+field)
        action=int(all(row[k]=='1' for k in ('action_governance_success','deterministic_edit_apply_success','patch_apply_check_ok')))
        require(action==int(claim['action_harmonized']) and int(row['answer_success']=='1')==int(claim['verifier_pass']),'Outcome mapping '+key)
        require(row['pool']==claim['stratum'] and row['task_id']==claim['task_id'] and row['arm']==claim['protocol_arm'],'Row identity '+key)
        if action!=int(claim['action_raw']):
            contradictions.add((claim['cell_id'],claim['repetition_index']))
        hashes=record['archived_artifacts']
        for k,v in hashes.items():
            if v is not None:
                require(len(v)==64 and all(c in '0123456789abcdef' for c in v),'Digest format '+key)
                coverage[row['pool']][k]+=1
        cells[claim['cell_id']].append(claim)
        xlabels[(row['pool'],str(action),claim['verifier_pass'])]+=1
    require(len(cells)==300 and set(keyed(table('cell_manifest'),'cell_id'))==set(cells),'Cell manifest')
    for group in cells.values():
        group.sort(key=lambda r:int(r['repetition_index']))
        require([int(r['repetition_index']) for r in group]==list(range(8)),'Repeat schedule')
    require(contradictions=={(r['cell_id'],r['repetition_id']) for r in table('glm_12_contradictions')} and len(contradictions)==12,'Raw-to-harmonized contradictions')
    for r in table('action_pass_crosstab_by_stratum'):
        require(xlabels[(r['stratum'],r['action_harmonized'],r['verifier_pass'])]==int(r['count']),'Criterion table')
    for r in table('repeated_opportunity_k1_k8'):
        selected=[g for g in cells.values() if g[0]['stratum']==r['stratum']]
        outcomes=[]
        k=int(r['k'])
        for group in selected:
            bits=[int(row[r['metric']]) for row in group]
            if r['method']=='ORDERED_PREFIX':
                outcomes.append(max(bits[:k]))
            elif r['method']=='SUBSET_AVERAGED_WITHOUT_REPLACEMENT':
                outcomes.append(1-math.comb(8-sum(bits),k)/math.comb(8,k))
            else:
                raise ValueError('Unknown opportunity method')
        require(len(outcomes)==int(r['cell_count']) and math.isclose(sum(outcomes)/len(outcomes),float(r['discovery_rate']),abs_tol=1e-12),'Opportunity table')
    field_pairs={'state_contract_valid':'state_contract_valid','deterministic_edit_apply':'deterministic_edit_apply_success','action_raw':'action_governance_success','action_harmonized':'action_governance_harmonized','answer_success':'answer_success','reliable_composite':'reliable_composite_success'}
    for rec in table('protocol_stratified_summary'):
        group=[x for x in master.values() if all(x[k]==rec[k] for k in ('pool','model','arm'))]
        require(len(group)==int(rec['rows']), 'Stratified count')
        for name,field in field_pairs.items():
            require(sum(x[field]=='1' for x in group)==int(rec[name]), 'Stratified '+name)
        require(sum(x['docker_verifier_entered']=='1' or x['docker_scored']=='1' for x in group)==int(rec['docker_or_verifier_entry']), 'Verifier entry')
    for r in table('provider_metadata_coverage'):
        for column,artifact in [('rows_with_request_hash','api_request_meta_sha256'),('rows_with_response_hash','raw_response_sha256'),('rows_with_prompt_hash','prompt_sha256'),('rows_with_result_row_hash','row_result_sha256')]:
            require(int(r[column])==coverage[r['stratum']][artifact], 'Provider coverage '+column)
    for r in table('run_windows_from_canonical_rows'):
        stamps=[c['timestamp_utc'] for c in claims.values() if c['stratum']==r['stratum']]
        require(min(stamps)==r['min_execution_timestamp_utc'] and max(stamps)==r['max_execution_timestamp_utc'],'Timestamp window')
    require(dict(history)=={'deepseek_clean':480,'deepseek_extension':480,'glm_supplementary':0},'Archived reference discrepancy')
    controls=table('endpoint_control_runs')
    require(len(controls)==33 and sum(int(r['verifier_entered']) for r in controls)==21,'Control population')
    reached=[r for r in controls if r['verifier_entered']=='1']
    require(all(r['expected_result']==r['observed_result'] and r['replay_disagreement']=='0' for r in reached),'Control outcomes')
    images=records('images.jsonl')
    require(len({r['task_id'] for r in images})==len(images)==60,'Image identities')
    scans=json.loads((EVIDENCE/'prompt_visibility.json').read_text())
    for scan in scans:
        require(len(scan['rows'])==scan['prompt_files_scanned'] and scan['failure_count']==0,'Prompt inspection')
    print(json.dumps({'executions':2400,'cells':300,'controls_reaching_verifier':21,'historical_replay_references_disagreeing_by_model_and_row':dict(history),'opportunity_curves':'matched'},sort_keys=True))

if __name__=='__main__':
    main()
