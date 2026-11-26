"""Replay the frozen response parsers, edit predicates and governance scores offline."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'evidence/responses'
def read_json(path):return json.loads(path.read_bytes())
def rows(path):
    with path.open(encoding='utf8') as f:
        for line in f:yield json.loads(line)
def sha(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def require(ok,detail):
    if not ok:raise ValueError(detail)
def load_wrappers():
    path=ROOT/'experiment_code/scripts/roadmapbench_tier1_matched_v3_v4_runner.py'
    spec=importlib.util.spec_from_file_location('study_handoff',path)
    wrapper=importlib.util.module_from_spec(spec);spec.loader.exec_module(wrapper)
    return wrapper,wrapper.runner
def task_folder(data,row):
    pool='roadmapbench_random30_extension_seeded_20260710' if row['pool']=='deepseek_extension' else 'roadmapbench_30_clean'
    return data/pool/row['task_id']
def verify_bodies():
    bodies={}
    for shard in sorted(DATA.glob('content-*.jsonl')):
        for obj in rows(shard):
            key=obj['sha256'];text=obj['text']
            require(key==sha(text) and key not in bodies,'Response checksum or uniqueness mismatch')
            bodies[key]=text
    return bodies
def compare(receipt,observed):
    return all(observed.get(k)==v for k,v in receipt.items())
def run(data,wrapper,runner,*,collect=None):
    bodies=verify_bodies()
    with (ROOT/'paper/data/row_level_master_original.csv').open(newline='') as f:
        master={r['row_id']:r for r in csv.DictReader(f)}
    ref={r['row_id']:r for r in rows(ROOT/'evidence/executions.jsonl')}
    settings={(r['stratum'],r['model']):r for r in read_json(ROOT/'evidence/conditions.json')}
    scopes=read_json(DATA/'edit_scopes.json')
    counts=Counter(); errors=[]; groups={};used=set();patch_differences=[]
    policy=set();plans={};stage2_count=0;summary_differences=Counter()
    def stage2(rid,task,cfg,event,payload):
        with tempfile.TemporaryDirectory(prefix='stage-contract-') as tmp:
            path=Path(tmp)
            if payload is not None:(path/'candidate_edit.json').write_text(json.dumps(payload))
            observed=wrapper.validate_stage2_edit_against_stage_state(path,plans[rid],task,cfg['staged_v4_profile'])
        return compare(event['stage2_contract'],observed)
    for event in rows(DATA/'occurrences.jsonl'):
        row=master[event['row_id']];rid=row['row_id'];pos=event['position']
        ident=(rid,pos)
        require(ident not in policy,'Repeated slot');policy.add(ident)
        groups.setdefault(rid,{})[pos]=event
        counts[pos+':'+event['status']]+=1
        k=event['body_sha256']
        if pos=='selected':
            require(k==ref[rid]['archived_artifacts']['raw_response_sha256'],'Selected historical hash mismatch')
        cfg=settings[row['pool'],row['model']]
        if k is None:
            if data is not None and event.get('stage2_contract') is not None:
                stage2_count+=1
                if not stage2(rid,row['task_id'],cfg,event,None):errors.append((rid,pos,'stage2 without response'))
            require(event['status'] in ('stage1_plan_failed_no_final_call','provider_error_no_body'),'Unclassified missing body')
            continue
        require(k in bodies and event['status']=='returned','Missing referenced text')
        used.add(k); raw=bodies[k]
        if data is None:continue
        task=task_folder(data,row)
        cfg=settings[row['pool'],row['model']]
        if collect:collect(task)
        if pos=='stage1':
            plans[rid],actual=wrapper.parse_stage_state(raw,task,cfg['staged_v4_profile'],extension_rule=(row['pool']=='deepseek_extension'))
            if not compare(event['diagnostics'],actual):errors.append((rid,pos,'stage parser'))
        else:
            scope=scopes['row_scopes'][rid]
            allowed=set(scopes['scopes'][scope]) if scope is not None else None
            patch,actual,edit=runner.extract_candidate(raw,task,cfg['edit_format'],cfg.get('whole_file_max_files',3),cfg.get('search_replace_max_edits',6),cfg.get('file_op_max_files',8),cfg['state_contract'],cfg['patch_transport'],allowed)
            if not compare(event['diagnostics'],actual):
                errors.append((rid,pos,'extractor',[(key,str(v)[:80],str(actual.get(key))[:80]) for key,v in event['diagnostics'].items() if actual.get(key)!=v]))
            validation=runner.validate_patch(patch) if patch is not None else {}
            if not compare(event['patch_validation'],validation):errors.append((rid,pos,'patch policy'))
            applied=False
            if validation.get('ok'):
                # Git checks whether the patch fits the source. No edit is applied.
                proc=subprocess.run(['git','-C',str(task/'environment/repo'),'apply','--check','-'],input=patch.encode('utf8'),capture_output=True,env={**os.environ,'GIT_CEILING_DIRECTORIES':str((task/'environment').resolve()),'GIT_CONFIG_NOSYSTEM':'1','GIT_CONFIG_GLOBAL':os.devnull})
                applied=proc.returncode==0
                if not compare(event['patch_application'],{'patch_apply_check_ok':applied,'patch_apply_check_returncode':proc.returncode}):patch_differences.append({'row_id':rid,'position':pos,'recorded':event['patch_application']['patch_apply_check_returncode'],'replayed':proc.returncode})
            elif event['patch_application']:errors.append((rid,pos,'unexpected patch receipt'))
            score=runner.score_state_governance(edit,cfg['state_contract'],validation.get('files',[]),raw,patch or '',transport_valid=bool(validation.get('ok')),patch_applies=bool(event['patch_application'].get('patch_apply_check_ok')))
            if not compare(event['governance'],score):errors.append((rid,pos,'governance'))
            if pos=='selected' and event['patch_application']:
                recorded=event['patch_application']['patch_apply_check_ok']
                summary=row['patch_apply_check_ok']
                if summary=='':summary_differences['no_summary_value']+=1
                elif int(recorded)!=int(summary):summary_differences['different_boolean']+=1
            if event.get('stage2_contract') is not None:
                stage2_count+=1
                if not stage2(rid,row['task_id'],cfg,event,edit):errors.append((rid,pos,'stage2 contract'))
    require(set(bodies)==used,'Unreferenced body')
    require(set(groups)==set(master),'Missing execution rows')
    for rid,g in groups.items():
        current=g['selected']
        if current['body_sha256'] is not None:
            require(any(v['body_sha256']==current['body_sha256'] for p,v in g.items() if p.startswith('attempt_')),'Selected reply has no contributing attempt')
        if master[rid]['arm']=='staged_v4':require('stage1' in g,'Missing planning stage')
    return {'executions':len(groups),'unique_response_texts':len(bodies),'slots':dict(counts),'score_mismatches':len(errors),'stage2_contracts_compared':stage2_count,'selected_check_vs_summary':dict(summary_differences),'source_patch_check_differences':patch_differences},errors
def rebuild_scoring_context(temp):
    """Restore only the exact task files exercised by the saved edit operations."""
    context=ROOT/'evidence/scorer_inputs'
    tasks=read_json(context/'tasks.json')
    sources={}
    for shard in sorted(context.glob('source-*.jsonl')):
        for row in rows(shard):
            require(row['sha256']==sha(row['text']) and row['sha256'] not in sources,'Task source checksum')
            sources[row['sha256']]=row['text']
    used=set()
    for pool in ('roadmapbench_30_clean','roadmapbench_random30_extension_seeded_20260710'):
        # Disjoint clean and extension pools. The GLM stratum uses the clean tasks.
        prefix='deepseek_clean' if pool=='roadmapbench_30_clean' else 'deepseek_extension'
        roster=next(r['tasks'] for r in read_json(ROOT/'evidence/conditions.json') if r['stratum']==prefix)
        for task in roster:
            require(Path(task).name==task and task not in ('.','..'),'Unsafe task key')
            repo=temp/pool/task/'environment/repo'
            repo.mkdir(parents=True)
            spec=tasks[task]
            for rel in [*spec['directories'],*spec['files']]:
                require(rel and not Path(rel).is_absolute() and '..' not in Path(rel).parts and '.git' not in Path(rel).parts,'Unsafe task path')
                dest=repo/rel
                if rel in spec['directories']:
                    dest.mkdir(parents=True,exist_ok=True)
                else:
                    h=spec['files'][rel]
                    used.add(h)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(sources[h].encode('utf-8'))
    require(used==set(sources),'Unused task source material')
    return tasks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-data',type=Path,help='Root containing the two frozen RoadmapBench task pools')
    a=p.parse_args()
    sys.dont_write_bytecode=True
    wrapper,runner=load_wrappers()
    runner.editable_source_roots_for_task=lru_cache(maxsize=None)(runner.editable_source_roots_for_task)
    sys.dont_write_bytecode=True
    with tempfile.TemporaryDirectory(prefix='repair-inputs-') as folder:
        if a.task_data:
            data=a.task_data.resolve()
        else:
            data=Path(folder)
            tasks=rebuild_scoring_context(data)
            # The original parser obtains these directory names by enumerating
            # the entire project. The portable input preserves that namespace.
            runner.editable_source_roots_for_task=lambda task: tasks[task.name]['editable_roots']
        report,errors=run(data,wrapper,runner)
    differences=report.pop('source_patch_check_differences')
    reference=read_json(ROOT/'evidence/scorer_inputs/source_check_differences.json')
    require(differences==reference,'Fresh source patch-check differences changed')
    report['source_patch_disagreements_by_position']=dict(Counter(r['position'] for r in differences))
    if errors:raise SystemExit('Unexpected scientific differences: '+str(errors[:3]))
    print(json.dumps(report,sort_keys=True))
if __name__=='__main__':main()
