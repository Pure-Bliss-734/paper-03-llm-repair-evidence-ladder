"""Render each historical task/arm initial prompt from separately obtained task sources."""
import argparse
import csv
import json
import sys
from collections import Counter
import hashlib
from functools import lru_cache
from pathlib import Path
from score_responses import ROOT, DATA, load_wrappers, task_folder, read_json, sha, require, verify_bodies, rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-data',type=Path,required=True)
    args=parser.parse_args()
    sys.dont_write_bytecode=True
    wrapper,runner=load_wrappers()
    runner.editable_source_roots_for_task=lru_cache(maxsize=None)(runner.editable_source_roots_for_task)
    call_inputs=read_json(DATA/'call_inputs.json')
    bodies=verify_bodies()
    slots={}
    for e in rows(DATA/'occurrences.jsonl'):
        slots.setdefault(e['row_id'],{})[e['position']]=e
    stage_cache={}
    calls_checked=Counter();call_differences=[]
    wrapper.render_profiled_repair_prompt=lru_cache(maxsize=16)(wrapper.render_profiled_repair_prompt)
    config={(v['stratum'],v['model']):v for v in read_json(ROOT/'evidence/conditions.json')}
    targets=read_json(DATA/'initial_prompt_hashes.json')
    info={v['task_id']:v for v in read_json(ROOT/'third_party/task_materials.json')}
    frozen=read_json(ROOT/'evidence/protocols.json')['main_matrix']['frozen_sampling_and_runtime']
    cache={};differences={};matched=Counter()
    with (ROOT/'paper/data/row_level_master_original.csv').open(newline='') as f:records=list(csv.DictReader(f))
    for row in records:
        c={**frozen,**config[row['pool'],row['model']]}
        key=(row['task_id'],row['arm'],row['pool'],row['model'])
        if key not in cache:
            task=task_folder(args.task_data,row)
            require(hashlib.sha256((task/'instruction.md').read_bytes()).hexdigest()==info[row['task_id']]['instruction_sha256'],'Different task instructions')
            require(hashlib.sha256((task/'task.toml').read_bytes()).hexdigest()==info[row['task_id']]['task_spec_sha256'],'Different task definition')
            profile=c['staged_v4_profile']
            if row['arm']=='staged_v4':
                text,_=wrapper.render_stage1_prompt(task,c['methods'][0],c['budget'],c['max_context_chars'],c['context_mode'],profile,c.get('qwen_contract_profile','none'))
            else:
                text,_=wrapper.render_recorded_repair_prompt(task,c['methods'][0],c['budget'],c['max_context_chars'],c['edit_format'],c.get('whole_file_max_files',3),c.get('search_replace_max_edits',6),c.get('file_op_max_files',8),c['context_mode'],c['state_contract'],c['patch_transport'],profile,c.get('qwen_contract_profile','none'),'profiled' if row['pool']=='glm_supplementary' else 'base')
                # The single-shot runner reopens its prompt as UTF-8 text before sending.
                text=text.replace('\r\n','\n').replace('\r','\n')
            cache[key]=text
        rid=row['row_id']
        text=cache[key];task=task_folder(args.task_data,row)
        if sha(text)!=targets[rid]:
            differences[rid]=sha(text)
        else:matched[row['pool']]+=1
        generated={}
        expected=call_inputs[rid]
        if 'stage1' in expected:generated['stage1']=text
        if 'attempt_0' in expected:
            if row['arm']=='staged_v4':
                plan_hash=slots[rid]['stage1']['body_sha256']
                stage_key=(*key,plan_hash)
                if stage_key not in stage_cache:
                    state,_=wrapper.parse_stage_state(bodies[plan_hash],task,c['staged_v4_profile'],extension_rule=(row['pool']=='deepseek_extension'))
                    require(state is not None,'Missing valid historical plan for stage two')
                    second,_=wrapper.render_stage2_prompt(task,c['methods'][0],c['budget'],c['max_context_chars'],c['context_mode'],state,c['edit_format'],c.get('whole_file_max_files',3),c.get('search_replace_max_edits',6),wrapper.stage1_max_edit_targets_for_task(task.name,c['staged_v4_profile']),c['staged_v4_profile'],c.get('qwen_contract_profile','none'),legacy_stage2=(row['pool']!='glm_supplementary'))
                    stage_cache[stage_key]=second.replace('\r\n','\n').replace('\r','\n')
                text=stage_cache[stage_key]
            generated['attempt_0']=text
        if 'attempt_1' in expected:
            generated['attempt_1']=runner.render_repair_prompt(text,c['edit_format'],expected['attempt_1']['feedback'],c['state_contract'],c['patch_transport'])
        require(set(generated)==set(expected),'Call schedule mismatch')
        for pos,prompt in generated.items():
            if sha(prompt)!=expected[pos]['sha256']:call_differences.append((rid,pos))
            else:calls_checked[pos]+=1
    print(json.dumps({'executions':len(records),'task_model_arm_conditions':len(cache),'matches':dict(matched),'differences':differences,'verified_prompts_by_position':dict(calls_checked),'call_differences':call_differences},sort_keys=True))
    if differences or call_differences:raise SystemExit(1)
if __name__=='__main__':main()
