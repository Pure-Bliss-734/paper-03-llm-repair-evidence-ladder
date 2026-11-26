"""Verify the distributed members and replay the row-level repair analysis."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    root=parser.parse_args().root.resolve()
    expected=json.loads((root/'checksums.json').read_text())
    found={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if set(expected)|{'checksums.json'} != found:
        raise ValueError('Member inventory mismatch')
    for name,digest in expected.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Content mismatch '+name)
    # The archive checker has already compared the manifest with the locally
    # installed reference before invoking this validator.
    result=subprocess.check_output([sys.executable,'-I',str(root/'check_evidence.py')],text=True)
    response_report=subprocess.check_output([sys.executable,'-I',str(root/'score_responses.py')],text=True)
    print(json.dumps({'PACKAGE_VALIDATION':'PASS','science':json.loads(result),'response_replay':json.loads(response_report)}))

if __name__=='__main__':
    main()
