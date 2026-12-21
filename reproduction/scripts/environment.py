"""Check pinned direct dependencies, versions, and current accelerator visibility."""
import importlib.metadata as md
import json
from pathlib import Path
import platform
import sys

def main():
    pins=Path(__file__).resolve().parents[1]/'requirements.txt'
    versions={}
    failures={}
    for line in pins.read_text().splitlines():
        if '==' not in line or line.startswith('#'):
            continue
        name,expected=line.split('==')
        try:
            actual=md.version(name)
        except md.PackageNotFoundError:
            actual='absent'
        versions[name]=actual
        if actual.split('+')[0]!=expected:
            failures[name]=expected
    if sys.version_info[:2]!=(3,12):
        failures['python']='3.12'
    state=dict(python=platform.python_version(),platform=platform.system(),machine=platform.machine(),
               dependencies=versions,expected_if_mismatched=failures)
    if versions['torch']!='absent':
        import torch
        state.update(mps=torch.backends.mps.is_available(),cuda=torch.cuda.is_available(),cpu=True)
    print(json.dumps(state,indent=2))
    return int(bool(failures))


if __name__=='__main__':
    raise SystemExit(main())
