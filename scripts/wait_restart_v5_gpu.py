#!/usr/bin/env python3
"""Wait cooperatively for idle physical GPU5, then reserve it and signal readiness.

Never shares/kills another job. Waiting is bounded and does not allocate CUDA.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--wait-hours',type=float,default=2);args=p.parse_args()
    repo=Path(__file__).resolve().parents[1]
    helper=Path('/home/jm020827/.codex/skills/reserve-gpu-experiment/scripts/reserve_gpu.py')
    execution=args.root/'execution';execution.mkdir(parents=True,exist_ok=True)
    until=time.monotonic()+args.wait_hours*3600;reserved=False
    while time.monotonic()<until:
        if not reserved:
            inspect=[sys.executable,str(helper),'--gpu','5','--session','cfeg-restart-v5-gpu5-20261208',
                     '--workdir',str(repo),'--state-root',str(execution),'--ready',str(execution/'ready'),'--inspect']
            status=json.loads(subprocess.check_output(inspect,text=True))
            (execution/'waiting.json').write_text(json.dumps({'stage':'waiting_for_idle_gpu5',**status,'time':time.time()},indent=2)+'\n')
            if not status['other_pids'] and status['memory_mib']<=512 and status['utilization']<=5:
                command=[sys.executable,str(helper),'--gpu','5','--session','cfeg-restart-v5-gpu5-20261208',
                         '--workdir',str(repo),'--state-root',str(execution),'--prepare-hours','2',
                         '--job-hours','6','--ready',str(execution/'ready'),'--','bash',str(repo/'scripts/launch_restart_v5.sh')]
                result=subprocess.run(command,text=True,capture_output=True)
                print(result.stdout or result.stderr,flush=True)
                if result.returncode==0:reserved=True
        else:
            statuspath=execution/'status.json'
            status=json.loads(statuspath.read_text()) if statuspath.exists() else {}
            exists=subprocess.run(['tmux','has-session','-t','cfeg-restart-v5-gpu5-20261208'],capture_output=True).returncode==0
            if not exists and not status:
                # An independent same-account reservation may own the advisory
                # lock even while nvidia-smi briefly shows no compute process.
                reserved=False
                time.sleep(15)
                continue
            if status.get('state') not in [None,'holding_for_preparation','handoff','running']:
                raise RuntimeError(f'GPU hold ended: {status}')
            prepared=args.root/'prepared.json'
            if status.get('state')=='holding_for_preparation' and prepared.exists():
                data=json.loads(prepared.read_text())
                for path,expected in data['code_sha256'].items():
                    if hashlib.sha256((repo/path).read_bytes()).hexdigest()!=expected:
                        raise RuntimeError('Prepared code changed before GPU handoff')
                (execution/'ready').touch();print('Validated preparation; GPU5 handoff signalled',flush=True);return
        time.sleep(15)
    raise SystemExit('Idle-GPU wait expired without launching; no other process was changed')


if __name__=='__main__':main()
