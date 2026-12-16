#!/usr/bin/env python3
"""Retrieve original-plan paired wet/dry public data with publisher checksums.

Excludes demographic/questionnaire data, uses a fixed105-file scientific list,
and never stores data in the Git worktree or home filesystem.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
from urllib.request import urlopen


def fetch(record,root):
    target=root/record['name'];expected=record['computed_md5']
    def valid(path):
        return path.exists() and path.stat().st_size==record['size'] and hashlib.md5(path.read_bytes()).hexdigest()==expected
    if valid(target):return target.name
    temporary=target.with_suffix(target.suffix+'.part')
    for attempt in range(3):
        try:
            if shutil.disk_usage(root).free<80*1024**3:raise RuntimeError('SSD3 free-space floor reached')
            with urlopen(record['download_url'],timeout=45) as response,temporary.open('wb') as output:
                shutil.copyfileobj(response,output,1024**2)
            if not valid(temporary):raise ValueError('Publisher MD5 or byte count mismatch')
            temporary.replace(target);return target.name
        except Exception:
            if attempt==2:raise
            time.sleep(2**attempt)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--catalog',type=Path,required=True);args=p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    article=json.loads(args.catalog.read_text())
    files=[f for f in article['files'] if re.fullmatch(r'S\d{3}\.mat',f['name']) or
           f['name'] in ['Impedance.mat','Readme.pdf','stimulation_information.pdf']]
    if len(files)!=105 or sum(f['size'] for f in files)>2e9:raise ValueError('Unexpected article manifest')
    (args.root/'source_catalog.json').write_text(json.dumps(article,indent=2)+'\n')
    done=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fetch,f,args.root) for f in files]
        for future in as_completed(futures):
            done.append(future.result())
            (args.root/'progress.json').write_text(json.dumps({'completed_files':len(done),'total':len(files),'last':done[-1],'time':time.time()},indent=2)+'\n')
            if len(done)%10==0:print('verified downloads',len(done),'/',len(files),flush=True)
    (args.root/'complete.json').write_text(json.dumps({'article':13560281,'version':article['version'],
        'verified_publisher_md5':True,'files':[{k:f[k] for k in ['name','size','computed_md5']} for f in files],
        'demographic_questionnaire_excluded':True,'time':time.time()},indent=2)+'\n')
    print('Downloaded and verified all paired wet/dry EEG and impedance files',flush=True)


if __name__=='__main__':main()
