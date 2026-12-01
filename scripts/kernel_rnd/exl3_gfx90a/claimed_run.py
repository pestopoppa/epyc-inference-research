#!/usr/bin/env python3
"""Owner-run or delegated standalone HIP verifier/observation launcher.

This launcher never enables a provider, grants a lease, reloads a serving process,
or steals a claim. Delegation requires an ACTIVE lease and qualified provider.
The inference roster owner may explicitly select its existing owner-run authority.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import time

HERE=Path(__file__).resolve().parent
class Refusal(RuntimeError): pass

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def preflight(root: Path, lease_id: str | None, holder: str, *,
              owner_run: bool = False, task_id: str | None = None) -> dict:
    import yaml
    config_path=root/'coordination/session-bus/config.yaml'
    config=yaml.safe_load(config_path.read_text())
    if not isinstance(config,dict):raise Refusal('invalid coordination configuration')
    gpu=(config.get('resource_claims') or {}).get('gpu') or {}
    if owner_run:
        if lease_id is not None:raise Refusal('owner-run must not claim a delegated lease')
        if holder!='inference' or not isinstance(task_id,str) or not task_id.strip():
            raise Refusal('owner-run requires holder inference and an explicit task ID')
        roster=config.get('roster')
        if not isinstance(roster,list):raise Refusal('owner-run requires the canonical inference roster')
        owners=[row for row in roster if isinstance(row,dict) and
                isinstance(row.get('resource_owner'),list) and 'gpu' in row['resource_owner']]
        named=[row for row in roster if isinstance(row,dict) and row.get('id')=='inference']
        if len(owners)!=1 or len(named)!=1 or owners[0]!=named[0]:
            raise Refusal('owner-run requires one unambiguous inference GPU owner')
        owner=owners[0]
        if (owner.get('role')!='inference-main' or owner.get('schedulable') is not True or
                not isinstance(owner.get('lanes'),list) or 'gpu' not in owner['lanes'] or
                owner.get('role_policy')!='agents/inference-main.md'):
            raise Refusal('inference roster is not eligible for owner-run GPU work')
        policy=(root/'agents/inference-main.md').resolve()
        if not policy.is_file():raise Refusal('inference owner role policy is missing')
        return {'mode':'inference_owner','holder':holder,'task_id':task_id,
                'campaign_id':f'owner:{holder}:{task_id}','lease':None,
                'physical_claim_provider':'autokernel.resource.device_claim.gpu_device_claim',
                'delegated_provider':gpu,'roster_owner':owner,
                'config':{'path':str(config_path.resolve()),'sha256':sha(config_path)},
                'role_policy':{'path':str(policy),'sha256':sha(policy)}}
    if not lease_id:raise Refusal('delegated run requires a resource lease ID')
    if task_id is not None:raise Refusal('task-id is only used with explicit owner-run mode')
    if not gpu.get('enabled') or not gpu.get('provider'):
        raise Refusal('resource_claims.gpu is disabled or provider=null; physical flock alone is insufficient authority')
    # Provider selection is owned by root governance. Do not guess compatibility.
    if gpu['provider'] not in {'autokernel-device-claim','gpu-device-claim'}:
        raise Refusal(f'provider {gpu["provider"]!r} has no qualified adapter in this launcher')
    sys.path.insert(0,str(root/'scripts/coordination'))
    import session_bus
    lease=session_bus.fold_resource_leases(root/'coordination/session-bus').get(lease_id,{})
    if lease.get('state')!='ACTIVE' or lease.get('holder')!=holder:
        raise Refusal('GPU resource lease must be ACTIVE and owned by the caller')
    if 'mi210_0' not in (lease.get('resources') or {}).get('gpu_devices',[]):
        raise Refusal('lease does not cover mi210_0')
    expires=lease.get('expires_ts')
    if not expires or datetime.fromisoformat(expires.replace('Z','+00:00'))<=datetime.now(timezone.utc):
        raise Refusal('lease expired or has no bounded expiry')
    return {'mode':'delegated','provider':gpu,'lease':lease,'campaign_id':lease_id}

def require_exclusive_kfd(sample: dict) -> None:
    if sample['kfd_pids'] is None:raise Refusal('KFD process census unavailable')
    if sample['kfd_pids']:raise Refusal('foreign KFD process present; no measured co-residency policy for this operator')

def residency_sample(pid: int) -> dict:
    proc=Path('/sys/class/kfd/kfd/proc')
    pids=sorted(p.name for p in proc.iterdir()) if proc.is_dir() else None
    vram={str(p):int(p.read_text()) for p in Path('/sys/class/drm').glob('card*/device/mem_info_vram_used')}
    return {'time':datetime.now(timezone.utc).isoformat(),'pid':pid,
            'pid_alive':Path(f'/proc/{pid}').exists(),'kfd_pids':pids,'vram_used_bytes':vram}

def poll_kfd_pid_exit(pid: int, *, timeout_s: float = 1.0,
                      poll_interval_s: float = 0.02) -> tuple[list[dict], bool]:
    """Wait for KFD bookkeeping to drop a reaped child, bounded by monotonic time.

    `/proc/<pid>` can already be absent while KFD still reports the PID briefly.
    Preserve every teardown sample; unknown KFD census is not treated as empty.
    """
    deadline=time.monotonic()+timeout_s
    samples=[]
    while True:
        sample=residency_sample(pid)
        samples.append(sample)
        pids=sample.get('kfd_pids')
        if pids is not None and str(pid) not in pids:
            return samples,True
        remaining=deadline-time.monotonic()
        if remaining<=0:
            return samples,False
        time.sleep(min(poll_interval_s,remaining))

def seal_verifier(e,out,binary,build,receipt,rows,returncode,reads,fixture):
    def identity(name,content):return {'id':name,'sha256':hashlib.sha256(content).hexdigest()}
    proposition='The claimed standalone gfx90a harness passed its declared operator assertions'
    fields=dict(schema=e.VERIFIER,run_id=out.name,date=datetime.now(timezone.utc).isoformat(),category='CANDIDATE',
        protocol_id='',protocol_eligible=False,arm='standalone_gfx90a',comparator='portable_fp32_oracle',
        backend='gfx90a_rocm62',fixture=fixture,path='standalone_operators',decided_proposition=proposition,
        claim=proposition,verdict='pass' if returncode==0 else 'fail',
        checker={'id':'exl3_gfx90a_harness/v1','path':str(binary),'sha256':sha(binary)},
        fixture_sha256=reads[0]['sha256'],read_set=reads,read_set_sha256=e.digest(reads),
        identities={
            'model':identity('standalone_no_model_inference',fixture.encode()),
            'artifact':identity(fixture,e.canonical(reads)),
            'source':identity('exl3_gfx90a',e.canonical(build['source_sha256'])),
            'binary':{'id':str(binary),'sha256':sha(binary)},
            'library':identity('HIP_and_host_dependencies',(out/'libraries.txt').read_bytes()),
            'toolchain':identity('rocm62',build['compiler'].encode()),
            'hardware':identity('gfx90a',e.canonical(rows[:1])),
            'residency':identity('in_window_kfd_vram',(out/'residency.json').read_bytes())})
    row=e.write(out/'native',fields);e.project(row)
    return row

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,default=Path('/workspace'))
    p.add_argument('--contract-root',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    authority_mode=p.add_mutually_exclusive_group(required=True)
    authority_mode.add_argument('--lease-id',help='ACTIVE delegated resource lease')
    authority_mode.add_argument('--owner-run',action='store_true',help='Existing inference roster owner authority; no delegated lease')
    p.add_argument('--holder',required=True)
    p.add_argument('--task-id',help='Required task identity for owner-run mode')
    p.add_argument('--preflight-only',action='store_true',help='Check authority only; acquire no claim and launch no GPU work')
    p.add_argument('--microbench',action='store_true')
    p.add_argument('--fixture',type=Path,help='Canonical manifest.json; transport derived and verified before GPU allocation')
    p.add_argument('--safetensors-fixture',nargs=4,metavar=('PATH','N_HW','CB','WIN'),help='Standalone 128x128 MIT safetensors fixture')
    a=p.parse_args()
    if sum(bool(x) for x in (a.fixture,a.microbench,a.safetensors_fixture))>1:
        raise Refusal('fixture correctness, safetensors fixture, and microbench modes are separate')
    authority=preflight(a.root,a.lease_id,a.holder,owner_run=a.owner_run,task_id=a.task_id)
    if a.preflight_only:print(json.dumps(authority));return
    sys.path.insert(0,str(a.contract_root.resolve()))
    from scripts.kernel_rnd.exl3 import evidence as e
    from scripts.kernel_rnd.autokernel.resource.device_claim import gpu_device_claim,ClaimJournal
    build=json.loads((a.build/'build.json').read_text());binary=(a.build/'test_runtime').resolve()
    if sha(binary)!=build['artifact_sha256']['test_runtime']:raise Refusal('binary digest differs from recorded build')
    for name,digest in build['source_sha256'].items():
        if sha(HERE/name)!=digest:raise Refusal(f'source drift since build: {name}')
    out=a.output.resolve()
    if not str(out).startswith('/mnt/raid0/'):raise Refusal('run artifacts must live under /mnt/raid0')
    out.mkdir(parents=True,exist_ok=False)
    (out/'authority.json').write_text(json.dumps(authority,sort_keys=True))
    (out/'build.json').write_text(json.dumps(build,sort_keys=True))
    snapshot=out/'snapshot';snapshot.mkdir()
    shutil.copy2(binary,snapshot/'test_runtime');binary=snapshot/'test_runtime'
    for name in build['source_sha256']:shutil.copy2(HERE/name,snapshot/name)
    command=[str(binary)];read_paths=[snapshot/'test_runtime.hip',snapshot/'kernels.hip',snapshot/'contract.hpp',out/'build.json',out/'authority.json']
    fixture='synthetic_k1_k8_mixed_routing'
    if a.fixture:
        from fixtures import export
        transport=out/'fixture.bin';record=export(a.fixture,transport)
        fixture=record['canonical_artifact_sha256']
        # Reopen all transport and canonical bytes at the actual launch boundary.
        for entry in [record['manifest'],record['fixture'],record['transport'],*record['tensor_reads'],*record['provenance_reads']]:
            if sha(entry['path'])!=entry['sha256']:raise Refusal('fixture bytes drifted before launch')
            read_paths.append(Path(entry['path']))
        command+=['--fixture',str(transport),fixture,str(out/'operator-output')]
    elif a.safetensors_fixture:
        sf_path,n_hw,cb,win=a.safetensors_fixture
        sf_resolved=Path(sf_path).resolve()
        if not sf_resolved.is_file():raise Refusal(f'missing safetensors fixture: {sf_resolved}')
        fixture=sf_resolved.name
        read_paths.append(sf_resolved)
        command+=['--safetensors-fixture',str(sf_resolved),n_hw,cb,win]
    elif a.microbench:command+=['--microbench']
    # Read dependencies under the same deliberately isolated runtime search path.
    env=dict(os.environ,LD_LIBRARY_PATH='/opt/rocm/lib:/opt/rocm/lib64',HIP_VISIBLE_DEVICES='0',ROCR_VISIBLE_DEVICES='0')
    (out/'libraries.txt').write_bytes(subprocess.check_output(['ldd',str(binary)],env=env))
    samples=[]
    with gpu_device_claim('mi210_0',purpose='EXL3 standalone operator validation',campaign_id=authority['campaign_id'],
                          holder_label=a.holder,journal=ClaimJournal(out/'claim-journal.jsonl'),timeout_s=0) as claim:
        receipt=asdict(claim.receipt());(out/'physical-claim.json').write_text(json.dumps(receipt,sort_keys=True))
        if not claim.held:raise Refusal('physical claim did not remain held')
        renewed=preflight(a.root,a.lease_id,a.holder,owner_run=a.owner_run,task_id=a.task_id)
        if renewed!=authority:raise Refusal('authority changed before GPU launch')
        # Conservative co-residency: no foreign KFD process may share a verifier.
        before=residency_sample(os.getpid())
        require_exclusive_kfd(before)
        env['EXL3_PHYSICAL_CLAIM_FD']=str(claim._fd)
        with (out/'stdout.jsonl').open('w') as stdout,(out/'stderr.txt').open('w') as stderr:
            proc=subprocess.Popen(command,stdout=stdout,stderr=stderr,env=env,pass_fds=(claim._fd,))
            started=datetime.now(timezone.utc).isoformat()
            while proc.poll() is None:
                samples.append(residency_sample(proc.pid));time.sleep(0.02)
            code=proc.wait()
            ended=datetime.now(timezone.utc).isoformat()
        if claim.revocation():claim.acknowledge_revocation()
    teardown,teardown_pid_absent=poll_kfd_pid_exit(proc.pid)
    if not teardown_pid_absent:code=code or 2
    residency={'started':started,'ended':ended,'samples':samples,'teardown_samples':teardown,
               'teardown_pid_absent':teardown_pid_absent,'physical_claim':receipt}
    (out/'residency.json').write_text(json.dumps(residency,sort_keys=True))
    rows=[json.loads(line) for line in (out/'stdout.jsonl').read_text().splitlines() if line.strip().startswith('{')]
    in_window=any(str(proc.pid) in (s['kfd_pids'] or []) and any(v>0 for v in s['vram_used_bytes'].values()) for s in samples)
    if not in_window:code=code or 2
    read_paths += [out/'stdout.jsonl',out/'stderr.txt',out/'residency.json',out/'physical-claim.json']
    reads=[{'path':str(path.resolve()),'sha256':sha(path)} for path in dict.fromkeys(read_paths)]
    row=seal_verifier(e,out,binary,build,receipt,rows,code,reads,fixture)
    split_verifiers={}
    if a.fixture:
        from oracle_envelope import seal_split_propositions
        base_fields={key:row[key] for key in ('schema','run_id','date','category','protocol_id','protocol_eligible','arm','comparator','backend','checker','fixture_sha256','read_set','read_set_sha256','identities')}
        stderr_text=(out/'stderr.txt').read_text().strip()
        mfma_reason=stderr_text or (f'returncode={code}' if code else None)
        split_rows=seal_split_propositions(
            e,out,base_fields,a.fixture,
            gemv_output_path=out/'operator-output.gemv.f32',
            mfma_output_path=out/'operator-output.mfma.f32',
            mfma_failed_reason=mfma_reason,
            contract_root=a.contract_root,
        )
        split_verifiers={prop:srow['row_id'] for prop,srow in split_rows.items()}
    measurement_ids=[]
    if a.microbench and code==0:
        for record in rows:
            if record.get('proposition')!='routing_microbenchmark':continue
            arm='/'.join([record['policy'],record['routing'],record['compute'],record['reduction']])
            fields={key:row[key] for key in ('run_id','date','category','protocol_id','protocol_eligible','comparator','backend','identities')}
            # The artifact identity binds this row's route histogram and raw timing vector.
            fields['identities']=dict(fields['identities'])
            fields['identities']['artifact']={'id':'routing_histogram_and_vector','sha256':e.digest(record)}
            raw=record['raw_vector']
            fields.update(schema=e.MEASUREMENT,arm=arm,operator=record['compute'],
                shape=[record['tokens'],record['topk'],record['inputs'],record['outputs']],metric='operator_latency',
                value=sum(raw)/len(raw),unit='ms',metric_direction='lower_better',repetitions=len(raw),
                reps_basis='7 device-event intervals, each 20 complete operator calls; route histogram bound to artifact identity',
                raw_vector=raw,aggregation='arithmetic_mean',
                claim='Observed standalone operator latency for '+arm+' under the recorded route histogram')
            measured=e.write(out/'native',fields);e.project(measured);measurement_ids.append(measured['row_id'])
    print(json.dumps({'returncode':code,'verifier':row['row_id'],'split_verifiers':split_verifiers,'in_window_residency':in_window,'output':str(out),'measurements':measurement_ids}))
    raise SystemExit(code)

if __name__=='__main__':
    try:main()
    except Refusal as exc:
        print(json.dumps({'status':'refused','reason':str(exc)}),file=sys.stderr);raise SystemExit(2)
