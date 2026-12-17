"""Rebuild the frozen evaluation or the full study in an isolated directory."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from download_data import ROOT, TARGET, install


def run(mode, output):
    if not __debug__:
        raise RuntimeError('Run without -O so all validation checks are enabled.')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} already contains files. Choose another --output.')
    install()
    results = output/'results'
    results.mkdir(parents=True,exist_ok=True)
    reference = ROOT/'results'
    env = dict(os.environ, XG_RUN_DIR=str(output), MPLCONFIGDIR=str(output/'.mplconfig'))
    env.setdefault('XDG_CACHE_HOME', str(output/'.cache'))
    data = TARGET/'data'
    features = output/'data/derived/shot-features-v1.csv.gz'

    def step(name,*args,report=None):
        print(f'Running {name}', *args, flush=True)
        command = [sys.executable,'-B',str(ROOT/'scripts'/f'{name}.py'),*map(str,args)]
        job = subprocess.run(command,env=env,check=True,cwd=ROOT,
                             stdout=subprocess.PIPE if report else None)
        if report:
            json.loads(job.stdout)
            (results/report).write_bytes(job.stdout)

    def copy(name):
        shutil.copyfile(reference/name,results/name)

    if mode=='full':
        step('audit_shot_context',data,report='shot-context-audit.json')
        step('audit_visible_shot_context',data,report='visible-shot-context-audit.json')
    else:
        copy('shot-context-audit.json')
    step('prepare_shot_data',data,features,results)
    step('validate_shot_data',data,features,results,report='shot-feature-validation.json')
    assert (results/'match-split.csv').read_text()==(reference/'match-split.csv').read_text()
    assert json.loads((results/'shot-feature-validation.json').read_text())['shots']==107918
    if mode=='prepare':
        print('Validated shot table and reference match assignments.')
        return
    if mode=='full':
        for flags in [[],['--detailed'],['--random'],['--combined']]:
            step('train_development',*flags)
        for script in ['report_development','plot_sensitivity','xgboost_sensitivity',
                       'benchmark_development','coverage_example']:
            step(script)
    else:
        copy('selected-models.csv')
    copy('heldout-plan.json')
    step('evaluate_holdout')
    step('report_holdout')
    step('feature_importance')
    if mode=='full':
        step('calibration_audit')

    def scores(folder):
        with (folder/'heldout-scores.csv').open(newline='') as f:
            return {(row['shot_type'],row['model']):row for row in csv.DictReader(f)}
    actual,expected = scores(results),scores(reference)
    assert actual.keys()==expected.keys() and len(actual)==11
    for key,row in actual.items():
        assert all(row[k]==expected[key][k] for k in ('shots','matches','goals'))
    diff = max(abs(float(row['brier'])-float(expected[k]['brier'])) for k,row in actual.items())
    print(f'All cohorts matched. Largest absolute Brier difference from reference: {diff:.8g}')
    if diff>1e-5:
        raise ValueError('Inspect results before using them. Reference Brier tolerance exceeded.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','final','full'])
    parser.add_argument('--output',type=Path,help='New or empty output directory')
    args=parser.parse_args()
    run(args.mode,(args.output or ROOT/'reproduction'/args.mode).resolve())
