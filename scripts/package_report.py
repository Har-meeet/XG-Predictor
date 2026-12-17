"""Check report artifacts, index their sources and build a local writing archive."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
R = ROOT/'results'
FIGURES = {
    'model-comparisons':['selected-models.csv'],
    'paired-changes':['paired-changes.csv'],
    'calibration':['random-calibration.csv'],
    'combined-calibration':['combined-calibration.csv','random-calibration.csv'],
    'random-search':['random-summary.csv','combined-summary.csv'],
    'learning-rate':['random-summary.csv','combined-summary.csv'],
    'overfitting-checks':['sensitivity-fold-scores.csv'],
    'xgboost-b-sensitivity':['xgboost-b-folds.csv','xgboost-b-sensitivity.csv'],
    'heldout-results':['heldout-paired.csv','heldout-calibration.csv','heldout-scores.csv'],
    'calibration-gaps':['calibration-gaps.csv','logistic-totals.csv'],
    'importance':['importance.csv','importance-plan.json','importance-repeats.csv',
                  'importance-matches.csv','importance-contrasts.csv'],
    'coverage-example':['coverage-example.json']
}


def verify(refresh=False):
    required = set(sum(FIGURES.values(),[])) | {'match-split.csv','heldout-plan.json',
        'shot-context-audit.json','visible-shot-context-audit.json','shot-preparation.json',
        'shot-feature-validation.json','matched-settings.csv','heldout-predictions.csv.gz'}
    for prefix in ('development','random','combined','sensitivity'):
        required.update([prefix+'-summary.csv',prefix+'-fold-scores.csv'])
    files = {}
    for name in sorted(required):
        path = R/name
        entry = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if name.endswith('.json'):
            assert json.loads(path.read_text())
        else:
            df = pd.read_csv(path)
            assert not df.empty and df.columns.is_unique
            entry.update(rows=len(df),columns=df.columns.tolist())
        files[name] = entry
    optional = {'development-calibration.csv','sensitivity-calibration.csv'}
    assert required == {p.name for p in R.glob('*.csv') if p.name not in optional} | {p.name for p in R.glob('*.json')
                      if p.name!='report-index.json'} | {'heldout-predictions.csv.gz'}
    for stem in FIGURES:
        with Image.open(R/(stem+'.png')) as img:
            assert img.width>1500
            img.verify()
        assert ElementTree.parse(R/(stem+'.svg')).getroot().tag.endswith('svg')
    summary = pd.read_csv(R/'importance.csv').set_index(['model','feature'])
    repeats = pd.read_csv(R/'importance-repeats.csv').groupby(['model','feature'])
    matches = pd.read_csv(R/'importance-matches.csv').groupby(['model','feature'])
    baseline = pd.read_csv(R/'heldout-scores.csv').query("shot_type=='Open Play'").set_index('model')
    assert len(summary)==28 and summary.index.is_unique
    assert (repeats.repeat.nunique()==20).all() and (matches.match_id.nunique()==635).all()
    assert (matches.shots.sum()==15236).all()
    for estim in (repeats.increase.mean(),matches.sum_change.sum()/15236):
        np.testing.assert_allclose(estim.loc[summary.index],summary.increase,atol=1e-12)
    np.testing.assert_allclose(summary.baseline,baseline.brier.loc[summary.index.get_level_values(0)],atol=1e-10)
    for row in pd.read_csv(R/'importance-contrasts.csv').itertuples():
        diff=summary.loc[(row.model,row.left),'increase']-summary.loc[(row.model,row.right),'increase']
        assert abs(diff-row.difference)<1e-12 and row.low<=diff<=row.high
    index = dict(figure_formats=['png','svg'],figure_sources=FIGURES,files=files)
    path = R/'report-index.json'
    if refresh:
        path.write_text(json.dumps(index,indent=2)+'\n')
    elif json.loads(path.read_text()) != index:
        raise ValueError('Report data differ from report-index.json. Review changes before --refresh-index.')
    print(f'Validated {len(files)} data files and {len(FIGURES)} figure pairs.')


def package(context=False):
    docs = ['TLDR.md','REPORT HANDOFF.md','Design Decisions and Experimental Rationale.md',
            'README.md','progress tracker.md']
    dest = ROOT/'XG-report-handoff.zip'
    temp = dest.with_suffix('.tmp')
    with ZipFile(temp,'w',compression=ZIP_DEFLATED) as z:
        for name in docs+['LICENSE','requirements.txt','results/heldout-predictions.csv.gz']:
            z.write(ROOT/name,name)
        for pattern in ['scripts/*.py','results/*.png','results/*.svg',
                        'results/*.csv','results/*.json']:
            for path in sorted(ROOT.glob(pattern)):
                z.write(path,path.relative_to(ROOT))
        if context:
            for path in (ROOT/'context').glob('*.pdf'):
                z.write(path,path.relative_to(ROOT))
            response=(ROOT/'context/teacher_feedback.txt').read_text().split('RESPONSE:',1)[1].strip()
            assert response.startswith('Nice project')
            z.writestr('context/teacher_feedback.txt','RESPONSE:\n'+response)
    with ZipFile(temp) as z:
        assert z.testzip() is None
        for doc in docs:
            for link in re.findall(r'\]\(([^)]+)\)',z.read(doc).decode()):
                if not context and link.startswith('context/'):
                    continue
                if not link.startswith(('http','#')):
                    assert unquote(link.split('#')[0]) in z.namelist(),link
        print(len(z.namelist()),'files checked')
    temp.replace(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true',help='Check files without creating an archive')
    parser.add_argument('--refresh-index',action='store_true',help='Rebuild checksums after intentional result changes')
    parser.add_argument('--include-context',action='store_true',help='Include local course PDFs and instructor response')
    args=parser.parse_args()
    if not __debug__:
        parser.error('Run without -O for validation')
    verify(args.refresh_index)
    if not args.verify_only:
        package(args.include_context)
