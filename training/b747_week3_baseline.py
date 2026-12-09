"""MSAI-699 Week 3 | Datavionics B747 FAA SDR classification benchmark.

Usage: python b747_week3_baseline.py --data-dir data --output-dir results
Source files: annual Boeing 747 extracts from the FAA SDR CSV exports, 2023-2025.
Training: 2023-2024; independent time-based evaluation: 2025.

This classifier predicts the *reported* two-digit JASC/ATA chapter; it does
not diagnose a physical fault, approve repair, or support autonomous maintenance.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import platform
import re
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
import sklearn
import joblib

SEED = 42
TRAIN_YEARS = (2023, 2024)
TEST_YEAR = 2025
MIN_TRAIN_SUPPORT = 50
# These are fixed baseline settings, not hyperparameters selected on the 2025 test.
TFIDF_OPTIONS = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
LOGREG_OPTIONS = dict(max_iter=3000, class_weight='balanced', random_state=SEED)

# Remove candidate label shortcuts from references to maintenance manuals.
# A leading two-digit manual reference can coincide with the reported JASC chapter.
REFERENCE = re.compile(
    r"\b\d{2}[- ]\d{2}(?:[- ]\d{2,3})?\b"
    r"|\b(?:ATA|JASC|CHAPTER|CH)\s*(?:CODE|NO\.?|NUMBER)?\s*[:#-]?\s*\d{2,4}\b"
    r"|\b(?:AMM|SRM|IPC|CMM|FIM|TSM|MPD)\s*\d{2,4}\b",
    flags=re.I,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def norm_duplicate(text: str) -> str:
    # Preserve text distinctions while removing invisible formatting differences.
    text = html.unescape(re.sub(r'<[^>]+>', ' ', text))
    return ' '.join(text.lower().split())


def normalize_text(text: str, abbreviations: dict[str, str], mask_refs: bool = True) -> str:
    text = html.unescape(re.sub(r'<[^>]+>', ' ', text))
    if mask_refs:
        text = REFERENCE.sub(' refnum ', text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9/\- ]+', ' ', text)
    tokens = text.split()
    return ' '.join(abbreviations.get(word, word) for word in tokens)


def load_abbreviations(path: Path) -> dict[str, str]:
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    return {r['abbr'].strip().lower(): r['expansion'].strip().lower()
            for r in rows if r.get('abbr') and r.get('expansion')}


def load_and_validate(data_dir: Path) -> tuple[list[dict], dict]:
    all_records = []
    audit = {'raw_counts': {}, 'file_sha256': {}, 'excluded_invalid_rows': {}, 'label_validity': 'exactly four decimal digits'}
    for year in [*TRAIN_YEARS, TEST_YEAR]:
        path = data_dir / f'SDR-{year}-B747-extracted.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Missing required source: {path}')
        audit['file_sha256'][path.name] = sha256(path)
        count, excluded = 0, Counter()
        with path.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            required = {'AircraftMake', 'AircraftModel', 'JASCCode', 'Discrepancy'}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError(f'Missing columns in {path}: {required - set(reader.fieldnames or [])}')
            for row in reader:
                count += 1
                if str(row.get('source_year') or year) != str(year):
                    excluded['wrong_year'] += 1
                    continue
                if row['AircraftMake'].strip().upper() != 'BOEING' or not re.match(r'^747', row['AircraftModel'].strip(), re.I):
                    excluded['not_B747'] += 1
                    continue
                if not re.fullmatch(r'\d{4}', row['JASCCode'].strip()):
                    excluded['invalid_JASC'] += 1
                    continue
                if not row['Discrepancy'].strip():
                    excluded['empty_narrative'] += 1
                    continue
                raw = row['Discrepancy']
                all_records.append({'year': year, 'model': row['AircraftModel'].strip().upper(),
                                    'raw_text': raw, 'raw_key': norm_duplicate(raw),
                                    'label_original': row['JASCCode'][:2],
                                    'jasc_full': row['JASCCode']})
        audit['raw_counts'][str(year)] = count
        audit['excluded_invalid_rows'][str(year)] = dict(excluded)
    if not all_records:
        raise ValueError('No validated Boeing 747 SDR records found')
    return all_records, audit


def clean_duplicates(records: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """Separate by source year before class grouping; remove conflicting or exact duplicate text.

    Identical narratives with contradictory ATA chapters are ambiguous: exclude all
    examples of such text from both partitions. Otherwise keep one record for each
    unique narrative in the training and test partitions. Remove exact test narratives
    already observed in training, regardless of chapter label.
    """
    grouped = defaultdict(list)
    for r in records:
        grouped[r['raw_key']].append(r)
    ambiguous = {key for key, rs in grouped.items() if len({x['label_original'] for x in rs}) > 1}
    valid = [r for r in records if r['raw_key'] not in ambiguous]
    train_source = [r for r in valid if r['year'] in TRAIN_YEARS]
    test_source = [r for r in valid if r['year'] == TEST_YEAR]

    def unique(rs):
        seen = set(); kept = []
        for r in rs:
            if r['raw_key'] in seen: continue
            seen.add(r['raw_key']); kept.append(r)
        return kept

    train = unique(train_source)
    train_keys = {r['raw_key'] for r in train}
    test_no_overlap = [r for r in test_source if r['raw_key'] not in train_keys]
    test = unique(test_no_overlap)
    if not train or not test:
        raise ValueError('Empty train/test partition after cleaning')
    audit = {'conflicting_narrative_keys': len(ambiguous),
             'conflicting_rows_removed': len(records) - len(valid),
             'training_identical_duplicates_removed': len(train_source) - len(train),
             'test_train_exact_text_overlap_removed': len(test_source) - len(test_no_overlap),
             'test_identical_duplicates_removed': len(test_no_overlap) - len(test)}
    assert not ({r['raw_key'] for r in train} & {r['raw_key'] for r in test})
    return train, test, audit


def define_classes_from_training(train: list[dict], test: list[dict]) -> tuple[list[str], dict]:
    counts = Counter(r['label_original'] for r in train)
    supported = sorted(k for k, n in counts.items() if n >= MIN_TRAIN_SUPPORT)
    if not supported:
        raise ValueError('No chapters meet minimum training support')
    def assign(r): r['target'] = r['label_original'] if r['label_original'] in supported else 'OTHER'
    for r in train + test: assign(r)
    labels = sorted(set(r['target'] for r in train) | set(r['target'] for r in test))
    # The vocabulary of labels was defined entirely from the training partition.
    assert set(labels) == set(supported) | {'OTHER'}
    return labels, {'min_train_support': MIN_TRAIN_SUPPORT,
                    'eligible_chapters_from_training': supported,
                    'chapter_counts_before_grouping_train': dict(sorted(counts.items())),
                    'other_train_n': sum(r['target'] == 'OTHER' for r in train),
                    'other_test_n': sum(r['target'] == 'OTHER' for r in test)}


def subset_summary(rows: list[dict], preds, group_key: str, full_labels: list[str]):
    groups = defaultdict(list)
    for i, row in enumerate(rows): groups[row[group_key]].append(i)
    output = []
    for name, indices in sorted(groups.items()):
        y = [rows[i]['target'] for i in indices]
        p = [preds[i] for i in indices]
        observed = sorted(set(y))
        output.append({'group': name, 'n': len(indices), 'accuracy': round(float(accuracy_score(y, p)), 4),
                       # Calculate using actual labels present in this subgroup; do not compare blindly.
                       'macro_f1_observed_labels': round(float(f1_score(y, p, labels=observed, average='macro', zero_division=0)), 4),
                       'observed_labels': observed})
    return output


def save_csv(path: Path, rows: list[dict]):
    if not rows: return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)


def run(data_dir: Path, output_dir: Path, save_model: bool = True):
    output_dir.mkdir(parents=True, exist_ok=True)
    records, audit = load_and_validate(data_dir)
    train, test, dedup = clean_duplicates(records)
    audit['deduplication'] = dedup
    labels, class_audit = define_classes_from_training(train, test)
    audit['classes'] = class_audit
    audit['train_n'] = len(train); audit['test_n'] = len(test)
    abbreviations = load_abbreviations(data_dir / 'abbreviations.csv')
    for r in train + test:
        r['masked_text'] = normalize_text(r['raw_text'], abbreviations, True)
        r['unmasked_text'] = normalize_text(r['raw_text'], abbreviations, False)
        r['variant'] = '747-8' if r['model'].startswith('7478') else '747-400' if r['model'].startswith('7474') else 'other 747'
        r['abbreviation_share'] = len(re.findall(r'\b[A-Z]{2,5}\b', r['raw_text'])) / max(1, len(r['raw_text'].split()))
    # Choose the writing-style boundary with training only.
    style_threshold = float(np.median([r['abbreviation_share'] for r in train]))
    if style_threshold <= 0: style_threshold = 0.1
    for r in train + test:
        r['style'] = 'abbreviation-heavy' if r['abbreviation_share'] >= style_threshold else 'plain'
    audit['style_threshold_from_training'] = style_threshold
    audit['manual_reference_prevalence'] = {
        'train_fraction': round(sum(bool(REFERENCE.search(r['raw_text'])) for r in train)/len(train), 4),
        'test_fraction': round(sum(bool(REFERENCE.search(r['raw_text'])) for r in test)/len(test), 4),
    }
    assert not set(r['raw_key'] for r in train).intersection(r['raw_key'] for r in test)

    xtrain=[r['masked_text'] for r in train]; ytrain=[r['target'] for r in train]
    xtest=[r['masked_text'] for r in test]; ytest=[r['target'] for r in test]
    floor = DummyClassifier(strategy='most_frequent').fit([[0]]*len(train),ytrain)
    pred_floor = floor.predict([[0]]*len(test))
    model = Pipeline([('tfidf', TfidfVectorizer(**TFIDF_OPTIONS)),
                      ('logreg', LogisticRegression(**LOGREG_OPTIONS))])
    ts=time.perf_counter();model.fit(xtrain,ytrain);secs=time.perf_counter()-ts
    pred=model.predict(xtest)
    # Secondary diagnostic only: confirms how references may inflate scores.
    unmasked_model = Pipeline([('tfidf', TfidfVectorizer(**TFIDF_OPTIONS)),
                               ('logreg', LogisticRegression(**LOGREG_OPTIONS))])
    unmasked_model.fit([r['unmasked_text'] for r in train], ytrain)
    unmasked_pred = unmasked_model.predict([r['unmasked_text'] for r in test])

    def score(predictions):
        return {'accuracy': round(float(accuracy_score(ytest,predictions)), 6),
                'macro_f1': round(float(f1_score(ytest,predictions,labels=labels,average='macro',zero_division=0)),6)}
    scores = {'majority_class': score(pred_floor), 'masked_model':score(pred),'unmasked_diagnostic':score(unmasked_pred)}
    report = classification_report(ytest,pred,labels=labels,output_dict=True,zero_division=0)
    per_chapter=[{'chapter':lab,'precision':round(float(report[lab]['precision']),4),
                  'recall':round(float(report[lab]['recall']),4),
                  'f1':round(float(report[lab]['f1-score']),4),
                  'test_support':int(report[lab]['support'])} for lab in labels]
    save_csv(output_dir/'class_metrics.csv',per_chapter)

    variants = subset_summary(test,pred,'variant',labels)
    styles = subset_summary(test,pred,'style',labels)
    save_csv(output_dir/'by_variant.csv',[{'variant':a['group'],'n':a['n'], 'accuracy':a['accuracy'], 'macro_f1_observed_labels':a['macro_f1_observed_labels']} for a in variants])
    save_csv(output_dir/'by_style.csv',[{'style':a['group'],'n':a['n'], 'accuracy':a['accuracy'], 'macro_f1_observed_labels':a['macro_f1_observed_labels']} for a in styles])
    cm = confusion_matrix(ytest,pred,labels=labels)
    save_csv(output_dir/'confusion_counts.csv',[{'actual':lab, **{f'pred_{predlab}':int(cm[i,j]) for j,predlab in enumerate(labels)}} for i,lab in enumerate(labels)])
    fig,ax=plt.subplots(figsize=(9,7))
    row_totals=cm.sum(axis=1,keepdims=True)
    cm_norm=np.divide(cm,row_totals,out=np.zeros_like(cm,dtype=float),where=row_totals!=0)
    im=ax.imshow(cm_norm,vmin=0,vmax=1,cmap='Blues')
    ax.set_xticks(range(len(labels)),labels=labels,rotation=45,ha='right')
    ax.set_yticks(range(len(labels)),labels=labels)
    ax.set_xlabel('Predicted reported JASC/ATA chapter');ax.set_ylabel('Actual reported JASC/ATA chapter')
    ax.set_title('B747 2025 holdout | TF-IDF + class-weighted logistic regression')
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i,j]: ax.text(j,i,str(int(cm[i,j])),fontsize=8,ha='center',va='center',color='white' if cm_norm[i,j]>.5 else 'black')
    fig.colorbar(im,ax=ax,label='Within-actual-chapter fraction')
    fig.tight_layout();fig.savefig(output_dir/'confusion_matrix.png',dpi=180);plt.close(fig)

    wrong=[]
    for r,p in zip(test,pred):
        if r['target']!=p:
            wrong.append({'year':r['year'],'variant':r['variant'],'actual':r['target'], 'predicted':p,
                          'text_excerpt':r['raw_text'][:180]})
    save_csv(output_dir/'error_examples.csv',wrong[:30])
    if save_model: joblib.dump(model,output_dir/'b747_classifier.joblib')
    summary={'study':'Datavionics MSAI-699 Week 3 baseline','data_years':{'train':[2023,2024],'test':[2025]},
             'source':'FAA SDR annual records, from user-exported filtered Boeing 747 CSV extracts',
             'reported_label':'first two digits of four-digit JASC code, training-supported categories else OTHER',
             'seed':SEED,'tfidf':TFIDF_OPTIONS,'model_settings':LOGREG_OPTIONS,
             'train_n':len(train),'test_n':len(test),'labels':labels,
             'scores':scores,'per_chapter':per_chapter,'by_variant':variants,'by_style':styles,
             'fit_sec':round(secs,3),'vocabulary_size':len(model.named_steps['tfidf'].vocabulary_),
             'audit':audit,'versions':{'python':platform.python_version(), 'scikit_learn':sklearn.__version__, 'numpy':np.__version__}}
    (output_dir/'metrics.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    print('Verified B747 records:',sum(audit['raw_counts'].values()),'Train:',len(train),'Test:',len(test))
    print('Train-defined labels:',labels)
    print('Evaluation:')
    for k,v in scores.items(): print(f'  {k}: accuracy={v["accuracy"]:.4f}; macro_f1={v["macro_f1"]:.4f}')
    print('Per-class:',[(r['chapter'],r['test_support'],r['f1']) for r in per_chapter])
    print('Output:',output_dir)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    p.add_argument('--output-dir',type=Path,default=Path('results'))
    p.add_argument('--no-model',action='store_true',help='Skip saving a model artifact')
    a=p.parse_args()
    run(a.data_dir,a.output_dir,not a.no_model)

if __name__=='__main__':main()
