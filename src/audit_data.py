"""Audit reproductible des données locales ; aucune modification des sources."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {'categorie', 'priorite', 'bloquant'}
CATEGORIES = {'developpement', 'bug', 'reunion', 'redaction', 'analyse_donnees', 'administratif', 'support_client', 'autre'}
PRIORITIES = {'haute', 'moyenne', 'basse'}

def load(name):
    rows, issues, descriptions = [], [], []
    for line_no, line in enumerate((ROOT / name).read_text(encoding='utf-8').splitlines(), 1):
        try:
            row = json.loads(line)
            messages = row['messages']
            if [m['role'] for m in messages] != ['system', 'user', 'assistant']:
                raise ValueError('rôles incorrects')
            if not all(isinstance(m['content'], str) and m['content'].strip() for m in messages):
                raise ValueError('contenu manquant')
            target = json.loads(messages[-1]['content'])
            if not isinstance(target, dict) or set(target) != FIELDS or target['categorie'] not in CATEGORIES or target['priorite'] not in PRIORITIES or type(target['bloquant']) is not bool:
                raise ValueError('schéma ou valeur invalide')
            descriptions.append(messages[1]['content'].strip().casefold())
            rows.append(target)
        except (ValueError, KeyError, TypeError) as exc:
            issues.append({'line': line_no, 'error': str(exc)})
    duplicates = sum(n - 1 for n in Counter(descriptions).values() if n > 1)
    return rows, descriptions, issues, duplicates

def main():
    result, inputs = {}, {}
    for name in ('train.jsonl', 'val.jsonl'):
        rows, descriptions, issues, duplicates = load(name)
        inputs[name] = descriptions
        result[name] = {'valid_rows': len(rows), 'issues': issues, 'duplicate_descriptions': duplicates,
                        'distribution': {field: dict(Counter(str(r[field]).lower() for r in rows)) for field in sorted(FIELDS)}}
    result['shared_descriptions'] = len(set(inputs['train.jsonl']) & set(inputs['val.jsonl']))
    out = ROOT / 'results'; out.mkdir(exist_ok=True)
    (out / 'data_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        for ax, name in zip(axes, ('train.jsonl', 'val.jsonl')):
            counts = result[name]['distribution']['categorie']
            ax.barh(list(counts), list(counts.values()), color='#635bdb')
            ax.set_title(name); ax.set_xlabel('Nombre d’exemples'); ax.invert_yaxis()
        (out / 'figures').mkdir(exist_ok=True)
        fig.savefig(out / 'figures' / 'distribution_categories.png', dpi=160)
        plt.close(fig)
    except ImportError:
        print('Matplotlib absent : graphique non généré.')
    if any(result[n]['issues'] for n in ('train.jsonl', 'val.jsonl')):
        raise SystemExit(1)

if __name__ == '__main__':
    main()

