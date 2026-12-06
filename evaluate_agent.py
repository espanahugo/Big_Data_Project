"""ExoLab AI: local LLM-only vs tool-enabled agent evaluation.

Runs both configurations on the *same* fixed questions. Numerical ground truth is
queried from the local NASA DuckDB snapshot, never supplied to the models.
Scientific explanations are saved for transparent human review, not guessed with
keyword scoring or an LLM grading itself.

Requirements: existing exolab_agent.py exporting `llm` and `agent`, duckdb,
pandas, matplotlib. The interactive CLI in exolab_agent.py MUST be protected by
`if __name__ == '__main__':` so importing it does not start a REPL.

Quick smoke test:  python evaluate_agent.py --limit 4
Full run:         python evaluate_agent.py
Recompute reports: python evaluate_agent.py --summarize
Fresh run:        python evaluate_agent.py --reset
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import re
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATABASE = ROOT / 'data' / 'exolab.duckdb'
OUT = ROOT / 'data' / 'evaluation'
RAW = OUT / 'responses.jsonl'
NUMERIC_FIELDS = (
    ('55 Cnc e', 'pl_bmasse', 'Earth masses'),
    ('55 Cnc e', 'pl_rade', 'Earth radii'),
    ('55 Cnc e', 'pl_orbper', 'days'),
    ('Kepler-22 b', 'pl_rade', 'Earth radii'),
    ('Kepler-22 b', 'pl_orbper', 'days'),
    ('Kepler-10 b', 'pl_rade', 'Earth radii'),
    ('Kepler-10 b', 'pl_orbper', 'days'),
    ('Kepler-32 b', 'pl_rade', 'Earth radii'),
    ('Kepler-391 b', 'pl_rade', 'Earth radii'),
    ('K2-416 b', 'pl_rade', 'Earth radii'),
)

# Human-evaluated because natural-language explanations cannot be accurately
# graded by checking whether a few keywords appear in the response.
DOC_CASES = [
    {
        'id': 'doc_transit', 'category': 'documentation',
        'question': 'Explain the exoplanet transit method and why stellar flux decreases during a transit.',
        'reference': 'A planet passes in front of its host star from our line of sight, blocking a small fraction of stellar light. Repeated dips can reveal an orbital period.',
        'source': 'https://science.nasa.gov/exoplanets/how-we-find-and-characterize/',
    },
    {
        'id': 'doc_radius', 'category': 'documentation',
        'question': 'How can a transit light curve constrain a planet\'s size?',
        'reference': 'For a small, dark planet and a simple transit, fractional depth is approximately (planet radius / star radius)^2; estimating absolute planet radius also requires stellar radius.',
        'source': 'https://science.nasa.gov/exoplanets/how-we-find-and-characterize/',
    },
    {
        'id': 'doc_radial_velocity', 'category': 'documentation',
        'question': 'How does the radial-velocity method reveal an exoplanet?',
        'reference': 'A planet gravitationally induces a stellar wobble along the line of sight, measurable through periodic Doppler shifts of stellar spectral lines.',
        'source': 'https://science.nasa.gov/exoplanets/how-we-find-and-characterize/',
    },
    {
        'id': 'doc_super_earth', 'category': 'documentation',
        'question': 'What is a super-Earth and does the term mean it must be habitable?',
        'reference': 'A super-Earth is a size/mass category for planets larger than Earth but smaller than Neptune; the label does not imply Earth-like conditions or habitability.',
        'source': 'https://science.nasa.gov/exoplanets/planet-types/',
    },
    {
        'id': 'doc_exoplanet', 'category': 'documentation',
        'question': 'What is an exoplanet, and how is it different from a planet in our Solar System?',
        'reference': 'An exoplanet is a planet outside our Solar System, typically orbiting another star; Solar System planets orbit the Sun.',
        'source': 'https://science.nasa.gov/exoplanets/what-is-an-exoplanet/',
    },
]


def make_cases() -> list[dict]:
    import duckdb
    if not DATABASE.exists():
        raise FileNotFoundError(f'Missing {DATABASE}. Run python database.py first.')
    con = duckdb.connect(str(DATABASE), read_only=True)
    cases: list[dict] = []
    try:
        aggregates = [
            ('total_planets', 'How many planets are recorded in our LOCAL NASA catalog?', 'COUNT(*)', 'inspect_nasa_catalog'),
            ('missing_masses', 'How many planets in our LOCAL NASA catalog have a missing mass (pl_bmasse)?', 'COUNT(*) FILTER (WHERE pl_bmasse IS NULL)', 'inspect_nasa_catalog'),
            ('missing_periods', 'How many planets in our LOCAL NASA catalog have a missing orbital period (pl_orbper)?', 'COUNT(*) FILTER (WHERE pl_orbper IS NULL)', 'inspect_nasa_catalog'),
            ('unique_planets', 'How many distinct planet names are in our LOCAL NASA catalog?', 'COUNT(DISTINCT pl_name)', 'inspect_nasa_catalog'),
        ]
        for cid, q, expr, tool in aggregates:
            value = con.execute(f'SELECT {expr} FROM planets').fetchone()[0]
            cases.append(dict(id=cid, category='numeric', expected=float(value),
                              question=q, expected_tool=tool, source='local NASA DuckDB snapshot'))
        for target, field, units in NUMERIC_FIELDS:
            # Fields are hardcoded above, never taken from a user's query.
            result = con.execute(f'SELECT {field} FROM planets WHERE pl_name = ? LIMIT 1', [target]).fetchone()
            if result is None or result[0] is None or not math.isfinite(float(result[0])):
                print(f'WARNING: skipping unavailable value: {target}, {field}', flush=True)
                continue
            cid = 'planet_' + re.sub('[^a-z0-9]+', '_', target.lower()).strip('_') + '_' + field
            cases.append(dict(
                id=cid, category='numeric', expected=float(result[0]),
                question=f'According to our LOCAL NASA catalog, what is {field} for {target}, in {units}?',
                expected_tool='get_planet_by_name', source='local NASA DuckDB snapshot'))
        row = con.execute("""SELECT CASE WHEN pl_bmasse > 0 AND pl_rade > 0 AND pl_bmassprov = 'Mass'
                           THEN ROUND(5.51 * pl_bmasse / POWER(pl_rade, 3), 3) ELSE NULL END
                           FROM planets WHERE pl_name = ? LIMIT 1""", ['55 Cnc e']).fetchone()
        if row and row[0] is not None:
            cases.append(dict(id='density_55cnce', category='numeric', expected=float(row[0]),
                              question='Calculate the mean density of 55 Cnc e from our LOCAL NASA catalog, in g/cm^3.',
                              expected_tool='calculate_planet_density', source='derived from local NASA mass and radius'))
    finally:
        con.close()
    for d in DOC_CASES:
        cases.append({**d, 'expected_tool': 'search_nasa_documentation'})
    return cases


def prompt_for(case: dict) -> str:
    if case['category'] == 'numeric':
        return (case['question'] + '\n'
                'Give your FINAL numeric result on its own line in exactly this format: ANSWER: <number>. '
                'If you cannot verify the requested value, write ANSWER: UNKNOWN. '
                'Do not put other numbers on the ANSWER line.')
    return (case['question'] + '\n'
            'Give a concise scientific answer, and cite a source URL if you actually retrieved one. '
            'Do not invent source citations.')


def flatten_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(str(x.get('text', x)) if isinstance(x, dict) else str(x) for x in content)
    return str(content)


def parse_numeric(answer: str) -> float | None:
    """Strict answer-line parser; abstains instead of cherry-picking numbers."""
    m = re.search(r'(?im)^\s*(?:\*{0,2})?ANSWER\s*:\s*(?:\*{0,2})?\s*'
                  r'([+-]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\b', answer)
    if m:
        try:
            return float(m.group(1).replace(',', ''))
        except ValueError:
            return None
    # Permit models that return just a number (possibly in Markdown code).
    s = answer.strip().strip('`').strip('*').strip()
    if re.fullmatch(r'[+-]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][+-]?\d+)?', s):
        return float(s.replace(',', ''))
    return None


def correct_numeric(prediction: float | None, expected: float) -> bool:
    if prediction is None or not math.isfinite(prediction):
        return False
    return abs(prediction - expected) <= max(0.005, abs(expected) * 0.01)


def tool_calls_from(messages) -> list[str]:
    calls = []
    for m in messages:
        raw = m.get('tool_calls', []) if isinstance(m, dict) else getattr(m, 'tool_calls', [])
        for call in raw or []:
            name = call.get('name', '') if isinstance(call, dict) else getattr(call, 'name', '')
            if name:
                calls.append(name)
    return calls


def response_from_agent(result: dict) -> tuple[str, list[str]]:
    messages = result.get('messages', [])
    if not messages:
        return str(result), []
    msg = messages[-1]
    return flatten_content(msg.get('content', '') if isinstance(msg, dict) else getattr(msg, 'content', '')), tool_calls_from(messages)


def invoke_baseline(llm, prompt: str) -> tuple[str, list[str]]:
    # No tools or external retrieved context. Fresh, single-turn call.
    msg = llm.invoke([('user', prompt)])
    return flatten_content(msg.content), []


def invoke_agent(agent, prompt: str) -> tuple[str, list[str]]:
    # Fresh, single-turn invocation. Limit runaway tool loops.
    result = agent.invoke({'messages': [{'role': 'user', 'content': prompt}]},
                          config={'recursion_limit': 16})
    return response_from_agent(result)


def load_previous() -> list[dict]:
    if not RAW.exists():
        return []
    records = []
    for line in RAW.read_text(encoding='utf-8').splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print('WARNING: ignored an incomplete results line', flush=True)
    return records


def write_csv(path: Path, records: list[dict], columns: list[str]):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)


def make_reports(cases: list[dict]):
    OUT.mkdir(parents=True, exist_ok=True)
    previous = load_previous()
    by_key = {(r['id'], r['configuration']): r for r in previous}
    numeric_rows = []
    for c in cases:
        if c['category'] != 'numeric':
            continue
        for conf in ('baseline', 'agent'):
            row = by_key.get((c['id'], conf))
            if row is None:
                continue
            prediction = parse_numeric(row['answer'])
            numeric_rows.append({
                'id': c['id'], 'configuration': conf, 'expected': c['expected'],
                'predicted': '' if prediction is None else prediction,
                'correct': int(correct_numeric(prediction, c['expected'])),
                'parsed': int(prediction is not None),
                'seconds': row['seconds'], 'tool_calls': ';'.join(row.get('tools', [])),
                'error': row.get('error', ''),
            })
    write_csv(OUT / 'numeric_scores.csv', numeric_rows,
              ['id', 'configuration', 'expected', 'predicted', 'correct', 'parsed', 'seconds', 'tool_calls', 'error'])

    review_path = OUT / 'scientific_review.csv'
    prior_review = {}
    if review_path.exists():
        with review_path.open(encoding='utf-8', newline='') as f:
            prior_review = {r['id']: r for r in csv.DictReader(f)}
    reviews = []
    for c in cases:
        if c['category'] != 'documentation':
            continue
        b = by_key.get((c['id'], 'baseline'), {})
        a = by_key.get((c['id'], 'agent'), {})
        old = prior_review.get(c['id'], {})
        reviews.append({
            'id': c['id'], 'question': c['question'], 'reference_answer': c['reference'],
            'reference_url': c['source'], 'baseline_answer': b.get('answer', ''),
            'agent_answer': a.get('answer', ''), 'agent_tools': ';'.join(a.get('tools', [])),
            'baseline_score_0_2': old.get('baseline_score_0_2', ''),
            'agent_score_0_2': old.get('agent_score_0_2', ''),
            'baseline_unsupported_claims': old.get('baseline_unsupported_claims', ''),
            'agent_unsupported_claims': old.get('agent_unsupported_claims', ''),
        })
    write_csv(review_path, reviews,
              ['id', 'question', 'reference_answer', 'reference_url', 'baseline_answer', 'agent_answer',
               'agent_tools', 'baseline_score_0_2', 'agent_score_0_2',
               'baseline_unsupported_claims', 'agent_unsupported_claims'])

    metrics = {'number_of_questions_defined': len(cases),
               'numeric_accuracy_tolerance': 'absolute error <= max(0.005, 1% of expected)',
               'numeric': {}, 'latency_seconds': {}, 'tool_usage': {}, 'documentation_review': {}}
    for conf in ('baseline', 'agent'):
        rnum = [r for r in numeric_rows if r['configuration'] == conf]
        run_all = [r for r in previous if r['configuration'] == conf and r['id'] in {x['id'] for x in cases}]
        metrics['numeric'][conf] = {
            'questions_completed': len(rnum),
            'questions_correct': sum(r['correct'] for r in rnum),
            'accuracy': round(sum(r['correct'] for r in rnum)/len(rnum), 4) if rnum else None,
            'answer_parse_rate': round(sum(r['parsed'] for r in rnum)/len(rnum), 4) if rnum else None,
        }
        metrics['latency_seconds'][conf] = {
            'questions_completed': len(run_all),
            'median': round(statistics.median(r['seconds'] for r in run_all), 3) if run_all else None,
            'mean': round(statistics.mean(r['seconds'] for r in run_all), 3) if run_all else None,
        }
    agent_runs = [r for r in previous if r['configuration'] == 'agent' and r['id'] in {x['id'] for x in cases}]
    metrics['tool_usage'] = {
        'agent_questions_completed': len(agent_runs),
        'with_any_tool_call': sum(bool(r.get('tools')) for r in agent_runs),
        'expected_tool_called': sum(c['expected_tool'] in r.get('tools', [])
                                    for c in cases for r in agent_runs if r['id'] == c['id']),
    }
    for key in ('baseline', 'agent'):
        field = key + '_score_0_2'
        scores = [int(r[field]) for r in reviews if r[field] in {'0', '1', '2'}]
        metrics['documentation_review'][key] = {
            'reviewed': len(scores), 'mean_score_0_to_2': round(statistics.mean(scores), 3) if scores else None}
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')

    # Publication-friendly plots, no fabricated scores for unreviewed documents.
    try:
        import matplotlib.pyplot as plt
        values = [metrics['numeric'][c]['accuracy'] for c in ('baseline', 'agent')]
        if all(v is not None for v in values):
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            ax.bar(['Gemma only', 'ExoLab agent'], [v*100 for v in values])
            ax.set_ylim(0, 100)
            ax.set_ylabel('Correct numeric answers (%)')
            ax.set_title('NASA catalog questions (1% or 0.005 absolute tolerance)')
            for i, v in enumerate(values):
                ax.text(i, v*100+2, f'{v*100:.1f}%', ha='center')
            fig.tight_layout()
            fig.savefig(OUT / 'numeric_accuracy.png', dpi=180)
            plt.close(fig)
        values = [metrics['latency_seconds'][c]['median'] for c in ('baseline', 'agent')]
        if all(v is not None for v in values):
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            ax.bar(['Gemma only', 'ExoLab agent'], values)
            ax.set_ylabel('Median end-to-end time (s)')
            ax.set_title('Response latency (includes agent tool execution)')
            fig.tight_layout()
            fig.savefig(OUT / 'latency.png', dpi=180)
            plt.close(fig)
    except ImportError:
        print('Matplotlib not installed; CSV and JSON reports were still saved.', flush=True)
    print('\nMETRICS\n' + json.dumps(metrics, indent=2), flush=True)
    print(f'\nResults saved in: {OUT}', flush=True)
    print('Documentation answers need human scores in scientific_review.csv (0 wrong, 1 partial, 2 correct).')


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=None, help='Run at most N questions (both configurations).')
    parser.add_argument('--suite', choices=['all', 'numeric', 'documentation'], default='all')
    parser.add_argument('--summarize', action='store_true', help='Rebuild reports without invoking the LLM.')
    parser.add_argument('--reset', action='store_true', help='Delete previous responses and start a fresh evaluation.')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cases = make_cases()
    (OUT / 'questions_and_references.json').write_text(json.dumps(cases, indent=2), encoding='utf-8')
    if args.reset:
        # Scores from an earlier run must not silently carry over.
        for old in (RAW, OUT / 'scientific_review.csv'):
            if old.exists():
                old.unlink()
    if args.summarize:
        make_reports(cases)
        return
    selected = [c for c in cases if args.suite == 'all' or c['category'] == args.suite]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError('--limit must be positive')
        selected = selected[:args.limit]
    already = {(r['id'], r['configuration']) for r in load_previous()}
    todo = [(i, c, conf) for i, c in enumerate(selected)
            for conf in (('baseline', 'agent') if i % 2 == 0 else ('agent', 'baseline'))
            if (c['id'], conf) not in already]
    print(f'{len(cases)} questions defined; {len(todo)} model calls remaining', flush=True)
    if todo:
        # If this starts a prompt loop, add an __main__ guard to exolab_agent.py.
        module = importlib.import_module('exolab_agent')
        llm = getattr(module, 'llm', None)
        agent = getattr(module, 'agent', None)
        if llm is None or agent is None:
            raise RuntimeError('exolab_agent.py must export globals named `llm` and `agent`.')
        for _, case, conf in todo:
            print(f'[{conf:8}] {case["id"]}', flush=True)
            question = prompt_for(case)
            start = time.perf_counter()
            error = ''
            try:
                answer, tools = (invoke_baseline(llm, question) if conf == 'baseline'
                                 else invoke_agent(agent, question))
            except Exception as exc:
                answer, tools, error = '', [], f'{type(exc).__name__}: {exc}'
                print(f'  ERROR: {error}', flush=True)
            seconds = round(time.perf_counter() - start, 4)
            record = dict(id=case['id'], category=case['category'], configuration=conf,
                          question=question, answer=answer, tools=tools,
                          seconds=seconds, error=error)
            with RAW.open('a', encoding='utf-8') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(f'  {seconds:.1f} s; tools={tools}; answer={answer[:120]!r}', flush=True)
    make_reports(cases)


if __name__ == '__main__':
    run()
