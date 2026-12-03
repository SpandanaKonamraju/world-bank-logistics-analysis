from pathlib import Path
import nbformat, json, hashlib, subprocess, re
root=Path(__file__).resolve().parents[1]
nb=nbformat.read(root/'Logistics_Performance.ipynb',as_version=4)
nbformat.validate(nb)
code=[c for c in nb.cells if c.cell_type=='code']
assert [c.execution_count for c in code]==list(range(1,len(code)+1))
errors=[o for c in code for o in c.outputs if o.output_type=='error']
assert not errors
images=sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)
assert images==5
r=json.loads((root/'outputs/results.json').read_text());assert all(r['checks'].values())
for item in json.loads((root/'data/raw/manifest.json').read_text()):
 assert hashlib.sha256((root/item['archive']).read_bytes()).hexdigest()==item['sha256']
authored=[root/'README.md',root/'.gitignore',root/'requirements.txt',*list((root/'scripts').glob('*.py'))]
pattern=re.compile(r'(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|token=[A-Za-z0-9]{16,})')
assert not any(pattern.search(f.read_text()) for f in authored)
assert not subprocess.check_output(['git','ls-files','.runtime'],cwd=root,text=True).strip()
report=f'''# Coding verification record

Status: executed and numerically checked; five figures visually inspected in Chrome/Jupyter. PDF deliberately not created. AI-assisted work, not independently authored student evidence.

## Execution
Commands executed from the project folder:

    /Users/sunny/jupyter-env/bin/python scripts/build_notebook.py
    /Users/sunny/jupyter-env/bin/python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=180 Logistics_Performance.ipynb
    /Users/sunny/jupyter-env/bin/python scripts/verify_notebook.py

Notebook: {len(nb.cells)} cells, {len(code)} code cells with sequential execution counts; zero saved error outputs; {images} embedded figures; {len(r['checks'])} named numerical/source checks passed. Raw files match preserved archive hashes. Basic authored-file credential-pattern check passed; runtime authentication files excluded from Git. Dependency security audit and cross-machine installation were not executed.

## Verified results
Economies: {r['n']}; development: {r['development_n']}; proper OLS training: {r['proper_n']}; calibration: {r['calibration_n']}; holdout: {r['holdout_n']}.

K: {r['k']}; silhouette: {r['silhouette']:.6f}; minimum seed-stability ARI: {r['seed_stability_min_ARI']:.6f}.

Line: services = {r['intercept']:.6f} + {r['slope']:.6f} * infrastructure. Individual prediction interval half-width: {r['PI_half_width']:.6f}; covered holdouts: {r['holdout_PI_covered']}/{r['holdout_n']}. Interval assumptions remain substantive limitations, not passed tests.

## Errors found and corrected
The initial notebook builder had a nested-quote syntax error; corrected before execution. The first data-validation run caught INX (Not classified), absent from country metadata and missing scores. It is now logged and explicitly excluded; unexpected unmatched identifiers still fail validation. Raw World Bank CSVs trigger Git whitespace checks because of their original formatting; originals were retained unchanged. Authored files pass the scoped whitespace check. The kernel emits a local TCP-transport warning during nbconvert; no notebook cell failed. The five-plot revision removes only plot generation: numerical diagnostics remain intact. An SVG-export string escaping error was caught, corrected, and followed by a successful full fresh-kernel rerun.

## Interpretation and scope limits
Breusch-Pagan indicates heteroscedasticity; HC3 mean confidence intervals and separate split-conformal individual prediction intervals are used. Country exchangeability, cross-country independence and the linear mean model are assumptions, not certified facts. Clusters can be continuous performance segments. The 15-country holdout is small and was not untouched during earlier dataset exploration. No causal or future-year claims. Current metadata classifications are not historical 2022 labels. Source edition has 139 economies; this WDI sample has 138 and does not manually insert Taiwan, China.

## Visual review
All five embedded plots were inspected in Chrome: regional bar, regional box, silhouette, clusters/held-out points, and regression/uncertainty. Required labels and legends were visible. Final PDF-size readability and three-page compliance await the PDF stage. A direct PNG endpoint returned a Jupyter origin-check error; no protection was disabled, and figures were reviewed in the notebook instead.

## Git
Local history records assistant-authored setup and implementation stages. Remote publication is recorded by the configured Git remote and actual GitHub commit history. No university submission is performed. It does not establish independent student work. Consult git log for actual commits.
'''
(root/'VERIFICATION.md').write_text(report)
print('VERIFIED',len(code),'code cells;',images,'figures;',len(r['checks']),'named checks; zero cell errors')
