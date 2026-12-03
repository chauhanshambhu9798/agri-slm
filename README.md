\# Agriculture SLM - Promact Infotech Assignment



Two-task agricultural assistant using Qwen/Qwen2.5-0.5B-Instruct on CPU for Indian farmer queries in native and Roman scripts.



\## Setup and Run



python -m venv .venv

.venv\\Scripts\\activate

pip install -r requirements.txt

python demo.py

python make\_test\_set.py

python evaluate.py --test-file test\_set.json --out-file eval\_results\_0\_5b.json

python eval\_rule.py



\## Baseline Summary (test\_set.json, n=100)



\- Qwen2.5-0.5B-Instruct (CPU): Native abstention 6.67% (2/30), groundedness 58.33% (28/48), speed 7.9 tok/s; Roman abstention 23.33% (7/30), groundedness 83.72% (36/43), speed 9.1 tok/s.

\- Rule Baseline: Native abstention 100.00%, Roman abstention 66.67%, Roman groundedness 100.00%.



\## AI Coding Tools Disclosure



AI coding assistance was used to draft boilerplate scripts, debug command-line/JSON issues, and structure evaluation and documentation workflows. All generated code, test outputs, and evaluation numbers were reviewed and executed locally on the machine.

