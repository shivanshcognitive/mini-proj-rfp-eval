# Sample output

The old mock-derived sample JSON that used to live here was removed —
now that mock mode has been removed from the whole project, a
mock-derived sample would misrepresent what the system actually does.

This project requires a real API key for every run (see the main
README's Setup section for OpenRouter/Anthropic/OpenAI). Generate a
genuine sample for BOTH engines here with one command, once you have a
key set:

```bash
export OPENROUTER_API_KEY="sk-or-..."   # or ANTHROPIC_API_KEY / OPENAI_API_KEY
python -c "
import json, os
from database.db_setup import init_db, get_active_criteria
from agents.orchestrator import run_batch_evaluation
from agents_autogen.autogen_pipeline import run_autogen_batch_evaluation

init_db()
criteria = get_active_criteria()
pdf_dir = 'sample_data/supplier_pdfs'
dates = {'Apex_Systems.pdf':'2026-02-10','BrightPath_Tech.pdf':'2026-02-05','NexaWorks.pdf':'2026-02-08','Orbit_Digital.pdf':'2026-02-12'}
exp = {'Apex_Systems.pdf':8.0,'BrightPath_Tech.pdf':3.0,'NexaWorks.pdf':7.5,'Orbit_Digital.pdf':9.0}
supplier_inputs = []
for fname in sorted(os.listdir(pdf_dir)):
    with open(os.path.join(pdf_dir, fname), 'rb') as f:
        pdf_bytes = f.read()
    name = fname.rsplit('.',1)[0].replace('_',' ')
    supplier_inputs.append({'supplier_name': name, 'submission_date': dates[fname], 'experience_rating': exp[fname], 'pdf_bytes': pdf_bytes})

direct_result = run_batch_evaluation(supplier_inputs, criteria)
with open('sample_output/sample_run_result_direct.json', 'w') as f:
    json.dump(direct_result, f, indent=2, default=str)
print('Wrote sample_output/sample_run_result_direct.json, RFP_RUN_ID:', direct_result['rfp_run_id'])

autogen_result = run_autogen_batch_evaluation(supplier_inputs, criteria)
with open('sample_output/sample_run_result_autogen.json', 'w') as f:
    json.dump(autogen_result, f, indent=2, default=str)
print('Wrote sample_output/sample_run_result_autogen.json, RFP_RUN_ID:', autogen_result['rfp_run_id'])
"
```

Note: the two engines' rankings are not expected to match exactly — each
makes its own independent LLM call, and two separate calls to the same
model aren't guaranteed to return identical scores. Both are legitimate,
independent "completed run" samples in their own right.

The same steps exist in `notebooks/RFP_Evaluation_Colab.ipynb` (Step 9,
the JSON export step) if you'd rather run it there.
