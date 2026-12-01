from pathlib import Path
import json
from cogniform import Judgment, evaluate

here=Path(__file__).parent
profile=Judgment.learn(here/'demonstrations.json')
print(json.dumps(profile.apply({'risk':'low','missed_deadlines':4,'alternative':True}).to_dict(),indent=2))
report=evaluate(profile,json.loads((here/'heldout.json').read_text()))
print(f'Accuracy: {report.accuracy:.0%}; coverage: {report.coverage:.0%}; majority baseline: {report.baseline_accuracy:.0%}')
